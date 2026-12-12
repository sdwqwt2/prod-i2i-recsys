import gc
import time
from pathlib import Path
import lightgbm as lgb
import numpy as np
import polars as pl

from src.baseline import save_submission
from src.config import (
    ACTIVE_CATALOG_PATH,
    ARTIFACTS_DIR,
    CATALOG_PATH,
    HISTORY_PATH,
    OUTPUTS_DIR,
    RANDOM_SEED,
    REQUESTS_PATH,
    TEST_CUTOFF_US,
    US_IN_HOUR,
    VAL_CUTOFF_US,
)
from src.features import build_features_batched, get_feature_cols
from src.generators import CAND_VERSION, DEFAULT_TOP_K_FINAL, generate_candidates
from src.metrics import evaluate_predictions
from src.prepare import prepare_data
from src.u2u import U2U_VERSION, build_u2u_for_split
from src.validation import build_time_split, load_or_create_val_split

TRAIN_CUTOFF_HOURS = (-48, -72, -96, -120)
NEG_SAMPLE_RATE = 0.25
FEAT_VERSION = "v3"
TRAIN_TAG = f"{FEAT_VERSION}_4d_unif25"

V12_SEG_REF = {
    "1 req": 0.24172,
    "2-3 reqs": 0.23295,
    "4-10 reqs": 0.19327,
    "11+ reqs": 0.16214,
}


def _load_or_build_train_split(hours: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    tag = f"train_m{abs(hours)}"
    req_path = ARTIFACTS_DIR / f"{tag}_requests.parquet"
    tgt_path = ARTIFACTS_DIR / f"{tag}_targets.parquet"
    if req_path.exists() and tgt_path.exists():
        return pl.read_parquet(req_path), pl.read_parquet(tgt_path)

    print(f"\nBuilding time split for cutoff={hours}h ...")
    cat_lf = pl.scan_parquet(CATALOG_PATH)
    hist_lf = pl.scan_parquet(HISTORY_PATH)
    req_df, tgt_df = build_time_split(hours * US_IN_HOUR, cat_lf, hist_lf)
    req_df.write_parquet(req_path)
    tgt_df.write_parquet(tgt_path)
    return req_df, tgt_df


def _ensure_stage1_caches(tag: str, req_df: pl.DataFrame, cutoff_us: int) -> tuple[Path, Path]:
    base_path = ARTIFACTS_DIR / f"{tag}_cands_{CAND_VERSION}.parquet"
    if not base_path.exists():
        print(f"Generating {CAND_VERSION} candidates for {tag} (cutoff={cutoff_us // US_IN_HOUR}h) ...")
        cands_df = generate_candidates(req_df, cutoff_us=cutoff_us, top_k_final=DEFAULT_TOP_K_FINAL)
        cands_df.write_parquet(base_path)
        del cands_df
        gc.collect()

    u2u_path = ARTIFACTS_DIR / f"{tag}_u2u_{U2U_VERSION}.parquet"
    if not u2u_path.exists():
        print(f"Generating {U2U_VERSION} U2U cache for {tag} (cutoff={cutoff_us // US_IN_HOUR}h) ...")
        build_u2u_for_split(tag, req_df, cutoff_us=cutoff_us)
        gc.collect()

    return base_path, u2u_path


def _uniform_sample_batch(
        feats_df: pl.DataFrame,
        targets_df: pl.DataFrame,
        slice_idx: int,
        neg_sample_rate: float = NEG_SAMPLE_RATE,
) -> pl.DataFrame:
    tgt = targets_df.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        pl.lit(1, dtype=pl.Int8).alias("label"),
    )
    labeled = feats_df.join(tgt, on=["req_idx", "item_id"], how="left").with_columns(
        pl.col("label").fill_null(0)
    )
    has_pos = labeled.filter(pl.col("label").max().over("req_idx") == 1)
    pos_df = has_pos.filter(pl.col("label") == 1)
    thresh = int(round(neg_sample_rate * 10_000))
    neg_df = has_pos.filter(pl.col("label") == 0).filter(
        (pl.struct(["req_idx", "item_id"]).hash(seed=RANDOM_SEED + slice_idx) % 10_000) < thresh
    )
    return (
        pl.concat([pos_df, neg_df])
        .with_columns((pl.col("req_idx").cast(pl.Int64) + slice_idx * 10_000_000).alias("group_id"))
        .sort(["group_id", "item_id"])
    )


def _prepare_feature_caches(active_cat: pl.DataFrame) -> tuple[Path, Path, Path]:
    train_path = ARTIFACTS_DIR / f"train_feats_{TRAIN_TAG}.parquet"
    val_path = ARTIFACTS_DIR / f"val_feats_{FEAT_VERSION}.parquet"
    test_path = ARTIFACTS_DIR / f"test_feats_{FEAT_VERSION}.parquet"

    if not train_path.exists():
        part_paths: list[Path] = []
        total_rows = 0
        for slice_idx, hours in enumerate(TRAIN_CUTOFF_HOURS, start=1):
            tag = f"train_m{abs(hours)}"
            req_df, tgt_df = _load_or_build_train_split(hours)
            base_path, u2u_path = _ensure_stage1_caches(tag, req_df, hours * US_IN_HOUR)
            slice_out = ARTIFACTS_DIR / f".tmp_train_slice_{slice_idx}_{TRAIN_TAG}.parquet"
            build_features_batched(
                base_path,
                u2u_path,
                req_df,
                hours * US_IN_HOUR,
                out_path=slice_out,
                active_cat=active_cat,
                batch_transform=lambda df, t=tgt_df, s=slice_idx: _uniform_sample_batch(df, t, s),
            )
            st = pl.scan_parquet(slice_out).select(
                pl.len().alias("n"),
                pl.col("group_id").n_unique().alias("nq"),
                pl.col("label").mean().alias("pr"),
            ).collect().to_dicts()[0]
            total_rows += st["n"]
            print(
                f"  Slice {slice_idx} ({hours}h): {st['nq']:,}/{len(req_df):,} queries | "
                f"{st['n']:,} rows | pos_rate={st['pr']:.4f}"
            )
            part_paths.append(slice_out)
            gc.collect()
        pl.scan_parquet(part_paths).sink_parquet(train_path)
        for p in part_paths:
            p.unlink(missing_ok=True)
        print(f"Saved train cache: {train_path.name} ({total_rows:,} rows)")
    else:
        print(f"Using cached {train_path.name}")

    if not val_path.exists():
        val_req, _ = load_or_create_val_split()
        base_path, u2u_path = _ensure_stage1_caches("val", val_req, VAL_CUTOFF_US)
        build_features_batched(base_path, u2u_path, val_req, VAL_CUTOFF_US, out_path=val_path, active_cat=active_cat)
        gc.collect()
    else:
        print(f"Using cached {val_path.name}")

    if not test_path.exists():
        test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
        base_path, u2u_path = _ensure_stage1_caches("test", test_req, TEST_CUTOFF_US)
        build_features_batched(base_path, u2u_path, test_req, TEST_CUTOFF_US, out_path=test_path, active_cat=active_cat)
        gc.collect()
    else:
        print(f"Using cached {test_path.name}")

    return train_path, val_path, test_path


def _group_counts(sorted_ids: np.ndarray) -> np.ndarray:
    assert len(sorted_ids) > 0, "Empty group array"
    assert np.all(sorted_ids[:-1] <= sorted_ids[1:]), "Group IDs must be sorted ascending"
    _, counts = np.unique(sorted_ids, return_counts=True)
    return counts


def _load_train_ureqs() -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for slice_idx, hours in enumerate(TRAIN_CUTOFF_HOURS, start=1):
        req_df = pl.read_parquet(ARTIFACTS_DIR / f"train_m{abs(hours)}_requests.parquet",
                                 columns=["req_idx", "user_id"])
        parts.append(
            req_df.select(
                (pl.col("req_idx").cast(pl.Int64) + slice_idx * 10_000_000).alias("group_id"),
                pl.len().over("user_id").cast(pl.Float32).alias("u_reqs"),
            )
        )
    return pl.concat(parts)


def _compute_row_weights(ids: np.ndarray, id_to_ureqs: pl.DataFrame, id_col: str, alpha: float) -> np.ndarray:
    if alpha == 0.0:
        return np.ones(len(ids), dtype=np.float32)
    u_reqs = (
        pl.DataFrame({id_col: ids})
        .join(id_to_ureqs, on=id_col, how="left", maintain_order="left")["u_reqs"]
        .fill_null(1.0)
        .to_numpy()
        .astype(np.float64)
    )
    w = np.power(u_reqs, -alpha)
    w /= np.mean(w)
    return w.astype(np.float32)


def _build_binned_datasets(
        train_path: Path,
        val_path: Path,
        val_tgt_u: pl.DataFrame,
        pos_req_ids: pl.DataFrame,
        feature_cols: list[str],
        ds_params: dict,
        chunk_size: int = 400_000,
) -> tuple[lgb.Dataset, np.ndarray, lgb.Dataset, np.ndarray]:
    """Стриминговая загрузка в предвыделенный буфер + немедленный construct() для экономии RAM."""
    t0 = time.time()
    n_feats = len(feature_cols)
    f_exprs = [pl.col(c).cast(pl.Float32) for c in feature_cols]

    tr_lf = pl.scan_parquet(train_path)
    n_train = tr_lf.select(pl.len()).collect().item()
    x_train = np.empty((n_train, n_feats), dtype=np.float32)
    y_train = np.empty(n_train, dtype=np.int32)
    g_ids = np.empty(n_train, dtype=np.int64)

    cur = 0
    for offset in range(0, n_train, chunk_size):
        ch = tr_lf.slice(offset, chunk_size).collect()
        m = len(ch)
        x_train[cur: cur + m] = ch.select(f_exprs).to_numpy()
        y_train[cur: cur + m] = ch["label"].to_numpy().astype(np.int32)
        g_ids[cur: cur + m] = ch["group_id"].to_numpy().astype(np.int64)
        cur += m
    assert cur == n_train, f"Train row mismatch: {cur} vs {n_train}"
    g_train = _group_counts(g_ids)

    dtrain = lgb.Dataset(
        x_train,
        label=y_train,
        group=g_train,
        feature_name=feature_cols,
        categorical_feature=["microcat_idx"],
        params=ds_params,
        free_raw_data=True,
    ).construct()
    print(
        f"  Constructed dtrain: {n_train:,} rows ({len(g_train):,} queries), {n_feats} feats in {time.time() - t0:.1f}s")
    del x_train, y_train, g_train
    gc.collect()

    t1 = time.time()
    va_lf = pl.scan_parquet(val_path)
    total_val = va_lf.select(pl.len()).collect().item()
    n_val = va_lf.select("req_idx").join(pos_req_ids.lazy(), on="req_idx", how="semi").select(pl.len()).collect().item()
    x_val = np.empty((n_val, n_feats), dtype=np.float32)
    y_val = np.empty(n_val, dtype=np.int32)
    r_val = np.empty(n_val, dtype=np.uint32)

    cur = 0
    for offset in range(0, total_val, chunk_size):
        ch = va_lf.slice(offset, chunk_size).collect().join(pos_req_ids, on="req_idx", how="semi")
        m = len(ch)
        if m == 0:
            continue
        ch = (
            ch.sort(["req_idx", "item_id"])
            .join(val_tgt_u, on=["req_idx", "item_id"], how="left", maintain_order="left")
            .with_columns(pl.col("label").fill_null(0))
        )
        x_val[cur: cur + m] = ch.select(f_exprs).to_numpy()
        y_val[cur: cur + m] = ch["label"].to_numpy().astype(np.int32)
        r_val[cur: cur + m] = ch["req_idx"].to_numpy().astype(np.uint32)
        cur += m
    assert cur == n_val, f"Val row mismatch: {cur} vs {n_val}"
    g_val = _group_counts(r_val)

    dval = lgb.Dataset(
        x_val,
        label=y_val,
        group=g_val,
        reference=dtrain,
        feature_name=feature_cols,
        categorical_feature=["microcat_idx"],
        params=ds_params,
        free_raw_data=True,
    ).construct()
    print(f"  Constructed dval:   {n_val:,} rows ({len(g_val):,} queries) in {time.time() - t1:.1f}s")
    del x_val, y_val, g_val
    gc.collect()

    return dtrain, g_ids, dval, r_val


def _predict_parquet(
        model: lgb.Booster,
        path: Path,
        feature_cols: list[str],
        to_logit: bool = False,
        chunk_size: int = 600_000,
) -> pl.DataFrame:
    lf = pl.scan_parquet(path)
    total_rows = lf.select(pl.len()).collect().item()
    f_exprs = [pl.col(c).cast(pl.Float32) for c in feature_cols]
    parts: list[pl.DataFrame] = []
    for offset in range(0, total_rows, chunk_size):
        chunk = lf.slice(offset, chunk_size).collect()
        x_chunk = chunk.select(f_exprs).to_numpy()
        preds = model.predict(x_chunk, num_iteration=model.best_iteration).astype(np.float64)
        if to_logit:
            preds = np.clip(preds, 1e-6, 1.0 - 1e-6)
            preds = np.log(preds / (1.0 - preds))
        parts.append(
            chunk.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)).with_columns(
                pl.Series("score", preds.astype(np.float32))
            )
        )
    return pl.concat(parts)


def _rank_top_k(preds_df: pl.DataFrame, top_k: int) -> pl.DataFrame:
    return (
        preds_df.sort(["req_idx", "score", "item_id"], descending=[False, True, False])
        .group_by("req_idx", maintain_order=True)
        .head(top_k)
        .with_columns((pl.int_range(pl.len()).over("req_idx") + 1).cast(pl.UInt16).alias("rank"))
    )


def _print_top_features(model: lgb.Booster, feature_cols: list[str], title: str, top_n: int = 18) -> None:
    gains = model.feature_importance(importance_type="gain")
    top_idx = np.argsort(gains)[::-1][:top_n]
    total_gain = float(np.sum(gains)) + 1e-9
    print(f"\n=== TOP-{top_n} FEATURES BY GAIN ({title}) ===")
    for rank_i, f_i in enumerate(top_idx, start=1):
        print(f"  {rank_i:2d}. {feature_cols[f_i]:<26} {gains[f_i] / total_gain * 100:5.2f}%")


def _print_segments(ranked_val: pl.DataFrame, val_req: pl.DataFrame, val_tgt: pl.DataFrame, title: str) -> None:
    req_cnt = val_req.with_columns(pl.len().over("user_id").alias("u_reqs"))
    print(f"\n=== SEGMENT NDCG@10 ({title} vs v1.2) ===")
    buckets = [
        ("1 req", pl.col("u_reqs") == 1),
        ("2-3 reqs", pl.col("u_reqs").is_between(2, 3)),
        ("4-10 reqs", pl.col("u_reqs").is_between(4, 10)),
        ("11+ reqs", pl.col("u_reqs") >= 11),
    ]
    for label, cond in buckets:
        sub_req = req_cnt.filter(cond)
        sub_tgt = val_tgt.join(sub_req.select("req_idx"), on="req_idx", how="semi")
        sub_pred = ranked_val.join(sub_req.select("req_idx"), on="req_idx", how="semi")
        m = evaluate_predictions(sub_pred.select("req_idx", "item_id", "rank"), sub_tgt, sub_req, k_ndcg=10,
                                 k_recalls=(10, 100))
        ref = V12_SEG_REF[label]
        print(
            f"  {label:<10} (n={len(sub_req):5,}) | NDCG@10={m['NDCG@10']:.5f} ({m['NDCG@10'] - ref:+.5f}) | "
            f"Recall@10={m['Recall@10']:.5f} | Recall@100={m['Recall@100']:.5f}"
        )


def _to_zscore(df: pl.DataFrame, col_out: str) -> pl.DataFrame:
    return df.select(
        "req_idx",
        "item_id",
        (
                (pl.col("score") - pl.col("score").mean().over("req_idx"))
                / (pl.col("score").std().over("req_idx").fill_null(0.0) + 1e-6)
        )
        .cast(pl.Float32)
        .alias(col_out),
    )


def _apply_blend(preds_map: dict[str, pl.DataFrame], names: list[str], weights: tuple[float, ...]) -> pl.DataFrame:
    df = _to_zscore(preds_map[names[0]], "z0")
    for idx, name in enumerate(names[1:], start=1):
        df = df.join(_to_zscore(preds_map[name], f"z{idx}"), on=["req_idx", "item_id"], how="inner")
    expr = pl.sum_horizontal([pl.lit(w, dtype=pl.Float32) * pl.col(f"z{i}") for i, w in enumerate(weights)])
    return df.select("req_idx", "item_id", expr.cast(pl.Float32).alias("score"))


def _search_4way_blend(
        val_map: dict[str, pl.DataFrame],
        names: list[str],
        val_tgt: pl.DataFrame,
        val_req: pl.DataFrame,
        pos_req_ids: pl.DataFrame,
) -> tuple[float, float, float, float]:
    z_df = _to_zscore(val_map[names[0]].join(pos_req_ids, on="req_idx", how="semi"), "z0")
    for idx, name in enumerate(names[1:], start=1):
        z_df = z_df.join(
            _to_zscore(val_map[name].join(pos_req_ids, on="req_idx", how="semi"), f"z{idx}"),
            on=["req_idx", "item_id"],
            how="inner",
        )

    grid: list[tuple[float, float, float, float]] = [
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
        (0.5, 0.5, 0.0, 0.0),
        (0.0, 0.5, 0.5, 0.0),
        (0.0, 0.5, 0.0, 0.5),
        (0.0, 0.6, 0.2, 0.2),
        (0.6, 0.0, 0.2, 0.2),
        (0.25, 0.25, 0.25, 0.25),
        (0.20, 0.40, 0.20, 0.20),
        (0.30, 0.30, 0.20, 0.20),
        (0.40, 0.20, 0.20, 0.20),
        (0.20, 0.30, 0.30, 0.20),
        (0.20, 0.30, 0.20, 0.30),
        (0.15, 0.35, 0.25, 0.25),
        (0.15, 0.45, 0.25, 0.15),
        (0.25, 0.35, 0.25, 0.15),
        (0.30, 0.30, 0.30, 0.10),
        (0.10, 0.40, 0.30, 0.20),
        (0.10, 0.30, 0.30, 0.30),
    ]

    print(f"\n=== 4-WAY Z-SCORE BLEND ({', '.join(names)}) ===")
    best_w = (0.25, 0.25, 0.25, 0.25)
    best_comb = -1.0
    for w in grid:
        scored = z_df.select(
            "req_idx",
            "item_id",
            (w[0] * pl.col("z0") + w[1] * pl.col("z1") + w[2] * pl.col("z2") + w[3] * pl.col("z3"))
            .cast(pl.Float32)
            .alias("score"),
        )
        ranked = _rank_top_k(scored, top_k=10)
        m = evaluate_predictions(ranked.select("req_idx", "item_id", "rank"), val_tgt, val_req, k_ndcg=10,
                                 k_recalls=(10,))
        comb = 0.5 * m["NDCG@10"] + 0.5 * m["NDCG@10_user_macro"]
        print(
            f"  w=({w[0]:.2f},{w[1]:.2f},{w[2]:.2f},{w[3]:.2f}) | "
            f"NDCG@10={m['NDCG@10']:.5f} | user_macro={m['NDCG@10_user_macro']:.5f} | "
            f"avg={comb:.5f} | Recall@10={m['Recall@10']:.5f}"
        )
        if comb > best_comb:
            best_comb = comb
            best_w = w
    return best_w


def main() -> None:
    t_all = time.time()
    prepare_data()
    active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)
    train_path, val_path, test_path = _prepare_feature_caches(active_cat)
    del active_cat
    gc.collect()

    feature_cols = get_feature_cols(pl.scan_parquet(train_path).collect_schema())
    val_req, val_tgt = load_or_create_val_split()
    val_tgt_u = val_tgt.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        pl.lit(1, dtype=pl.Int8).alias("label"),
    )
    pos_req_ids = (
        pl.scan_parquet(val_path)
        .select(pl.col("req_idx").cast(pl.UInt32), "item_id")
        .join(val_tgt_u.lazy(), on=["req_idx", "item_id"], how="semi")
        .select("req_idx")
        .unique()
        .collect()
    )

    train_ureqs = _load_train_ureqs()
    val_ureqs = val_req.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.len().over("user_id").cast(pl.Float32).alias("u_reqs"),
    )

    ds_params = {
        "max_bin": 255,
        "feature_pre_filter": False,
        "force_col_wise": True,
        "data_random_seed": RANDOM_SEED,
        "verbose": -1,
    }
    print(f"\nBuilding binned LightGBM datasets ({len(feature_cols)} features) ...")
    dtrain, g_ids, dval, r_val = _build_binned_datasets(
        train_path, val_path, val_tgt_u, pos_req_ids, feature_cols, ds_params
    )

    common_params = {
        **ds_params,
        "boosting_type": "gbdt",
        "learning_rate": 0.035,
        "num_leaves": 95,
        "min_child_samples": 400,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.45,
        "reg_alpha": 4.0,
        "reg_lambda": 25.0,
        "cat_smooth": 150.0,
        "cat_l2": 30.0,
        "n_jobs": -1,
        "seed": RANDOM_SEED,
        "random_state": RANDOM_SEED,
        "feature_fraction_seed": RANDOM_SEED,
        "bagging_seed": RANDOM_SEED,
        "deterministic": True,
        "first_metric_only": True,
        "metric": ["ndcg"],
        "eval_at": [10],
        "label_gain": [0, 1],
    }

    val_preds_map: dict[str, pl.DataFrame] = {}
    test_preds_map: dict[str, pl.DataFrame] = {}
    metrics_map: dict[str, dict[str, float]] = {}

    def _run_model(name: str, params: dict, alpha: float, to_logit: bool, show_feats: bool = True) -> None:
        print(f"\nTraining {name} (alpha={alpha:.2f}, objective={params['objective']}) ...")
        dtrain.set_weight(_compute_row_weights(g_ids, train_ureqs, "group_id", alpha))
        dval.set_weight(_compute_row_weights(r_val, val_ureqs, "req_idx", alpha))
        t_fit = time.time()
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=3000,
            valid_sets=[dval],
            valid_names=["val_in_pool"],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=True),
                lgb.log_evaluation(period=100),
            ],
        )
        print(f"Finished {name} in {time.time() - t_fit:.1f}s | best_iteration={model.best_iteration}")
        model.save_model(str(ARTIFACTS_DIR / f"{name}_{TRAIN_TAG}.txt"))
        if show_feats:
            _print_top_features(model, feature_cols, name, top_n=18)

        vp = _predict_parquet(model, val_path, feature_cols, to_logit=to_logit)
        tp = _predict_parquet(model, test_path, feature_cols, to_logit=to_logit)
        vp.write_parquet(ARTIFACTS_DIR / f"val_preds_{name}_{TRAIN_TAG}.parquet")
        tp.write_parquet(ARTIFACTS_DIR / f"test_preds_{name}_{TRAIN_TAG}.parquet")
        val_preds_map[name] = vp
        test_preds_map[name] = tp

        ranked_val = _rank_top_k(vp, top_k=100)
        m = evaluate_predictions(ranked_val.select("req_idx", "item_id", "rank"), val_tgt, val_req, k_ndcg=10,
                                 k_recalls=(10, 100))
        metrics_map[name] = m
        print(
            f">>> {name} FULL VAL | NDCG@10={m['NDCG@10']:.5f} | "
            f"user_macro={m['NDCG@10_user_macro']:.5f} | Recall@10={m['Recall@10']:.5f} | Recall@100={m['Recall@100']:.5f}"
        )
        del model, ranked_val
        gc.collect()

    # Сравниваем unweighted (alpha=0.0) против user-balanced (alpha=0.5)
    _run_model("lgb_bin_a0", {**common_params, "objective": "binary"}, alpha=0.0, to_logit=True, show_feats=True)
    _run_model("lgb_bin_a05", {**common_params, "objective": "binary"}, alpha=0.5, to_logit=True, show_feats=True)

    s0 = 0.5 * metrics_map["lgb_bin_a0"]["NDCG@10"] + 0.5 * metrics_map["lgb_bin_a0"]["NDCG@10_user_macro"]
    s05 = 0.5 * metrics_map["lgb_bin_a05"]["NDCG@10"] + 0.5 * metrics_map["lgb_bin_a05"]["NDCG@10_user_macro"]
    best_alpha = 0.5 if s05 >= s0 else 0.0
    a_tag = "a05" if best_alpha == 0.5 else "a0"
    print(f"\nSelected alpha={best_alpha:.2f} for ranking objectives (avg a0={s0:.5f} vs a05={s05:.5f})")

    rank_name = f"lgb_rank_{a_tag}"
    xe_name = f"lgb_xendcg_{a_tag}"
    _run_model(
        rank_name,
        {**common_params, "objective": "lambdarank", "lambdarank_truncation_level": 10},
        alpha=best_alpha,
        to_logit=False,
        show_feats=True,
    )
    _run_model(
        xe_name,
        {**common_params, "objective": "rank_xendcg"},
        alpha=best_alpha,
        to_logit=False,
        show_feats=False,
    )

    del dtrain, dval, g_ids, r_val
    gc.collect()

    model_names = ["lgb_bin_a0", "lgb_bin_a05", rank_name, xe_name]
    best_w = _search_4way_blend(val_preds_map, model_names, val_tgt, val_req, pos_req_ids)

    warm_items = (
        pl.scan_parquet(HISTORY_PATH)
        .filter(pl.col("event_time_offset_us") <= VAL_CUTOFF_US)
        .select("item_id")
        .unique()
        .collect()
    )
    best_val = _apply_blend(val_preds_map, model_names, best_w)
    best_val_ranked = _rank_top_k(best_val, top_k=100)
    final_metrics = evaluate_predictions(
        best_val_ranked.select("req_idx", "item_id", "rank"),
        val_tgt,
        val_req,
        k_ndcg=10,
        k_recalls=(10, 100),
        warm_items=warm_items,
    )
    print(f"\n=== BEST v1.3 BLEND ON VAL ({model_names}, w={best_w}) ===")
    for k, v in final_metrics.items():
        print(f"  {k}: {v:.5f}")
    print("  (v1.2 ref: NDCG@10=0.18179 | user_macro=0.21702 | Recall@10=0.24642 | Recall@100=0.42804 | LB=0.17647)")
    _print_segments(best_val_ranked, val_req, val_tgt, "v1.3 blend")

    test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
    best_test = _apply_blend(test_preds_map, model_names, best_w)
    save_submission(_rank_top_k(best_test, top_k=10), test_req, OUTPUTS_DIR / "answer.csv")
    print(f"Total time: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
