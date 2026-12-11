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
from src.features import build_features, get_feature_cols
from src.generators import generate_candidates
from src.metrics import evaluate_predictions
from src.prepare import prepare_data
from src.validation import build_time_split, load_or_create_val_split

TRAIN_CUTOFF_HOURS = (-48, -72, -96)
NEG_SAMPLE_RATE = 0.35
FEAT_VERSION = "v1"
TRAIN_TAG = f"{FEAT_VERSION}_unif35"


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
    print(f"  Split {tag}: {len(req_df):,} requests | {len(tgt_df):,} targets")
    return req_df, tgt_df


def _load_or_build_cands(tag: str, req_df: pl.DataFrame, cutoff_us: int, top_k_final: int = 150) -> pl.DataFrame:
    cands_path = ARTIFACTS_DIR / f"{tag}_cands.parquet"
    if cands_path.exists():
        print(f"Loading cached candidates: {cands_path.name}")
        return pl.read_parquet(cands_path)
    print(f"Generating candidates for {tag} (cutoff={cutoff_us // US_IN_HOUR}h) ...")
    cands_df = generate_candidates(req_df, cutoff_us=cutoff_us, top_k_final=top_k_final)
    cands_df.write_parquet(cands_path)
    return cands_df


def _uniform_sample_train_slice(
        feats_df: pl.DataFrame,
        targets_df: pl.DataFrame,
        slice_idx: int,
        neg_sample_rate: float = NEG_SAMPLE_RATE,
) -> pl.DataFrame:
    """
    Равномерное сэмплирование негативов без смещения по рангу Stage 1:
    каждый негатив на позициях 1..150 оставляется с одинаковой вероятностью neg_sample_rate.
    """
    tgt = targets_df.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        pl.lit(1, dtype=pl.Int8).alias("label"),
    )
    labeled = feats_df.join(tgt, on=["req_idx", "item_id"], how="left").with_columns(
        pl.col("label").fill_null(0)
    )
    has_pos = labeled.filter(pl.col("label").max().over("req_idx") == 1)
    n_total_q = feats_df["req_idx"].n_unique()
    n_kept_q = has_pos["req_idx"].n_unique()

    pos_df = has_pos.filter(pl.col("label") == 1)
    thresh = int(round(neg_sample_rate * 10_000))
    neg_df = has_pos.filter(pl.col("label") == 0).filter(
        (pl.struct(["req_idx", "item_id"]).hash(seed=RANDOM_SEED + slice_idx) % 10_000) < thresh
    )

    sampled = (
        pl.concat([pos_df, neg_df])
        .with_columns((pl.col("req_idx").cast(pl.Int64) + slice_idx * 10_000_000).alias("group_id"))
        .sort(["group_id", "item_id"])
    )
    print(
        f"  Uniform slice {slice_idx}: kept {n_kept_q:,}/{n_total_q:,} queries | "
        f"{len(sampled):,} rows | pos_rate={sampled['label'].mean():.4f}"
    )
    return sampled


def _prepare_feature_caches(active_cat: pl.DataFrame) -> tuple[Path, Path, Path]:
    train_path = ARTIFACTS_DIR / f"train_feats_{TRAIN_TAG}.parquet"
    val_path = ARTIFACTS_DIR / f"val_feats_{FEAT_VERSION}.parquet"
    test_path = ARTIFACTS_DIR / f"test_feats_{FEAT_VERSION}.parquet"

    if not train_path.exists():
        sampled_parts: list[pl.DataFrame] = []
        for slice_idx, hours in enumerate(TRAIN_CUTOFF_HOURS, start=1):
            req_df, tgt_df = _load_or_build_train_split(hours)
            cands_df = _load_or_build_cands(f"train_m{abs(hours)}", req_df, hours * US_IN_HOUR, top_k_final=150)
            feats_df = build_features(cands_df, req_df, hours * US_IN_HOUR, active_cat=active_cat)
            del cands_df
            gc.collect()
            sampled_parts.append(_uniform_sample_train_slice(feats_df, tgt_df, slice_idx=slice_idx))
            del feats_df
            gc.collect()
        train_df = pl.concat(sampled_parts)
        train_df.write_parquet(train_path)
        print(f"Saved unbiased train cache to {train_path.name} ({len(train_df):,} rows)")
        del train_df, sampled_parts
        gc.collect()
    else:
        print(f"Using cached {train_path.name}")

    if not val_path.exists():
        val_req, _ = load_or_create_val_split()
        val_cands = _load_or_build_cands("val", val_req, VAL_CUTOFF_US, top_k_final=150)
        val_feats = build_features(val_cands, val_req, VAL_CUTOFF_US, active_cat=active_cat)
        val_feats.write_parquet(val_path)
        del val_cands, val_feats
        gc.collect()
    else:
        print(f"Using cached {val_path.name}")

    if not test_path.exists():
        test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
        test_cands = _load_or_build_cands("test", test_req, TEST_CUTOFF_US, top_k_final=150)
        test_feats = build_features(test_cands, test_req, TEST_CUTOFF_US, active_cat=active_cat)
        test_feats.write_parquet(test_path)
        del test_cands, test_feats
        gc.collect()
    else:
        print(f"Using cached {test_path.name}")

    return train_path, val_path, test_path


def _group_counts(sorted_ids: np.ndarray) -> np.ndarray:
    assert len(sorted_ids) > 0, "Empty group array"
    assert np.all(sorted_ids[:-1] <= sorted_ids[1:]), "Group IDs must be sorted ascending"
    _, counts = np.unique(sorted_ids, return_counts=True)
    return counts


def _predict_parquet(
        model: lgb.Booster,
        path: Path,
        feature_cols: list[str],
        to_logit: bool = False,
        chunk_size: int = 1_000_000,
) -> pl.DataFrame:
    lf = pl.scan_parquet(path)
    total_rows = lf.select(pl.len()).collect().item()
    parts: list[pl.DataFrame] = []
    for offset in range(0, total_rows, chunk_size):
        chunk = lf.slice(offset, chunk_size).collect()
        x_chunk = chunk.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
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


def _quick_heuristic_refs(val_path: Path, val_tgt: pl.DataFrame, val_req: pl.DataFrame) -> None:
    ref_df = (
        pl.scan_parquet(val_path)
        .select(
            pl.col("req_idx").cast(pl.UInt32),
            "item_id",
            pl.when(pl.col("r_funnel") < 999)
            .then(10_000.0 + pl.col("s_funnel"))
            .when(pl.col("r_pop_loc72") < 999)
            .then(500.0 - pl.col("r_pop_loc72").cast(pl.Float32))
            .otherwise(100.0 - pl.col("r_pop_reg24").cast(pl.Float32))
            .alias("h_base"),
            pl.when(pl.col("r_funnel") < 999)
            .then(10_000.0 + pl.col("s_funnel"))
            .otherwise(pl.col("s_u2i_knn"))
            .alias("h_funnel_u2i"),
        )
        .collect()
    )
    print("\n=== REFERENCE HEURISTICS (inside top-150 pool) ===")
    for label, col in [("funnel -> pop_loc72", "h_base"), ("funnel -> u2i_knn", "h_funnel_u2i")]:
        ranked = _rank_top_k(ref_df.select("req_idx", "item_id", pl.col(col).alias("score")), top_k=10)
        m = evaluate_predictions(ranked.select("req_idx", "item_id", "rank"), val_tgt, val_req, k_ndcg=10,
                                 k_recalls=(10,))
        print(
            f"  {label:<22} | NDCG@10={m['NDCG@10']:.5f} | "
            f"user_macro={m['NDCG@10_user_macro']:.5f} | Recall@10={m['Recall@10']:.5f}"
        )


def _build_lgb_datasets(
        train_path: Path,
        val_path: Path,
        val_tgt_u: pl.DataFrame,
        pos_req_ids: pl.DataFrame,
        feature_cols: list[str],
        include_train_group: bool,
) -> tuple[lgb.Dataset, lgb.Dataset]:
    train_df = pl.read_parquet(train_path)
    x_train = train_df.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y_train = train_df["label"].to_numpy().astype(np.int32)
    g_train = _group_counts(train_df["group_id"].to_numpy()) if include_train_group else None
    del train_df
    gc.collect()

    dtrain = lgb.Dataset(
        x_train,
        label=y_train,
        group=g_train,
        feature_name=feature_cols,
        categorical_feature=["microcat_idx"],
        free_raw_data=True,
    )
    del x_train, y_train, g_train
    gc.collect()

    val_es = (
        pl.scan_parquet(val_path)
        .join(pos_req_ids.lazy(), on="req_idx", how="semi")
        .collect()
        .join(val_tgt_u, on=["req_idx", "item_id"], how="left")
        .with_columns(pl.col("label").fill_null(0))
        .sort(["req_idx", "item_id"])
    )
    x_val = val_es.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy()
    y_val = val_es["label"].to_numpy().astype(np.int32)
    g_val = _group_counts(val_es["req_idx"].to_numpy())
    del val_es
    gc.collect()

    dval = lgb.Dataset(
        x_val,
        label=y_val,
        group=g_val,
        reference=dtrain,
        feature_name=feature_cols,
        categorical_feature=["microcat_idx"],
        free_raw_data=True,
    )
    del x_val, y_val, g_val
    gc.collect()
    return dtrain, dval


def _print_top_features(model: lgb.Booster, feature_cols: list[str], title: str, top_n: int = 20) -> None:
    gains = model.feature_importance(importance_type="gain")
    top_idx = np.argsort(gains)[::-1][:top_n]
    total_gain = float(np.sum(gains)) + 1e-9
    print(f"\n=== TOP-{top_n} FEATURES BY GAIN ({title}) ===")
    for rank_i, f_i in enumerate(top_idx, start=1):
        print(f"  {rank_i:2d}. {feature_cols[f_i]:<26} {gains[f_i] / total_gain * 100:5.2f}%")


def _zscore_blend(df_a: pl.DataFrame, df_b: pl.DataFrame, w_a: float) -> pl.DataFrame:
    return (
        df_a.rename({"score": "sa"})
        .join(df_b.rename({"score": "sb"}), on=["req_idx", "item_id"], how="inner")
        .with_columns(
            ((pl.col("sa") - pl.col("sa").mean().over("req_idx")) / (pl.col("sa").std().over("req_idx") + 1e-6)).alias(
                "za"),
            ((pl.col("sb") - pl.col("sb").mean().over("req_idx")) / (pl.col("sb").std().over("req_idx") + 1e-6)).alias(
                "zb"),
        )
        .select(
            "req_idx",
            "item_id",
            (w_a * pl.col("za") + (1.0 - w_a) * pl.col("zb")).cast(pl.Float32).alias("score"),
        )
    )


def main() -> None:
    t_all = time.time()
    prepare_data()
    active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)
    train_path, val_path, test_path = _prepare_feature_caches(active_cat)
    del active_cat
    gc.collect()

    feature_cols = get_feature_cols(pl.scan_parquet(train_path).collect_schema())
    val_req, val_tgt = load_or_create_val_split()
    _quick_heuristic_refs(val_path, val_tgt, val_req)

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

    common_params = {
        "boosting_type": "gbdt",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 300,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 2.0,
        "reg_lambda": 15.0,
        "cat_smooth": 100.0,
        "cat_l2": 20.0,
        "max_bin": 255,
        "n_jobs": -1,
        "random_state": RANDOM_SEED,
        "deterministic": True,
        "force_col_wise": True,
        "first_metric_only": True,
        "verbose": -1,
    }

    configs = [
        (
            "lgb_bin",
            {**common_params, "objective": "binary", "metric": ["ndcg"], "eval_at": [10]},
            True,
            True,
        ),
        (
            "lgb_rank",
            {
                **common_params,
                "objective": "lambdarank",
                "metric": ["ndcg"],
                "eval_at": [10],
                "lambdarank_truncation_level": 8,
                "label_gain": [0, 1],
            },
            True,
            False,
        ),
    ]

    val_preds_map: dict[str, pl.DataFrame] = {}
    test_preds_map: dict[str, pl.DataFrame] = {}

    for name, params, use_train_group, to_logit in configs:
        print(f"\nTraining {name} ({len(feature_cols)} features) ...")
        dtrain, dval = _build_lgb_datasets(
            train_path, val_path, val_tgt_u, pos_req_ids, feature_cols, include_train_group=use_train_group
        )
        t_fit = time.time()
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=2000,
            valid_sets=[dval],
            valid_names=["val_in_pool"],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=True),
                lgb.log_evaluation(period=100),
            ],
        )
        print(f"Finished {name} in {time.time() - t_fit:.1f}s | best_iteration={model.best_iteration}")
        del dtrain, dval
        gc.collect()

        model.save_model(str(ARTIFACTS_DIR / f"{name}_{TRAIN_TAG}.txt"))
        _print_top_features(model, feature_cols, name, top_n=15)

        vp = _predict_parquet(model, val_path, feature_cols, to_logit=to_logit)
        tp = _predict_parquet(model, test_path, feature_cols, to_logit=to_logit)
        vp.write_parquet(ARTIFACTS_DIR / f"val_preds_{name}_{TRAIN_TAG}.parquet")
        tp.write_parquet(ARTIFACTS_DIR / f"test_preds_{name}_{TRAIN_TAG}.parquet")
        val_preds_map[name] = vp
        test_preds_map[name] = tp

        ranked_val = _rank_top_k(vp, top_k=100)
        m = evaluate_predictions(ranked_val.select("req_idx", "item_id", "rank"), val_tgt, val_req, k_ndcg=10,
                                 k_recalls=(10, 100))
        print(
            f">>> {name} FULL VAL | NDCG@10={m['NDCG@10']:.5f} | "
            f"user_macro={m['NDCG@10_user_macro']:.5f} | Recall@10={m['Recall@10']:.5f} | Recall@100={m['Recall@100']:.5f}"
        )
        del model, ranked_val
        gc.collect()

    print("\n=== Z-SCORE BLEND SEARCH (w * lgb_bin + (1 - w) * lgb_rank) ===")
    best_w = 1.0
    best_ndcg = -1.0
    for w in (1.0, 0.75, 0.5, 0.25, 0.0):
        blended = _zscore_blend(val_preds_map["lgb_bin"], val_preds_map["lgb_rank"], w_a=w)
        ranked = _rank_top_k(blended, top_k=10)
        m = evaluate_predictions(ranked.select("req_idx", "item_id", "rank"), val_tgt, val_req, k_ndcg=10,
                                 k_recalls=(10,))
        print(
            f"  w_bin={w:.2f} | NDCG@10={m['NDCG@10']:.5f} | "
            f"user_macro={m['NDCG@10_user_macro']:.5f} | Recall@10={m['Recall@10']:.5f}"
        )
        if m["NDCG@10"] > best_ndcg:
            best_ndcg = m["NDCG@10"]
            best_w = w

    warm_items = (
        pl.scan_parquet(HISTORY_PATH)
        .filter(pl.col("event_time_offset_us") <= VAL_CUTOFF_US)
        .select("item_id")
        .unique()
        .collect()
    )
    best_val = _zscore_blend(val_preds_map["lgb_bin"], val_preds_map["lgb_rank"], w_a=best_w)
    best_val_ranked = _rank_top_k(best_val, top_k=100)
    final_metrics = evaluate_predictions(
        best_val_ranked.select("req_idx", "item_id", "rank"),
        val_tgt,
        val_req,
        k_ndcg=10,
        k_recalls=(10, 100),
        warm_items=warm_items,
    )
    print(f"\n=== BEST MODEL ON VAL (w_bin={best_w:.2f}) ===")
    for k, v in final_metrics.items():
        print(f"  {k}: {v:.5f}")

    test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
    best_test = _zscore_blend(test_preds_map["lgb_bin"], test_preds_map["lgb_rank"], w_a=best_w)
    save_submission(_rank_top_k(best_test, top_k=10), test_req, OUTPUTS_DIR / "answer.csv")
    print(f"Total time: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
