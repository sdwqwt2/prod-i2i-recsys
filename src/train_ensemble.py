from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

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
    US_IN_HOUR,
    VAL_CUTOFF_US,
)
from src.features import META_COLS, build_features_batched
from src.generators import CAND_VERSION, DEFAULT_TOP_K_FINAL, generate_candidates
from src.prepare import prepare_data
from src.u2u import U2U_VERSION, build_u2u_for_split
from src.validation import build_time_split, load_or_create_val_split

CUTOFF_HOURS_4D = (-48, -72, -96, -120)
CUTOFF_HOURS_7D = (-48, -72, -96, -120, -144, -168, -192)
NEG_SAMPLE_RATE_7D = 0.18
SLICE_DECAY_7D = 0.96

TRAIN_4D_PATH = ARTIFACTS_DIR / "train_feats_v3_4d_unif25.parquet"
TRAIN_7D_PATH = ARTIFACTS_DIR / "train_feats_v3_7d_unif18.parquet"
VAL_FEATS_PATH = ARTIFACTS_DIR / "val_feats_v3.parquet"
TEST_FEATS_PATH = ARTIFACTS_DIR / "test_feats_v3.parquet"

ALPHA_DIR = ARTIFACTS_DIR / "ens_preds_alpha"
ENS_DIR = ARTIFACTS_DIR / "ens_preds"
MODELS_DIR = ARTIFACTS_DIR / "ens_models"
LOG_PATH = ARTIFACTS_DIR / "experiment_log.csv"
BEST_ALPHA_PATH = ENS_DIR / "best_alpha.json"
TRAIN_7D_V4_PATH = ARTIFACTS_DIR / "train_feats_v4_7d_unif18.parquet"
VAL_FEATS_V4_PATH = ARTIFACTS_DIR / "val_feats_v4.parquet"
TEST_FEATS_V4_PATH = ARTIFACTS_DIR / "test_feats_v4.parquet"
MODEL_PREFIX = ""
MODEL_FILTER: set[str] | None = None


def _should_run_model(raw_name: str, force: bool) -> tuple[str, bool]:
    full_name = f"{MODEL_PREFIX}{raw_name}"
    if MODEL_FILTER is not None and raw_name not in MODEL_FILTER and full_name not in MODEL_FILTER:
        return full_name, False
    done = (
        not force
        and (ENS_DIR / f"val_preds_{full_name}.parquet").exists()
        and (ENS_DIR / f"test_preds_{full_name}.parquet").exists()
    )
    return full_name, not done

NO_RRF_COLS = {
    "rrf_raw",
    "rrf_u2i",
    "rrf_u2i_rel_max",
    "rrf_u2i_z",
    "rrf_u2u",
    "rrf_u2u_rel_max",
    "rrf_u2u_z",
    "rrf_u2u_diff_max",
    "rrf_i2i",
    "rrf_i2i_rel_max",
    "rrf_i2i_z",
    "rrf_clean",
}

V13_SEG_REF = {
    "1 req": 0.24725,
    "2-3 reqs": 0.23461,
    "4-10 reqs": 0.19424,
    "11+ reqs": 0.16229,
}

DISCOUNTS_10 = (1.0 / np.log2(np.arange(1, 11) + 1.0)).astype(np.float64)
IDCG_10_TABLE = np.concatenate([[1.0], np.cumsum(DISCOUNTS_10)])

MC_BYTES = np.empty(128, dtype=object)
for _mc_i in range(128):
    MC_BYTES[_mc_i] = str(_mc_i).encode("utf-8")


@dataclass
class EvalContext:
    val_req: pl.DataFrame
    val_tgt: pl.DataFrame
    val_tgt_u: pl.DataFrame
    pos_req_ids: pl.DataFrame
    pos_req_arr: np.ndarray
    pos_user_fold: np.ndarray
    pos_seg_id: np.ndarray
    idcg10: np.ndarray
    n_rel: np.ndarray
    w_micro: np.ndarray
    w_macro: np.ndarray
    w_test: np.ndarray
    w_obj: np.ndarray
    n_total_reqs: int
    n_total_users: int
    seg_totals: dict[int, int]
    val_ureqs: pl.DataFrame
    warm_items: pl.DataFrame | None = None


def _ureq_bin_expr(col: pl.Expr) -> pl.Expr:
    return (
        pl.when(col <= 1).then(0)
        .when(col == 2).then(1)
        .when(col == 3).then(2)
        .when(col <= 5).then(3)
        .when(col <= 10).then(4)
        .when(col <= 20).then(5)
        .otherwise(6)
        .cast(pl.Int8)
    )


def _seg_id_expr(col: pl.Expr) -> pl.Expr:
    return (
        pl.when(col == 1).then(0)
        .when(col.is_between(2, 3)).then(1)
        .when(col.is_between(4, 10)).then(2)
        .otherwise(3)
        .cast(pl.Int8)
    )


SEG_LABELS = {0: "1 req", 1: "2-3 reqs", 2: "4-10 reqs", 3: "11+ reqs"}
BIN_LABELS = {0: "1", 1: "2", 2: "3", 3: "4-5", 4: "6-10", 5: "11-20", 6: "21+"}


def add_extra_features(df: pl.DataFrame) -> pl.DataFrame:
    """28 построчных v3.5 признаков без группового сдвига при сэмплировании негативов."""
    c = lambda name: pl.col(name).cast(pl.Float32)
    f32 = lambda val: pl.lit(val, dtype=pl.Float32)

    age_clip = c("i_age_hours").clip(lower_bound=f32(0.5), upper_bound=f32(24.0))
    same_f = c("same_loc")

    out = df.with_columns(
        (c("s_u2i_knn_rel_max") * c("u2u_g1_rel_max")).clip(lower_bound=f32(0.0)).sqrt().alias("geom_u2i_u2u"),
        (c("s_u2i_knn_rec_rel_max") * c("u2u_rec_g2_rel_max")).clip(lower_bound=f32(0.0)).sqrt().alias("geom_rec_u2u"),
        (c("s_u2i_knn_int_rel_max") * c("u2u_int_rel_max")).clip(lower_bound=f32(0.0)).sqrt().alias("geom_int_u2u"),
        (c("rrf_u2u") + c("rrf_i2i")).alias("rrf_clean"),
        (c("u2u_g1_z") * c("s_u2i_knn_z")).alias("u2u_x_u2i_z"),
        (c("u2u_g1_z") - c("s_u2i_knn_z")).alias("u2u_minus_u2i_z"),
        (c("s_u2i_knn_rel_max") * same_f).alias("s_u2i_knn_x_same_loc"),
        (c("s_u2i_knn_rec_rel_max") * same_f).alias("s_u2i_rec_x_same_loc"),
        (c("s_i2i_knn_rel_max") * same_f).alias("s_i2i_knn_x_same_loc"),
        (c("in_funnel") * same_f).alias("in_funnel_x_same_loc"),
        (c("ui_has_fav") * same_f).alias("fav_x_same_loc"),
        (c("ui_has_fav") * c("u2u_g1_z")).alias("fav_x_u2u_z"),
        (c("ui_seen") * c("u2u_g1_z")).alias("seen_x_u2u_z"),
        (c("i_msgs_24h") / age_clip).fill_null(f32(0.0)).alias("i_msg_vph_24h"),
        (c("i_favs_24h") / age_clip).fill_null(f32(0.0)).alias("i_fav_vph_24h"),
        (c("i_uniq_users_24h") / age_clip).fill_null(f32(0.0)).alias("i_uniq_vph_24h"),
        (c("i_msgs_6h") / (c("i_msgs_24h") + f32(0.5))).alias("i_msg_vel_6_24"),
        (c("i_age_hours") <= f32(6.0)).fill_null(False).cast(pl.Float32).alias("is_new_6h"),
        (c("i_age_hours") <= f32(24.0)).fill_null(False).cast(pl.Float32).alias("is_new_24h"),
        (c("i_recency_hours") / (c("i_age_hours") + f32(1.0))).fill_null(f32(1.0)).alias("i_recency_over_age"),
        (c("u2u_rec_g2") / (c("u_rec_max_twin_sim") + f32(1e-4))).alias("u2u_rec_norm_maxsim"),
        (f32(1.0) / (f32(1.0) + c("ui_hours_since_last") / f32(6.0))).fill_null(f32(0.0)).alias("ui_recency_decay_6h"),
        (f32(1.0) / (f32(1.0) + c("ui_hours_since_fav") / f32(24.0))).fill_null(f32(0.0)).alias("ui_fav_decay_24h"),
        (c("ui_seen") * c("i_vel_6_24")).alias("ui_seen_x_i_vel"),
        (c("ui_seen") * c("i_msgs_6h")).alias("ui_seen_x_i_msgs_6h"),
        pl.when(c("r_funnel") < f32(999.0))
        .then(f32(1.0) / (f32(1.0) + c("r_funnel")))
        .otherwise(f32(0.0))
        .alias("inv_r_funnel"),
        pl.when(c("r_u2u_g1") < f32(999.0))
        .then(f32(1.0) / (f32(1.0) + c("r_u2u_g1")))
        .otherwise(f32(0.0))
        .alias("inv_r_u2u_g1"),
        pl.when(c("r_u2i_knn") < f32(999.0))
        .then(f32(1.0) / (f32(1.0) + c("r_u2i_knn")))
        .otherwise(f32(0.0))
        .alias("inv_r_u2i_knn"),
    )
    if "als_rec_u_cos_z" in out.columns and "seq_u5_fwd_prob_sum" in out.columns:
        out = out.with_columns(
            (c("als_rec_u_cos") - c("als_u_cos")).alias("als_rec_minus_base_cos"),
            (c("als_rec_u_dot") - c("als_u_dot")).alias("als_rec_minus_base_dot"),
            (c("als_u_cos") * same_f).alias("als_u_cos_x_same_loc"),
            (c("als_rec_u_cos") * same_f).alias("als_rec_u_cos_x_same_loc"),
            (c("als_u5_noself_cos") * same_f).alias("als_u5_x_same_loc"),
            (c("als_rec_u_cos_z") * c("u2u_g1_z")).alias("als_rec_x_u2u_z"),
            (c("als_u_cos_z") - c("u2u_g1_z")).alias("als_u_cos_minus_u2u_z"),
            (c("als_rec_u_cos") * c("ui_seen")).alias("als_rec_x_seen"),
            (c("als_rec_u_cos") * c("ui_has_fav")).alias("als_rec_x_fav"),
            (c("seq_u5_fwd_prob_sum") * same_f).alias("seq_u5_x_same_loc"),
            (c("seq_anc_fwd_prob") * same_f).alias("seq_anc_x_same_loc"),
            (c("geo_loc_trans_prob") / (c("geo_loc_self_prob") + f32(1e-4))).alias("geo_loc_trans_rel_self"),
        )
    return out


def get_v35_feature_cols(parquet_path: Path, drop_rrf: bool = False) -> list[str]:
    sample = add_extra_features(pl.scan_parquet(parquet_path).head(1).collect())
    cols = [c for c in sample.columns if c not in META_COLS]
    if drop_rrf:
        cols = [c for c in cols if c not in NO_RRF_COLS]
    return cols


def _iter_group_spans(group_arr: np.ndarray, target_rows: int = 350_000) -> Iterator[tuple[int, int]]:
    n = len(group_arr)
    start = 0
    while start < n:
        end = min(start + target_rows, n)
        while end < n and group_arr[end] == group_arr[end - 1]:
            end += 1
        yield start, end - start
        start = end


def _group_counts(sorted_ids: np.ndarray) -> np.ndarray:
    assert len(sorted_ids) > 0, "Empty group array"
    assert np.all(sorted_ids[:-1] <= sorted_ids[1:]), "Group IDs must be sorted ascending"
    _, counts = np.unique(sorted_ids, return_counts=True)
    return counts


def _load_slice_ureqs(cutoff_hours: tuple[int, ...]) -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for slice_idx, h in enumerate(cutoff_hours, start=1):
        req_df = pl.read_parquet(ARTIFACTS_DIR / f"train_m{abs(h)}_requests.parquet", columns=["req_idx", "user_id"])
        parts.append(
            req_df.select(
                (pl.col("req_idx").cast(pl.Int64) + slice_idx * 10_000_000).alias("group_id"),
                pl.len().over("user_id").cast(pl.Float32).alias("u_reqs"),
            )
        )
    return pl.concat(parts)


def _compute_query_weights(
        ids: np.ndarray,
        id_to_ureqs: pl.DataFrame,
        id_col: str,
        alpha: float,
        slice_decay: float = 1.0,
) -> np.ndarray:
    u_reqs = (
        pl.DataFrame({id_col: ids})
        .join(id_to_ureqs, on=id_col, how="left", maintain_order="left")["u_reqs"]
        .cast(pl.Float64)
        .fill_null(1.0)
        .to_numpy()
    )
    w = np.ones(len(ids), dtype=np.float64) if alpha == 0.0 else np.power(u_reqs, -alpha)
    if slice_decay != 1.0 and id_col == "group_id":
        slice_idx = np.maximum((ids // 10_000_000) - 1, 0)
        w *= np.power(slice_decay, slice_idx)
    w /= np.mean(w)
    return w.astype(np.float32)


def _select_es_req_ids(ctx: EvalContext, max_queries: int | None) -> pl.DataFrame:
    if max_queries is None or max_queries >= len(ctx.pos_req_ids):
        return ctx.pos_req_ids.sort("req_idx")
    return (
        ctx.val_req.select(pl.col("req_idx").cast(pl.UInt32), "user_id")
        .join(ctx.pos_req_ids, on="req_idx", how="semi")
        .with_columns(pl.col("user_id").hash(seed=RANDOM_SEED + 777).alias("_uh"))
        .sort(["_uh", "req_idx"])
        .head(max_queries)
        .select("req_idx")
        .sort("req_idx")
    )


def build_eval_context(print_bins: bool = False, load_warm: bool = False) -> EvalContext:
    val_req, val_tgt = load_or_create_val_split()
    val_req = val_req.with_columns(pl.col("req_idx").cast(pl.UInt32)).sort("req_idx")
    val_tgt_u = val_tgt.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        pl.lit(1, dtype=pl.Int8).alias("label"),
    )
    test_req = pl.read_parquet(REQUESTS_PATH, columns=["user_id"])

    val_bins = (
        val_req.with_columns(pl.len().over("user_id").alias("u_reqs"))
        .with_columns(_ureq_bin_expr(pl.col("u_reqs")).alias("bin"))
        .group_by("bin")
        .agg(pl.len().alias("v_cnt"))
    )
    test_bins = (
        test_req.with_columns(pl.len().over("user_id").alias("u_reqs"))
        .with_columns(_ureq_bin_expr(pl.col("u_reqs")).alias("bin"))
        .group_by("bin")
        .agg(pl.len().alias("t_cnt"))
    )
    bin_tbl = (
        pl.DataFrame({"bin": pl.Series(range(7), dtype=pl.Int8)})
        .join(val_bins, on="bin", how="left")
        .join(test_bins, on="bin", how="left")
        .with_columns(pl.col("v_cnt").fill_null(1), pl.col("t_cnt").fill_null(0))
        .with_columns(
            (pl.col("v_cnt") / pl.col("v_cnt").sum()).alias("p_val"),
            (pl.col("t_cnt") / pl.col("t_cnt").sum()).alias("p_test"),
        )
        .with_columns((pl.col("p_test") / pl.col("p_val")).alias("test_w"))
    )
    if print_bins:
        print("\n=== REQUESTS-PER-USER DISTRIBUTION (TEST vs VAL) ===")
        for row in bin_tbl.sort("bin").iter_rows(named=True):
            lbl = BIN_LABELS[row["bin"]]
            print(
                f"  u_reqs {lbl:<5} | TEST={row['p_test'] * 100:5.1f}% | "
                f"VAL={row['p_val'] * 100:5.1f}% | weight={row['test_w']:.2f}x"
            )

    rq_sizes = val_tgt_u.group_by("req_idx").agg(pl.len().alias("n_rel"))
    val_base = (
        val_req.select("req_idx", "user_id")
        .with_columns(pl.len().over("user_id").alias("u_reqs"))
        .with_columns(
            _ureq_bin_expr(pl.col("u_reqs")).alias("bin"),
            _seg_id_expr(pl.col("u_reqs")).alias("seg_id"),
            (pl.col("user_id").hash(seed=RANDOM_SEED + 313) % 5).cast(pl.Int8).alias("fold"),
        )
        .join(bin_tbl.select("bin", "test_w"), on="bin", how="left")
        .join(rq_sizes, on="req_idx", how="left")
        .with_columns(pl.col("test_w") / pl.col("test_w").mean())
        .sort("req_idx")
    )

    pos_req_ids = (
        pl.scan_parquet(VAL_FEATS_PATH)
        .select(pl.col("req_idx").cast(pl.UInt32), "item_id")
        .join(val_tgt_u.lazy(), on=["req_idx", "item_id"], how="semi")
        .select("req_idx")
        .unique()
        .sort("req_idx")
        .collect()
    )
    pos_df = pos_req_ids.join(val_base, on="req_idx", how="left", maintain_order="left")
    n_total_reqs = len(val_base)
    n_total_users = int(val_base["user_id"].n_unique())

    n_rel = pos_df["n_rel"].to_numpy().astype(np.int32)
    idcg10 = IDCG_10_TABLE[np.minimum(n_rel, 10)]
    w_micro = np.full(len(pos_df), 1.0 / n_total_reqs, dtype=np.float64)
    w_macro = 1.0 / (n_total_users * pos_df["u_reqs"].to_numpy().astype(np.float64))
    w_test = pos_df["test_w"].to_numpy().astype(np.float64) / n_total_reqs
    w_obj = 0.45 * w_test + 0.35 * w_macro + 0.20 * w_micro

    seg_cnt_df = val_base.group_by("seg_id").len()
    seg_totals = {int(r["seg_id"]): int(r["len"]) for r in seg_cnt_df.iter_rows(named=True)}
    val_ureqs = val_base.select("req_idx", pl.col("u_reqs").cast(pl.Float32))

    warm_items = None
    if load_warm:
        warm_items = (
            pl.scan_parquet(HISTORY_PATH)
            .filter(pl.col("event_time_offset_us") <= VAL_CUTOFF_US)
            .select("item_id")
            .unique()
            .collect()
        )

    return EvalContext(
        val_req=val_req,
        val_tgt=val_tgt,
        val_tgt_u=val_tgt_u,
        pos_req_ids=pos_req_ids,
        pos_req_arr=pos_df["req_idx"].to_numpy().astype(np.uint32),
        pos_user_fold=pos_df["fold"].to_numpy().astype(np.int8),
        pos_seg_id=pos_df["seg_id"].to_numpy().astype(np.int8),
        idcg10=idcg10,
        n_rel=n_rel,
        w_micro=w_micro,
        w_macro=w_macro,
        w_test=w_test,
        w_obj=w_obj,
        n_total_reqs=n_total_reqs,
        n_total_users=n_total_users,
        seg_totals=seg_totals,
        val_ureqs=val_ureqs,
        warm_items=warm_items,
    )


def _rank_top_k(preds_df: pl.DataFrame, top_k: int) -> pl.DataFrame:
    return (
        preds_df.sort(["req_idx", "score", "item_id"], descending=[False, True, False])
        .group_by("req_idx", maintain_order=True)
        .head(top_k)
        .with_columns((pl.int_range(pl.len()).over("req_idx") + 1).cast(pl.UInt16).alias("rank"))
    )


def evaluate_val_scores(
        preds_df: pl.DataFrame,
        ctx: EvalContext,
        compute_warm: bool = False,
) -> tuple[dict[str, float], dict[int, float]]:
    """Точный расчёт всех метрик по полным 49,547 запросам валидации."""
    sub = preds_df.with_columns(pl.col("req_idx").cast(pl.UInt32)).join(ctx.pos_req_ids, on="req_idx", how="semi")
    ranked = _rank_top_k(sub, top_k=100)
    hits = ranked.join(ctx.val_tgt_u.select("req_idx", "item_id"), on=["req_idx", "item_id"], how="inner")

    dcg10_df = (
        hits.filter(pl.col("rank") <= 10)
        .with_columns((1.0 / (pl.col("rank") + 1).log(base=2)).alias("dcg"))
        .group_by("req_idx")
        .agg(pl.col("dcg").sum())
    )
    h10_df = hits.filter(pl.col("rank") <= 10).group_by("req_idx").agg(pl.len().alias("h10"))
    h100_df = hits.group_by("req_idx").agg(pl.len().alias("h100"))

    joined = (
        ctx.pos_req_ids.join(dcg10_df, on="req_idx", how="left", maintain_order="left")
        .join(h10_df, on="req_idx", how="left", maintain_order="left")
        .join(h100_df, on="req_idx", how="left", maintain_order="left")
    )
    ndcg10_arr = joined["dcg"].fill_null(0.0).to_numpy() / ctx.idcg10
    rec10_arr = joined["h10"].fill_null(0).to_numpy() / ctx.n_rel
    rec100_arr = joined["h100"].fill_null(0).to_numpy() / ctx.n_rel

    metrics = {
        "NDCG@10": float(np.dot(ctx.w_micro, ndcg10_arr)),
        "user_macro": float(np.dot(ctx.w_macro, ndcg10_arr)),
        "test_w_NDCG@10": float(np.dot(ctx.w_test, ndcg10_arr)),
        "composite": float(np.dot(ctx.w_obj, ndcg10_arr)),
        "Recall@10": float(np.sum(rec10_arr) / ctx.n_total_reqs),
        "Recall@100": float(np.sum(rec100_arr) / ctx.n_total_reqs),
    }

    if compute_warm and ctx.warm_items is not None:
        wt = ctx.val_tgt_u.select("req_idx", "item_id").join(ctx.warm_items, on="item_id", how="semi")
        wrq = wt.group_by("req_idx").agg(pl.len().alias("nrw"))
        wh = ranked.join(wt, on=["req_idx", "item_id"], how="inner").group_by("req_idx").agg(pl.len().alias("nhw"))
        metrics["Recall@100_warm"] = float(
            wrq.join(wh, on="req_idx", how="left")
            .select((pl.col("nhw").fill_null(0) / pl.col("nrw")).mean())
            .item()
        )

    seg_scores: dict[int, float] = {}
    for sid, total_n in ctx.seg_totals.items():
        mask = ctx.pos_seg_id == sid
        seg_scores[sid] = float(np.sum(ndcg10_arr[mask]) / total_n)

    return metrics, seg_scores


def _print_seg_table(seg_scores: dict[int, float], title: str) -> None:
    print(f"\n=== SEGMENTS: {title} (vs v1.3 LB=0.17996) ===")
    for sid in (0, 1, 2, 3):
        lbl = SEG_LABELS[sid]
        val = seg_scores[sid]
        ref = V13_SEG_REF[lbl]
        print(f"  {lbl:<10} | NDCG@10={val:.5f} ({val - ref:+.5f})")


def _append_log(row: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp",
        "stage",
        "model",
        "n_feats",
        "alpha",
        "best_iter",
        "NDCG@10",
        "user_macro",
        "test_w_NDCG@10",
        "composite",
        "Recall@10",
        "Recall@100",
        "elapsed_s",
    ]
    write_header = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def _load_best_alpha(cli_alpha: float | None, default_alpha: float = 0.70) -> float:
    if cli_alpha is not None:
        return cli_alpha
    if BEST_ALPHA_PATH.exists():
        data = json.loads(BEST_ALPHA_PATH.read_text(encoding="utf-8"))
        return float(data["best_alpha"])
    return default_alpha


def _read_matrix(
        parquet_path: Path,
        feature_cols: list[str],
        group_col: str,
        keep_ids: np.ndarray | None = None,
        val_tgt_u: pl.DataFrame | None = None,
        split_cat: bool = False,
        chunk_rows: int = 350_000,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Стриминговая загрузка матрицы с выравниванием по группам для контроля RAM."""
    all_g = pl.read_parquet(parquet_path, columns=[group_col])[group_col].to_numpy()
    if keep_ids is not None:
        keep_sorted = np.sort(keep_ids)
        pos = np.searchsorted(keep_sorted, all_g)
        in_b = pos < len(keep_sorted)
        keep_mask_all = np.zeros(len(all_g), dtype=bool)
        keep_mask_all[in_b] = keep_sorted[pos[in_b]] == all_g[in_b]
        n_rows = int(np.sum(keep_mask_all))
    else:
        keep_mask_all = None
        n_rows = len(all_g)

    num_cols = [c for c in feature_cols if c != "microcat_idx"] if split_cat else feature_cols
    num_exprs = [pl.col(c).cast(pl.Float32) for c in num_cols]

    x_num = np.empty((n_rows, len(num_cols)), dtype=np.float32)
    x_cat = np.empty((n_rows, 1), dtype=object) if split_cat else None
    y_arr = np.empty(n_rows, dtype=np.int32)
    g_arr = np.empty(n_rows, dtype=np.int64)

    lf = pl.scan_parquet(parquet_path)
    cur = 0
    for offset, length in _iter_group_spans(all_g, target_rows=chunk_rows):
        if keep_mask_all is not None:
            sub_mask = keep_mask_all[offset: offset + length]
            if not np.any(sub_mask):
                continue
            ch = lf.slice(offset, length).collect().filter(pl.Series(sub_mask))
        else:
            ch = lf.slice(offset, length).collect()

        if val_tgt_u is not None:
            ch = (
                ch.with_columns(pl.col("req_idx").cast(pl.UInt32))
                .join(val_tgt_u, on=["req_idx", "item_id"], how="left", maintain_order="left")
                .with_columns(pl.col("label").fill_null(0))
            )

        ch = add_extra_features(ch)
        m = len(ch)
        x_num[cur: cur + m] = ch.select(num_exprs).to_numpy()
        if x_cat is not None:
            mc_raw = ch["microcat_idx"].fill_null(0).to_numpy()
            mc_int = np.clip(mc_raw.astype(np.int32, copy=False), 0, 127)
            x_cat[cur: cur + m, 0] = MC_BYTES[mc_int]
        y_arr[cur: cur + m] = ch["label"].to_numpy().astype(np.int32, copy=False)
        g_arr[cur: cur + m] = ch[group_col].to_numpy().astype(np.int64, copy=False)
        cur += m

    assert cur == n_rows, f"Row count mismatch while reading {parquet_path.name}: {cur} vs {n_rows}"
    assert len(g_arr) == 0 or np.all(g_arr[:-1] <= g_arr[1:]), f"{parquet_path.name} is not sorted by {group_col}"
    return x_num, x_cat, y_arr, g_arr


def _build_lgb_pair(
        train_path: Path,
        feature_cols: list[str],
        ctx: EvalContext,
        val_es_queries: int,
        ds_params: dict,
        smoke_train_ids: np.ndarray | None = None,
) -> tuple[lgb.Dataset, np.ndarray, lgb.Dataset, np.ndarray]:
    t0 = time.time()
    x_tr, _, y_tr, g_tr = _read_matrix(train_path, feature_cols, "group_id", keep_ids=smoke_train_ids)
    counts_tr = _group_counts(g_tr)
    dtrain = lgb.Dataset(
        x_tr,
        label=y_tr,
        group=counts_tr,
        feature_name=feature_cols,
        categorical_feature=["microcat_idx"],
        params=ds_params,
        free_raw_data=True,
    ).construct()
    print(
        f"  LGB dtrain: {len(g_tr):,} rows ({len(counts_tr):,} q), {len(feature_cols)} feats ({time.time() - t0:.1f}s)")
    del x_tr, y_tr, counts_tr
    gc.collect()

    t1 = time.time()
    es_ids = _select_es_req_ids(ctx, val_es_queries)["req_idx"].to_numpy()
    x_va, _, y_va, g_va = _read_matrix(
        VAL_FEATS_PATH, feature_cols, "req_idx", keep_ids=es_ids, val_tgt_u=ctx.val_tgt_u
    )
    counts_va = _group_counts(g_va)
    dval = lgb.Dataset(
        x_va,
        label=y_va,
        group=counts_va,
        reference=dtrain,
        feature_name=feature_cols,
        categorical_feature=["microcat_idx"],
        params=ds_params,
        free_raw_data=True,
    ).construct()
    print(f"  LGB dval:   {len(g_va):,} rows ({len(counts_va):,} q) ({time.time() - t1:.1f}s)")
    del x_va, y_va, counts_va
    gc.collect()
    return dtrain, g_tr, dval, g_va.astype(np.uint32)


def _predict_lgb(
        model: lgb.Booster,
        path: Path,
        feature_cols: list[str],
        to_logit: bool,
        chunk_size: int = 500_000,
) -> pl.DataFrame:
    lf = pl.scan_parquet(path)
    total = lf.select(pl.len()).collect().item()
    f_exprs = [pl.col(c).cast(pl.Float32) for c in feature_cols]
    parts: list[pl.DataFrame] = []
    for offset in range(0, total, chunk_size):
        ch = add_extra_features(lf.slice(offset, chunk_size).collect())
        x_ch = ch.select(f_exprs).to_numpy()
        preds = model.predict(x_ch, num_iteration=model.best_iteration).astype(np.float64)
        if to_logit:
            preds = np.clip(preds, 1e-6, 1.0 - 1e-6)
            preds = np.log(preds / (1.0 - preds))
        parts.append(
            ch.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)).with_columns(
                pl.Series("score", preds.astype(np.float32))
            )
        )
    return pl.concat(parts)


def _make_quantized_cb_pair(
        train_path: Path,
        feature_cols: list[str],
        train_ureqs: pl.DataFrame,
        ctx: EvalContext,
        alpha: float,
        slice_decay: float,
        val_es_queries: int,
        use_group_weight: bool,
        border_count: int = 128,
        smoke_train_ids: np.ndarray | None = None,
):
    from catboost import FeaturesData, Pool

    num_cols = [c for c in feature_cols if c != "microcat_idx"]
    borders_path = ARTIFACTS_DIR / ".tmp_cb_borders.tsv"
    borders_path.unlink(missing_ok=True)

    t0 = time.time()
    x_tr, c_tr, y_tr, g_tr = _read_matrix(
        train_path, feature_cols, "group_id", keep_ids=smoke_train_ids, split_cat=True
    )
    w_tr = _compute_query_weights(g_tr, train_ureqs, "group_id", alpha=alpha, slice_decay=slice_decay)
    fd_tr = FeaturesData(
        num_feature_data=np.ascontiguousarray(x_tr, dtype=np.float32),
        cat_feature_data=np.ascontiguousarray(c_tr, dtype=object),
        num_feature_names=num_cols,
        cat_feature_names=["microcat_idx"],
    )
    y_tr_use = y_tr.astype(np.float32) if use_group_weight else y_tr
    p_tr = Pool(
        data=fd_tr,
        label=y_tr_use,
        group_id=g_tr,
        weight=None,
        group_weight=w_tr,
        thread_count=-1,
    )
    p_tr.quantize(border_count=border_count, nan_mode="Min", task_type="CPU")
    p_tr.save_quantization_borders(str(borders_path))
    print(f"  CB train pool quantized: {len(g_tr):,} rows, {len(feature_cols)} feats ({time.time() - t0:.1f}s)")
    del fd_tr, x_tr, c_tr, y_tr, y_tr_use, g_tr, w_tr
    gc.collect()

    t1 = time.time()
    es_ids = _select_es_req_ids(ctx, val_es_queries)["req_idx"].to_numpy()
    x_va, c_va, y_va, g_va = _read_matrix(
        VAL_FEATS_PATH, feature_cols, "req_idx", keep_ids=es_ids, val_tgt_u=ctx.val_tgt_u, split_cat=True
    )
    w_va = _compute_query_weights(g_va.astype(np.uint32), ctx.val_ureqs, "req_idx", alpha=alpha, slice_decay=1.0)
    fd_va = FeaturesData(
        num_feature_data=np.ascontiguousarray(x_va, dtype=np.float32),
        cat_feature_data=np.ascontiguousarray(c_va, dtype=object),
        num_feature_names=num_cols,
        cat_feature_names=["microcat_idx"],
    )
    y_va_use = y_va.astype(np.float32) if use_group_weight else y_va
    p_va = Pool(
        data=fd_va,
        label=y_va_use,
        group_id=g_va,
        weight=None,
        group_weight=w_va,
        thread_count=-1,
    )
    p_va.quantize(input_borders=str(borders_path), task_type="CPU")
    borders_path.unlink(missing_ok=True)
    print(f"  CB val pool quantized:   {len(g_va):,} rows ({len(es_ids):,} q) ({time.time() - t1:.1f}s)")
    del fd_va, x_va, c_va, y_va, y_va_use, g_va, w_va
    gc.collect()
    return p_tr, p_va


def _cb_predict_raw(model, pool) -> np.ndarray:
    """Унифицированный raw-инференс для CatBoostClassifier и CatBoostRanker."""
    from catboost import CatBoostClassifier

    if isinstance(model, CatBoostClassifier):
        raw = model.predict(pool, prediction_type="RawFormulaVal", thread_count=-1)
    else:
        raw = model.predict(pool, thread_count=-1)
    return np.asarray(raw, dtype=np.float32).ravel()


def _predict_catboost(model, path: Path, feature_cols: list[str], chunk_size: int = 350_000) -> pl.DataFrame:
    from catboost import FeaturesData, Pool

    num_cols = [c for c in feature_cols if c != "microcat_idx"]
    num_exprs = [pl.col(c).cast(pl.Float32) for c in num_cols]
    lf = pl.scan_parquet(path)
    total = lf.select(pl.len()).collect().item()
    parts: list[pl.DataFrame] = []
    for offset in range(0, total, chunk_size):
        ch = add_extra_features(lf.slice(offset, chunk_size).collect())
        x_num = np.ascontiguousarray(ch.select(num_exprs).to_numpy(), dtype=np.float32)
        mc_int = np.clip(ch["microcat_idx"].fill_null(0).to_numpy().astype(np.int32, copy=False), 0, 127)
        x_cat = np.ascontiguousarray(MC_BYTES[mc_int].reshape(-1, 1), dtype=object)
        pool = Pool(
            data=FeaturesData(
                num_feature_data=x_num,
                cat_feature_data=x_cat,
                num_feature_names=num_cols,
                cat_feature_names=["microcat_idx"],
            ),
            thread_count=-1,
        )
        preds = _cb_predict_raw(model, pool)
        parts.append(
            ch.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)).with_columns(
                pl.Series("score", preds)
            )
        )
    return pl.concat(parts)


def _predict_xgb(model, path: Path, feature_cols: list[str], chunk_size: int = 400_000) -> pl.DataFrame:
    import xgboost as xgb

    ftypes = ["c" if c == "microcat_idx" else "q" for c in feature_cols]
    f_exprs = [pl.col(c).cast(pl.Float32) for c in feature_cols]
    lf = pl.scan_parquet(path)
    total = lf.select(pl.len()).collect().item()
    best_end = int(model.best_iteration) + 1
    parts: list[pl.DataFrame] = []
    for offset in range(0, total, chunk_size):
        ch = add_extra_features(lf.slice(offset, chunk_size).collect())
        dch = xgb.DMatrix(ch.select(f_exprs).to_numpy(), feature_types=ftypes, enable_categorical=True)
        preds = np.asarray(
            model.predict(dch, iteration_range=(0, best_end), output_margin=True),
            dtype=np.float32,
        ).ravel()
        parts.append(
            ch.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)).with_columns(
                pl.Series("score", preds)
            )
        )
    return pl.concat(parts)


def stage_smoke(ctx: EvalContext) -> None:
    print(f"\n=== SMOKE CHECK ({'v4' if MODEL_PREFIX else 'v3.5'}) ===")
    smoke_tr_path = TRAIN_7D_PATH if MODEL_PREFIX == "v4_" else smoke_tr_path
    smoke_hours = CUTOFF_HOURS_7D if MODEL_PREFIX == "v4_" else smoke_hours
    for p in (smoke_tr_path, VAL_FEATS_PATH, TEST_FEATS_PATH):
        assert p.exists(), f"Missing required cache: {p}"
        print(f"  OK {p.name} ({p.stat().st_size / 1e9:.2f} GB)")

    free_gb = shutil.disk_usage(ARTIFACTS_DIR).free / 1e9
    print(f"  Free disk space: {free_gb:.1f} GB (recommended >= 8 GB for build7d + models)")

    feat_cols = get_v35_feature_cols(smoke_tr_path, drop_rrf=False)
    feat_norrf = get_v35_feature_cols(smoke_tr_path, drop_rrf=True)
    print(f"  Features v3.5: full={len(feat_cols)}, no_rrf={len(feat_norrf)}")

    smoke_tr_ids = (
        pl.scan_parquet(smoke_tr_path)
        .select("group_id")
        .unique()
        .sort("group_id")
        .head(180)
        .collect()["group_id"]
        .to_numpy()
    )
    x_chk, _, _, _ = _read_matrix(smoke_tr_path, feat_cols, "group_id", keep_ids=smoke_tr_ids[:30])
    assert not np.isinf(x_chk).any(), "Found inf in v3.5 features!"
    print("  OK no inf values in v3.5 features")

    train_ureqs = _load_slice_ureqs(smoke_hours)
    ds_params = {"max_bin": 255, "feature_pre_filter": False, "force_col_wise": True, "verbose": -1}
    dtr, g_tr, dva, g_va = _build_lgb_pair(
        smoke_tr_path, feat_cols, ctx, val_es_queries=80, ds_params=ds_params, smoke_train_ids=smoke_tr_ids
    )
    w_tr = _compute_query_weights(g_tr, train_ureqs, "group_id", alpha=0.7)
    w_va = _compute_query_weights(g_va, ctx.val_ureqs, "req_idx", alpha=0.7)
    dtr.set_weight(w_tr)
    dva.set_weight(w_va)
    for obj in ("binary", "lambdarank", "rank_xendcg"):
        m = lgb.train(
            {**ds_params, "objective": obj, "metric": ["ndcg"], "eval_at": [10], "num_leaves": 15},
            dtr,
            num_boost_round=5,
            valid_sets=[dva],
            callbacks=[lgb.log_evaluation(period=0)],
        )
        assert m.current_iteration() == 5
    print("  OK LightGBM (binary, lambdarank, rank_xendcg)")
    del dtr, dva
    gc.collect()

    from catboost import CatBoostClassifier, CatBoostRanker, FeaturesData, Pool

    for loss_fn, use_gw in (("Logloss", False), ("QuerySoftMax", True)):
        p_tr, p_va = _make_quantized_cb_pair(
            smoke_tr_path,
            feat_cols,
            train_ureqs,
            ctx,
            alpha=0.7,
            slice_decay=1.0,
            val_es_queries=80,
            use_group_weight=use_gw,
            border_count=64,
            smoke_train_ids=smoke_tr_ids,
        )
        cb_kwargs = dict(
            loss_function=loss_fn,
            eval_metric="NDCG:top=10",
            iterations=5,
            depth=4,
            rsm=0.5,
            border_count=64,
            one_hot_max_size=32,
            max_ctr_complexity=1,
            allow_writing_files=False,
            verbose=0,
        )
        cb = CatBoostRanker(**cb_kwargs) if use_gw else CatBoostClassifier(**cb_kwargs)
        cb.fit(p_tr, eval_set=p_va, use_best_model=True)
        num_cols = [c for c in feat_cols if c != "microcat_idx"]
        x_s, c_s, _, _ = _read_matrix(
            VAL_FEATS_PATH, feat_cols, "req_idx", keep_ids=ctx.pos_req_arr[:5], val_tgt_u=ctx.val_tgt_u, split_cat=True
        )
        pr = _cb_predict_raw(
            cb,
            Pool(
                FeaturesData(
                    num_feature_data=x_s,
                    cat_feature_data=c_s,
                    num_feature_names=num_cols,
                    cat_feature_names=["microcat_idx"],
                ),
                thread_count=-1,
            ),
        )
        assert len(pr) == len(x_s)
        del p_tr, p_va, cb
        gc.collect()
    print("  OK CatBoost (Logloss, QuerySoftMax, FeaturesData, quantization)")

    try:
        import xgboost as xgb

        ftypes = ["c" if c == "microcat_idx" else "q" for c in feat_cols]
        x_tr, _, y_tr, g_tr = _read_matrix(smoke_tr_path, feat_cols, "group_id", keep_ids=smoke_tr_ids)
        x_va, _, y_va, g_va = _read_matrix(
            VAL_FEATS_PATH, feat_cols, "req_idx", keep_ids=ctx.pos_req_arr[:80], val_tgt_u=ctx.val_tgt_u
        )
        w_tr = _compute_query_weights(g_tr, train_ureqs, "group_id", alpha=0.7)
        w_va = _compute_query_weights(g_va.astype(np.uint32), ctx.val_ureqs, "req_idx", alpha=0.7)
        _, tr_first = np.unique(g_tr, return_index=True)
        _, va_first = np.unique(g_va, return_index=True)
        for obj, grp_w in (("binary:logistic", False), ("rank:ndcg", True)):
            dtr_x = xgb.QuantileDMatrix(
                x_tr,
                label=y_tr,
                qid=g_tr if grp_w else None,
                weight=w_tr[tr_first] if grp_w else w_tr,
                feature_types=ftypes,
                enable_categorical=True,
                max_bin=64,
            )
            dva_x = xgb.QuantileDMatrix(
                x_va,
                label=y_va,
                qid=g_va,
                weight=w_va[va_first],
                ref=dtr_x,
                feature_types=ftypes,
                enable_categorical=True,
                max_bin=64,
            )
            bst = xgb.train(
                {
                    "objective": obj,
                    "eval_metric": "ndcg@10",
                    "tree_method": "hist",
                    "max_bin": 64,
                    "max_depth": 4,
                    "max_cat_to_onehot": 32,
                    "verbosity": 0,
                },
                dtr_x,
                num_boost_round=5,
                evals=[(dva_x, "val")],
                early_stopping_rounds=10,
                verbose_eval=False,
            )
            assert bst.num_boosted_rounds() == 5
            d_chk = xgb.DMatrix(x_va[:10], feature_types=ftypes, enable_categorical=True)
            pr_x = np.asarray(
                bst.predict(d_chk, iteration_range=(0, int(bst.best_iteration) + 1), output_margin=True),
                dtype=np.float32,
            ).ravel()
            assert len(pr_x) == 10
        print(f"  OK XGBoost {xgb.__version__} (binary:logistic, rank:ndcg, QuantileDMatrix)")
    except ImportError:
        print(
            "  INFO xgboost not installed (optional: run `pip install xgboost` before boarding for a 3rd GBDT family)")

    print("SMOKE CHECK PASSED!")


def stage_alpha(ctx: EvalContext, val_es_lgb: int, force: bool) -> None:
    ALPHA_DIR.mkdir(parents=True, exist_ok=True)
    ENS_DIR.mkdir(parents=True, exist_ok=True)
    train_ureqs = _load_slice_ureqs(CUTOFF_HOURS_4D)
    ds_params = {
        "max_bin": 255,
        "feature_pre_filter": False,
        "force_col_wise": True,
        "data_random_seed": RANDOM_SEED,
        "verbose": -1,
    }
    base_params = {
        **ds_params,
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.035,
        "num_leaves": 95,
        "min_child_samples": 400,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.42,
        "reg_alpha": 4.0,
        "reg_lambda": 25.0,
        "cat_smooth": 150.0,
        "cat_l2": 30.0,
        "n_jobs": -1,
        "seed": RANDOM_SEED,
        "deterministic": True,
        "first_metric_only": True,
        "metric": ["ndcg"],
        "eval_at": [10],
    }

    alphas = (0.50, 0.70, 0.85, 1.00)
    feat_full = get_v35_feature_cols(TRAIN_4D_PATH, drop_rrf=False)
    need_any = force or any(not (ALPHA_DIR / f"val_preds_a{int(round(a * 100))}.parquet").exists() for a in alphas)
    dtr = dva = g_tr = g_va = None
    if need_any:
        print(f"\n=== STAGE ALPHA SWEEP (4d cache, {len(feat_full)} feats) ===")
        dtr, g_tr, dva, g_va = _build_lgb_pair(TRAIN_4D_PATH, feat_full, ctx, val_es_lgb, ds_params)

    results: dict[float, dict[str, float]] = {}
    for a in alphas:
        tag = f"a{int(round(a * 100))}"
        vp_path = ALPHA_DIR / f"val_preds_{tag}.parquet"
        t0 = time.time()
        best_it: int | str = ""
        if vp_path.exists() and not force:
            vp = pl.read_parquet(vp_path)
            print(f"Loaded cached {vp_path.name}")
        else:
            dtr.set_weight(_compute_query_weights(g_tr, train_ureqs, "group_id", alpha=a))
            dva.set_weight(_compute_query_weights(g_va, ctx.val_ureqs, "req_idx", alpha=a))
            print(f"\nTraining lgb_bin alpha={a:.2f} ...")
            model = lgb.train(
                base_params,
                dtr,
                num_boost_round=3000,
                valid_sets=[dva],
                valid_names=["val_es"],
                callbacks=[lgb.early_stopping(100, verbose=True), lgb.log_evaluation(100)],
            )
            best_it = int(model.best_iteration)
            vp = _predict_lgb(model, VAL_FEATS_PATH, feat_full, to_logit=True)
            vp.write_parquet(vp_path)
            del model
            gc.collect()

        m, seg = evaluate_val_scores(vp, ctx)
        results[a] = m
        dt = time.time() - t0
        print(
            f">>> alpha={a:.2f} | NDCG@10={m['NDCG@10']:.5f} | user_macro={m['user_macro']:.5f} | "
            f"test_w={m['test_w_NDCG@10']:.5f} | comp={m['composite']:.5f} | "
            f"R@10={m['Recall@10']:.5f} | R@100={m['Recall@100']:.5f} | 1req={seg[0]:.5f}"
        )
        if best_it != "":
            _append_log(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "stage": "alpha",
                    "model": f"lgb_bin_4d_{tag}",
                    "n_feats": len(feat_full),
                    "alpha": a,
                    "best_iter": best_it,
                    **m,
                    "elapsed_s": round(dt, 1),
                }
            )

    del dtr, dva
    gc.collect()

    best_a = max(alphas, key=lambda x: results[x]["composite"])
    BEST_ALPHA_PATH.write_text(
        json.dumps({"best_alpha": best_a, "results": {str(k): v for k, v in results.items()}}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved best_alpha={best_a:.2f} -> {BEST_ALPHA_PATH.name}")

    # Быстрая абляция drop_rrf при лучшем alpha
    feat_nr = get_v35_feature_cols(TRAIN_4D_PATH, drop_rrf=True)
    nr_path = ALPHA_DIR / f"val_preds_a{int(round(best_a * 100))}_norrf.parquet"
    if not nr_path.exists() or force:
        t0 = time.time()
        print(f"\nAblation: lgb_bin WITHOUT rrf_* ({len(feat_nr)} feats, alpha={best_a:.2f}) ...")
        dtr_n, g_tr_n, dva_n, g_va_n = _build_lgb_pair(TRAIN_4D_PATH, feat_nr, ctx, val_es_lgb, ds_params)
        dtr_n.set_weight(_compute_query_weights(g_tr_n, train_ureqs, "group_id", alpha=best_a))
        dva_n.set_weight(_compute_query_weights(g_va_n, ctx.val_ureqs, "req_idx", alpha=best_a))
        model_n = lgb.train(
            base_params,
            dtr_n,
            num_boost_round=3000,
            valid_sets=[dva_n],
            valid_names=["val_es"],
            callbacks=[lgb.early_stopping(100, verbose=True), lgb.log_evaluation(100)],
        )
        vp_n = _predict_lgb(model_n, VAL_FEATS_PATH, feat_nr, to_logit=True)
        vp_n.write_parquet(nr_path)
        m_n, seg_n = evaluate_val_scores(vp_n, ctx)
        print(
            f">>> no_rrf a={best_a:.2f} | NDCG@10={m_n['NDCG@10']:.5f} | user_macro={m_n['user_macro']:.5f} | "
            f"test_w={m_n['test_w_NDCG@10']:.5f} | comp={m_n['composite']:.5f} | 1req={seg_n[0]:.5f}"
        )
        _append_log(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "stage": "alpha",
                "model": f"lgb_bin_4d_a{int(round(best_a * 100))}_norrf",
                "n_feats": len(feat_nr),
                "alpha": best_a,
                "best_iter": int(model_n.best_iteration),
                **m_n,
                "elapsed_s": round(time.time() - t0, 1),
            }
        )
        del dtr_n, dva_n, model_n
        gc.collect()


def _uniform_sample(feats_df: pl.DataFrame, targets_df: pl.DataFrame, slice_idx: int, neg_rate: float) -> pl.DataFrame:
    tgt = targets_df.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        pl.lit(1, dtype=pl.Int8).alias("label"),
    )
    labeled = feats_df.join(tgt, on=["req_idx", "item_id"], how="left").with_columns(pl.col("label").fill_null(0))
    has_pos = labeled.filter(pl.col("label").max().over("req_idx") == 1)
    pos_df = has_pos.filter(pl.col("label") == 1)
    thresh = int(round(neg_rate * 10_000))
    neg_df = has_pos.filter(pl.col("label") == 0).filter(
        (pl.struct(["req_idx", "item_id"]).hash(seed=RANDOM_SEED + slice_idx) % 10_000) < thresh
    )
    return (
        pl.concat([pos_df, neg_df])
        .with_columns((pl.col("req_idx").cast(pl.Int64) + slice_idx * 10_000_000).alias("group_id"))
        .sort(["group_id", "item_id"])
    )


def stage_build7d(force: bool) -> None:
    if TRAIN_7D_PATH.exists() and not force:
        n_r = pl.scan_parquet(TRAIN_7D_PATH).select(pl.len()).collect().item()
        print(f"Using cached {TRAIN_7D_PATH.name} ({n_r:,} rows)")
        return

    t_all = time.time()
    free_gb = shutil.disk_usage(ARTIFACTS_DIR).free / 1e9
    print(
        f"\n=== BUILDING 7-DAY TRAIN CACHE ({CUTOFF_HOURS_7D}, neg_rate={NEG_SAMPLE_RATE_7D}) | free={free_gb:.1f} GB ===")
    prepare_data()
    active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)
    cat_lf = pl.scan_parquet(CATALOG_PATH)
    hist_lf = pl.scan_parquet(HISTORY_PATH)

    slice_paths: list[Path] = []
    total_rows = 0
    total_q = 0

    for slice_idx, h in enumerate(CUTOFF_HOURS_7D, start=1):
        tag = f"train_m{abs(h)}"
        req_p = ARTIFACTS_DIR / f"{tag}_requests.parquet"
        tgt_p = ARTIFACTS_DIR / f"{tag}_targets.parquet"
        if req_p.exists() and tgt_p.exists():
            req_df, tgt_df = pl.read_parquet(req_p), pl.read_parquet(tgt_p)
        else:
            print(f"\nBuilding split {tag} (cutoff={h}h) ...")
            req_df, tgt_df = build_time_split(h * US_IN_HOUR, cat_lf, hist_lf)
            req_df.write_parquet(req_p)
            tgt_df.write_parquet(tgt_p)

        base_p = ARTIFACTS_DIR / f"{tag}_cands_{CAND_VERSION}.parquet"
        if not base_p.exists():
            print(f"Generating {CAND_VERSION} candidates for {tag} ...")
            cands = generate_candidates(req_df, cutoff_us=h * US_IN_HOUR, top_k_final=DEFAULT_TOP_K_FINAL)
            cands.write_parquet(base_p)
            del cands
            gc.collect()

        u2u_p = ARTIFACTS_DIR / f"{tag}_u2u_{U2U_VERSION}.parquet"
        if not u2u_p.exists():
            print(f"Generating {U2U_VERSION} U2U for {tag} ...")
            _ = build_u2u_for_split(tag, req_df, cutoff_us=h * US_IN_HOUR)
            del _
            gc.collect()

        sl_out = ARTIFACTS_DIR / f".tmp_7d_slice_{slice_idx}.parquet"
        if not sl_out.exists() or force:
            build_features_batched(
                base_p,
                u2u_p,
                req_df,
                h * US_IN_HOUR,
                out_path=sl_out,
                active_cat=active_cat,
                batch_transform=lambda df, t=tgt_df, s=slice_idx: _uniform_sample(df, t, s, NEG_SAMPLE_RATE_7D),
            )
        st = (
            pl.scan_parquet(sl_out)
            .select(
                pl.len().alias("n"),
                pl.col("group_id").n_unique().alias("nq"),
                pl.col("label").mean().alias("pr"),
            )
            .collect()
            .to_dicts()[0]
        )
        total_rows += int(st["n"])
        total_q += int(st["nq"])
        print(
            f"  Slice {slice_idx}/7 ({h}h): {st['nq']:,}/{len(req_df):,} q | {st['n']:,} rows | pos_rate={st['pr']:.4f}")
        slice_paths.append(sl_out)
        gc.collect()

    pl.concat([pl.scan_parquet(p) for p in slice_paths], how="vertical").sink_parquet(TRAIN_7D_PATH)
    g_chk = pl.read_parquet(TRAIN_7D_PATH, columns=["group_id"])["group_id"].to_numpy()
    if len(g_chk) > 1 and not np.all(g_chk[:-1] <= g_chk[1:]):
        print("  Re-sorting 7d cache by (group_id, item_id) ...")
        tmp_unsorted = TRAIN_7D_PATH.with_suffix(".unsorted.parquet")
        TRAIN_7D_PATH.rename(tmp_unsorted)
        pl.scan_parquet(tmp_unsorted).sort(["group_id", "item_id"]).sink_parquet(TRAIN_7D_PATH)
        tmp_unsorted.unlink(missing_ok=True)
    for p in slice_paths:
        p.unlink(missing_ok=True)
    print(f"Saved {TRAIN_7D_PATH.name}: {total_rows:,} rows ({total_q:,} queries) in {time.time() - t_all:.1f}s")


def _save_and_report(
        stage: str,
        name: str,
        vp: pl.DataFrame,
        tp: pl.DataFrame,
        ctx: EvalContext,
        n_feats: int,
        alpha: float,
        best_iter: int,
        dt: float,
) -> None:
    ENS_DIR.mkdir(parents=True, exist_ok=True)
    vp.write_parquet(ENS_DIR / f"val_preds_{name}.parquet")
    tp.write_parquet(ENS_DIR / f"test_preds_{name}.parquet")
    m, seg = evaluate_val_scores(vp, ctx)
    print(
        f">>> {name} | iter={best_iter} | NDCG@10={m['NDCG@10']:.5f} | "
        f"user_macro={m['user_macro']:.5f} | test_w={m['test_w_NDCG@10']:.5f} | "
        f"comp={m['composite']:.5f} | R@10={m['Recall@10']:.5f} | R@100={m['Recall@100']:.5f} | "
        f"1req={seg[0]:.5f} ({dt:.0f}s)"
    )
    _append_log(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "stage": stage,
            "model": name,
            "n_feats": n_feats,
            "alpha": alpha,
            "best_iter": best_iter,
            **m,
            "elapsed_s": round(dt, 1),
        }
    )


def stage_lgb7d(ctx: EvalContext, alpha: float, val_es_lgb: int, force: bool) -> None:
    assert TRAIN_7D_PATH.exists(), "Run --stage build7d first!"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ENS_DIR.mkdir(parents=True, exist_ok=True)

    train_ureqs = _load_slice_ureqs(CUTOFF_HOURS_7D)
    ds_params = {
        "max_bin": 255,
        "feature_pre_filter": False,
        "force_col_wise": True,
        "data_random_seed": RANDOM_SEED,
        "verbose": -1,
    }
    common = {
        **ds_params,
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "min_child_samples": 450,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 5.0,
        "reg_lambda": 30.0,
        "cat_smooth": 150.0,
        "cat_l2": 30.0,
        "n_jobs": -1,
        "deterministic": True,
        "first_metric_only": True,
        "metric": ["ndcg"],
        "eval_at": [10],
        "label_gain": [0, 1],
    }

    groups = [
        (
            False,
            [
                (
                    "lgb_bin_full",
                    {**common, "objective": "binary", "num_leaves": 111, "colsample_bytree": 0.40, "seed": RANDOM_SEED},
                    True,
                ),
                (
                    "lgb_rank_full",
                    {
                        **common,
                        "objective": "lambdarank",
                        "lambdarank_truncation_level": 10,
                        "num_leaves": 95,
                        "colsample_bytree": 0.40,
                        "seed": RANDOM_SEED + 1,
                    },
                    False,
                ),
            ],
        ),
        (
            True,
            [
                (
                    "lgb_bin_norrf",
                    {**common, "objective": "binary", "num_leaves": 111, "colsample_bytree": 0.45,
                     "seed": RANDOM_SEED + 2},
                    True,
                ),
                (
                    "lgb_xendcg_norrf",
                    {**common, "objective": "rank_xendcg", "num_leaves": 95, "colsample_bytree": 0.45,
                     "seed": RANDOM_SEED + 3},
                    False,
                ),
                (
                    "lgb_rank_norrf",
                    {
                        **common,
                        "objective": "lambdarank",
                        "lambdarank_truncation_level": 10,
                        "num_leaves": 95,
                        "colsample_bytree": 0.45,
                        "seed": RANDOM_SEED + 4,
                    },
                    False,
                ),
            ],
        ),
    ]

    for drop_rrf, specs in groups:
        pending = [
            (_should_run_model(s[0], force)[0], s[1], s[2])
            for s in specs
            if _should_run_model(s[0], force)[1]
        ]
        if not pending:
            print(f"Skipping completed LGB group (drop_rrf={drop_rrf})")
            continue
        fcols = get_v35_feature_cols(TRAIN_7D_PATH, drop_rrf=drop_rrf)
        print(
            f"\n=== STAGE LGB7D (drop_rrf={drop_rrf}, {len(fcols)} feats, alpha={alpha:.2f}, decay={SLICE_DECAY_7D}) ===")
        dtr, g_tr, dva, g_va = _build_lgb_pair(TRAIN_7D_PATH, fcols, ctx, val_es_lgb, ds_params)
        dtr.set_weight(_compute_query_weights(g_tr, train_ureqs, "group_id", alpha=alpha, slice_decay=SLICE_DECAY_7D))
        dva.set_weight(_compute_query_weights(g_va, ctx.val_ureqs, "req_idx", alpha=alpha, slice_decay=1.0))

        for name, params, to_logit in pending:
            t0 = time.time()
            print(f"\nTraining {name} ...")
            model = lgb.train(
                params,
                dtr,
                num_boost_round=3500,
                valid_sets=[dva],
                valid_names=["val_es"],
                callbacks=[lgb.early_stopping(120, verbose=True), lgb.log_evaluation(100)],
            )
            model.save_model(str(MODELS_DIR / f"{name}.txt"))
            vp = _predict_lgb(model, VAL_FEATS_PATH, fcols, to_logit=to_logit)
            tp = _predict_lgb(model, TEST_FEATS_PATH, fcols, to_logit=to_logit)
            _save_and_report("lgb7d", name, vp, tp, ctx, len(fcols), alpha, int(model.best_iteration), time.time() - t0)
            del model, vp, tp
            gc.collect()

        del dtr, dva, g_tr, g_va
        gc.collect()


def stage_cat7d(ctx: EvalContext, alpha: float, val_es_cb: int, force: bool) -> None:
    from catboost import CatBoostClassifier, CatBoostRanker

    assert TRAIN_7D_PATH.exists(), "Run --stage build7d first!"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ENS_DIR.mkdir(parents=True, exist_ok=True)
    train_ureqs = _load_slice_ureqs(CUTOFF_HOURS_7D)

    specs = [
        ("cat_logloss_d6", False, "Logloss", False, 6, 0.055, 18.0, 2400, RANDOM_SEED + 10),
        ("cat_qsoftmax_d6", False, "QuerySoftMax", True, 6, 0.055, 18.0, 2400, RANDOM_SEED + 11),
        ("cat_logloss_d7_norrf", True, "Logloss", False, 7, 0.045, 28.0, 2200, RANDOM_SEED + 12),
    ]

    for raw_name, drop_rrf, loss_fn, use_gw, depth, lr, l2, iters, seed in specs:
        name, run_it = _should_run_model(raw_name, force)
        if not run_it:
            print(f"Skipping {name}")
            continue
        t0 = time.time()
        fcols = get_v35_feature_cols(TRAIN_7D_PATH, drop_rrf=drop_rrf)
        print(f"\n=== STAGE CAT7D: {name} (loss={loss_fn}, depth={depth}, feats={len(fcols)}, alpha={alpha:.2f}) ===")
        p_tr, p_va = _make_quantized_cb_pair(
            TRAIN_7D_PATH,
            fcols,
            train_ureqs,
            ctx,
            alpha=alpha,
            slice_decay=SLICE_DECAY_7D,
            val_es_queries=val_es_cb,
            use_group_weight=use_gw,
            border_count=64,
        )
        cb_kwargs = dict(
            loss_function=loss_fn,
            eval_metric="NDCG:top=10",
            iterations=iters,
            learning_rate=lr,
            depth=depth,
            l2_leaf_reg=l2,
            random_strength=1.5,
            rsm=0.45,
            border_count=64,
            one_hot_max_size=32,
            metric_period=20,
            max_ctr_complexity=1,
            random_seed=seed,
            thread_count=-1,
            allow_writing_files=False,
            verbose=100,
        )
        model = CatBoostRanker(**cb_kwargs) if use_gw else CatBoostClassifier(**cb_kwargs)
        model.fit(p_tr, eval_set=p_va, early_stopping_rounds=120, use_best_model=True)
        model.save_model(str(MODELS_DIR / f"{name}.cbm"))
        best_it = int(model.get_best_iteration())
        del p_tr, p_va
        gc.collect()

        vp = _predict_catboost(model, VAL_FEATS_PATH, fcols)
        tp = _predict_catboost(model, TEST_FEATS_PATH, fcols)
        _save_and_report("cat7d", name, vp, tp, ctx, len(fcols), alpha, best_it, time.time() - t0)
        del model, vp, tp
        gc.collect()


def stage_xgb7d(ctx: EvalContext, alpha: float, val_es_xgb: int, force: bool) -> None:
    try:
        import xgboost as xgb
    except ImportError:
        print("xgboost not installed, skipping xgb7d.")
        return

    assert TRAIN_7D_PATH.exists(), "Run --stage build7d first!"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ENS_DIR.mkdir(parents=True, exist_ok=True)
    train_ureqs = _load_slice_ureqs(CUTOFF_HOURS_7D)

    specs = [
        ("xgb_bin_full", False, "binary:logistic", False, 7, 0.035, 40.0, 0.40, RANDOM_SEED + 20),
        ("xgb_rank_norrf", True, "rank:ndcg", True, 6, 0.035, 80.0, 0.45, RANDOM_SEED + 21),
    ]

    for raw_name, drop_rrf, obj, use_gw, depth, lr, mcw, col_sub, seed in specs:
        name, run_it = _should_run_model(raw_name, force)
        if not run_it:
            print(f"Skipping {name}")
            continue
        t0 = time.time()
        fcols = get_v35_feature_cols(TRAIN_7D_PATH, drop_rrf=drop_rrf)
        ftypes = ["c" if c == "microcat_idx" else "q" for c in fcols]
        print(f"\n=== STAGE XGB7D: {name} (obj={obj}, depth={depth}, feats={len(fcols)}, alpha={alpha:.2f}) ===")

        x_tr, _, y_tr, g_tr = _read_matrix(TRAIN_7D_PATH, fcols, "group_id")
        w_tr = _compute_query_weights(g_tr, train_ureqs, "group_id", alpha=alpha, slice_decay=SLICE_DECAY_7D)
        _, tr_first = np.unique(g_tr, return_index=True)
        dtr = xgb.QuantileDMatrix(
            x_tr,
            label=y_tr,
            qid=g_tr if use_gw else None,
            weight=w_tr[tr_first] if use_gw else w_tr,
            feature_types=ftypes,
            enable_categorical=True,
            max_bin=255,
        )
        del x_tr, y_tr, g_tr, w_tr, tr_first
        gc.collect()

        es_ids = _select_es_req_ids(ctx, val_es_xgb)["req_idx"].to_numpy()
        x_va, _, y_va, g_va = _read_matrix(VAL_FEATS_PATH, fcols, "req_idx", keep_ids=es_ids, val_tgt_u=ctx.val_tgt_u)
        w_va = _compute_query_weights(g_va.astype(np.uint32), ctx.val_ureqs, "req_idx", alpha=alpha, slice_decay=1.0)
        _, va_first = np.unique(g_va, return_index=True)
        dva = xgb.QuantileDMatrix(
            x_va,
            label=y_va,
            qid=g_va,
            weight=w_va[va_first],
            ref=dtr,
            feature_types=ftypes,
            enable_categorical=True,
            max_bin=255,
        )
        del x_va, y_va, g_va, w_va, va_first
        gc.collect()

        params = {
            "objective": obj,
            "eval_metric": "ndcg@10",
            "tree_method": "hist",
            "max_bin": 255,
            "learning_rate": lr,
            "max_depth": depth,
            "min_child_weight": mcw,
            "subsample": 0.8,
            "colsample_bytree": col_sub,
            "reg_alpha": 5.0,
            "reg_lambda": 30.0,
            "max_cat_to_onehot": 32,
            "nthread": -1,
            "seed": seed,
            "verbosity": 0,
        }
        model = xgb.train(
            params,
            dtr,
            num_boost_round=3000,
            evals=[(dva, "val_es")],
            early_stopping_rounds=120,
            verbose_eval=100,
        )
        model.save_model(str(MODELS_DIR / f"{name}.json"))
        best_it = int(model.best_iteration) + 1
        del dtr, dva
        gc.collect()

        vp = _predict_xgb(model, VAL_FEATS_PATH, fcols)
        tp = _predict_xgb(model, TEST_FEATS_PATH, fcols)
        _save_and_report("xgb7d", name, vp, tp, ctx, len(fcols), alpha, best_it, time.time() - t0)
        del model, vp, tp
        gc.collect()


def _normalize_scores(df: pl.DataFrame, mode: str) -> pl.DataFrame:
    s = pl.col("score").cast(pl.Float64)
    if mode == "zscore":
        expr = (s - s.mean().over("req_idx")) / (s.std().over("req_idx").fill_null(0.0) + 1e-6)
    elif mode == "rank_rrf":
        expr = 1.0 / (12.0 + s.rank(method="average", descending=True).over("req_idx"))
    elif mode == "minmax":
        mn = s.min().over("req_idx")
        mx = s.max().over("req_idx")
        expr = (s - mn) / (mx - mn + 1e-6)
    else:
        raise ValueError(f"Unknown norm mode: {mode}")
    return df.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        expr.cast(pl.Float32).alias("score"),
    )


def _ndcg10_matrix(scores_2d: np.ndarray, rel_mat: np.ndarray, idcg_arr: np.ndarray) -> np.ndarray:
    n_cols = scores_2d.shape[1]
    k = min(10, n_cols)
    if n_cols > k:
        top_idx = np.argpartition(-scores_2d, kth=k - 1, axis=1)[:, :k]
    else:
        top_idx = np.broadcast_to(np.arange(n_cols), scores_2d.shape)
    top_scores = np.take_along_axis(scores_2d, top_idx, axis=1)
    order = np.argsort(-top_scores, axis=1)
    sorted_idx = np.take_along_axis(top_idx, order, axis=1)
    top_rel = np.take_along_axis(rel_mat, sorted_idx, axis=1)
    return (top_rel @ DISCOUNTS_10[:k]) / idcg_arr


def _oof_caruana_blend(
        cube: np.ndarray,
        rel_mat: np.ndarray,
        ctx: EvalContext,
        n_steps: int = 25,
) -> tuple[np.ndarray, dict[str, float]]:
    n_models, n_q, n_cols = cube.shape
    fold_weights = np.zeros((5, n_models), dtype=np.float64)
    oof_ndcg = np.zeros(n_q, dtype=np.float64)

    for f in range(5):
        tr = ctx.pos_user_fold != f
        va = ~tr
        rel_tr = rel_mat[tr]
        idcg_tr = ctx.idcg10[tr]
        w_tr = ctx.w_obj[tr]

        running = np.zeros((int(np.sum(tr)), n_cols), dtype=np.float32)
        counts = np.zeros(n_models, dtype=np.float64)
        for _ in range(n_steps):
            best_m = 0
            best_s = -1.0
            for m in range(n_models):
                nd = _ndcg10_matrix(running + cube[m, tr], rel_tr, idcg_tr)
                sc = float(np.dot(w_tr, nd))
                if sc > best_s:
                    best_s = sc
                    best_m = m
            running += cube[best_m, tr]
            counts[best_m] += 1.0
        w_f = counts / counts.sum()
        fold_weights[f] = w_f

        va_score = np.tensordot(w_f.astype(np.float32), cube[:, va], axes=(0, 0))
        oof_ndcg[va] = _ndcg10_matrix(va_score, rel_mat[va], ctx.idcg10[va])

    avg_w = fold_weights.mean(axis=0)
    avg_w /= avg_w.sum()
    oof_metrics = {
        "NDCG@10": float(np.dot(ctx.w_micro, oof_ndcg)),
        "user_macro": float(np.dot(ctx.w_macro, oof_ndcg)),
        "test_w_NDCG@10": float(np.dot(ctx.w_test, oof_ndcg)),
        "composite": float(np.dot(ctx.w_obj, oof_ndcg)),
    }
    return avg_w, oof_metrics


def _combine_files(paths_map: dict[str, Path], names: list[str], weights: np.ndarray, mode: str) -> pl.DataFrame:
    active = [(n, float(w)) for n, w in zip(names, weights) if w > 1e-6]
    acc = _normalize_scores(pl.read_parquet(paths_map[active[0][0]]), mode).select(
        "req_idx",
        "item_id",
        (pl.col("score").cast(pl.Float64) * pl.lit(active[0][1], dtype=pl.Float64)).alias("score"),
    )
    for n, w in active[1:]:
        nxt = _normalize_scores(pl.read_parquet(paths_map[n]), mode).rename({"score": "s_add"})
        acc = acc.join(nxt, on=["req_idx", "item_id"], how="inner").select(
            "req_idx",
            "item_id",
            (pl.col("score") + pl.col("s_add").cast(pl.Float64) * pl.lit(w, dtype=pl.Float64)).alias("score"),
        )
    return acc.with_columns(pl.col("score").cast(pl.Float32))


def stage_blend(ctx: EvalContext, include_v13: bool) -> None:
    ctx.warm_items = (
        pl.scan_parquet(HISTORY_PATH)
        .filter(pl.col("event_time_offset_us") <= VAL_CUTOFF_US)
        .select("item_id")
        .unique()
        .collect()
    )

    val_files: dict[str, Path] = {}
    test_files: dict[str, Path] = {}
    if ENS_DIR.exists():
        for vp in sorted(ENS_DIR.glob("val_preds_*.parquet")):
            name = vp.stem.replace("val_preds_", "", 1)
            tp = ENS_DIR / f"test_preds_{name}.parquet"
            if tp.exists():
                val_files[name] = vp
                test_files[name] = tp

    if include_v13:
        for base_n in ("lgb_bin_a05_v3_4d_unif25", "lgb_rank_a05_v3_4d_unif25"):
            vp = ARTIFACTS_DIR / f"val_preds_{base_n}.parquet"
            tp = ARTIFACTS_DIR / f"test_preds_{base_n}.parquet"
            if vp.exists() and tp.exists():
                short_n = f"v13_{base_n.split('_v3_')[0]}"
                val_files[short_n] = vp
                test_files[short_n] = tp

    names = sorted(val_files.keys())
    assert names, f"No paired val/test prediction files found in {ENS_DIR}"

    print(f"\n=== INDIVIDUAL MODELS LEADERBOARD ({len(names)} models) ===")
    print("  ref v1.3 LB=0.17996    | NDCG@10=0.18260 | user_macro=0.21983 | Recall@10=0.24601 | Recall@100=0.43469")
    for n in names:
        m, seg = evaluate_val_scores(pl.read_parquet(val_files[n]), ctx)
        print(
            f"  {n:<22} | NDCG@10={m['NDCG@10']:.5f} | user_macro={m['user_macro']:.5f} | "
            f"test_w={m['test_w_NDCG@10']:.5f} | comp={m['composite']:.5f} | "
            f"R@10={m['Recall@10']:.5f} | R@100={m['Recall@100']:.5f} | 1req={seg[0]:.5f}"
        )

    if len(names) == 1:
        only = names[0]
        test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
        save_submission(_rank_top_k(pl.read_parquet(test_files[only]), 10), test_req, OUTPUTS_DIR / "answer.csv")
        return

    # Объединение top-45 кандидатов каждой модели для быстрого 5-fold OOF поиска весов
    top_sets: list[pl.DataFrame] = []
    for n in names:
        df_pos = (
            pl.read_parquet(val_files[n])
            .with_columns(pl.col("req_idx").cast(pl.UInt32))
            .join(ctx.pos_req_ids, on="req_idx", how="semi")
        )
        top_sets.append(_rank_top_k(df_pos, top_k=45).select("req_idx", "item_id"))
    union_pairs = (
        pl.concat(top_sets)
        .unique()
        .sort(["req_idx", "item_id"])
        .with_columns(pl.int_range(pl.len()).over("req_idx").cast(pl.Int32).alias("slot"))
    )
    q_pos = np.searchsorted(ctx.pos_req_arr, union_pairs["req_idx"].to_numpy())
    slots = union_pairs["slot"].to_numpy()
    max_len = int(slots.max()) + 1
    n_q = len(ctx.pos_req_arr)
    print(f"\nOOF union matrix: {n_q:,} queries x {max_len} slots ({len(union_pairs):,} pairs)")

    rel_vec = (
        union_pairs.select("req_idx", "item_id")
        .join(ctx.val_tgt_u, on=["req_idx", "item_id"], how="left", maintain_order="left")["label"]
        .fill_null(0)
        .to_numpy()
        .astype(np.float32)
    )
    rel_mat = np.zeros((n_q, max_len), dtype=np.float32)
    rel_mat[q_pos, slots] = rel_vec

    neg_inf_f32 = pl.lit(-1e6, dtype=pl.Float32)
    mode_results: dict[str, tuple[np.ndarray, dict[str, float]]] = {}
    for mode in ("zscore", "rank_rrf", "minmax"):
        cube = np.full((len(names), n_q, max_len), -1e6, dtype=np.float32)
        for m_i, n in enumerate(names):
            raw_pos = (
                pl.read_parquet(val_files[n])
                .with_columns(pl.col("req_idx").cast(pl.UInt32))
                .join(ctx.pos_req_ids, on="req_idx", how="semi")
            )
            norm_pos = _normalize_scores(raw_pos, mode)
            vals = (
                union_pairs.select("req_idx", "item_id")
                .join(norm_pos, on=["req_idx", "item_id"], how="left", maintain_order="left")["score"]
                .fill_null(neg_inf_f32)
                .to_numpy()
            )
            cube[m_i, q_pos, slots] = vals
        avg_w, oof_m = _oof_caruana_blend(cube, rel_mat, ctx, n_steps=25)
        mode_results[mode] = (avg_w, oof_m)
        w_str = ", ".join(f"{n}:{w:.2f}" for n, w in zip(names, avg_w) if w >= 0.01)
        print(
            f"\n[OOF {mode:<8}] NDCG@10={oof_m['NDCG@10']:.5f} | user_macro={oof_m['user_macro']:.5f} | "
            f"test_w={oof_m['test_w_NDCG@10']:.5f} | comp={oof_m['composite']:.5f}\n  weights: {w_str}"
        )

    best_mode = max(mode_results.keys(), key=lambda md: mode_results[md][1]["composite"])
    best_w = mode_results[best_mode][0]

    # Проверка 1-параметрического гибрида zscore + rank_rrf на полном пуле
    val_z = _normalize_scores(_combine_files(val_files, names, mode_results["zscore"][0], "zscore"), "zscore")
    val_r = _normalize_scores(_combine_files(val_files, names, mode_results["rank_rrf"][0], "rank_rrf"), "zscore")
    best_val_df = _combine_files(val_files, names, best_w, best_mode)
    best_m, best_seg = evaluate_val_scores(best_val_df, ctx, compute_warm=True)
    chosen_desc = f"{best_mode} ({ {n: round(float(w), 3) for n, w in zip(names, best_w) if w >= 0.01} })"
    use_hybrid_lam: float | None = None

    print("\n=== HYBRID CHECK: lam * zscore_blend + (1 - lam) * rank_rrf_blend ===")
    for lam in (1.0, 0.8, 0.65, 0.5, 0.35, 0.0):
        hyb = (
            val_z.rename({"score": "sz"})
            .join(val_r.rename({"score": "sr"}), on=["req_idx", "item_id"], how="inner")
            .select(
                "req_idx",
                "item_id",
                (
                        pl.lit(lam, dtype=pl.Float64) * pl.col("sz").cast(pl.Float64)
                        + pl.lit(1.0 - lam, dtype=pl.Float64) * pl.col("sr").cast(pl.Float64)
                )
                .cast(pl.Float32)
                .alias("score"),
            )
        )
        mh, _ = evaluate_val_scores(hyb, ctx)
        print(
            f"  lam={lam:.2f} | NDCG@10={mh['NDCG@10']:.5f} | user_macro={mh['user_macro']:.5f} | "
            f"test_w={mh['test_w_NDCG@10']:.5f} | comp={mh['composite']:.5f} | R@10={mh['Recall@10']:.5f}"
        )
        if mh["composite"] > best_m["composite"] + 1e-5:
            best_m, best_seg = evaluate_val_scores(hyb, ctx, compute_warm=True)
            use_hybrid_lam = lam
            chosen_desc = f"hybrid(lam_z={lam:.2f})"

    print(f"\n=== FINAL SELECTED ENSEMBLE: {chosen_desc} ===")
    for k, v in best_m.items():
        print(f"  {k}: {v:.5f}")
    _print_seg_table(best_seg, "Final Ensemble")

    cfg_out = {
        "chosen": chosen_desc,
        "best_mode": best_mode,
        "hybrid_lam_z": use_hybrid_lam,
        "weights_by_mode": {
            md: {n: round(float(w), 4) for n, w in zip(names, mode_results[md][0]) if w > 0}
            for md in mode_results
        },
        "metrics": best_m,
    }
    (ENS_DIR / "blend_config.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
    if use_hybrid_lam is not None:
        tz = _normalize_scores(_combine_files(test_files, names, mode_results["zscore"][0], "zscore"), "zscore")
        tr = _normalize_scores(_combine_files(test_files, names, mode_results["rank_rrf"][0], "rank_rrf"), "zscore")
        test_blend = (
            tz.rename({"score": "sz"})
            .join(tr.rename({"score": "sr"}), on=["req_idx", "item_id"], how="inner")
            .select(
                "req_idx",
                "item_id",
                (
                        pl.lit(use_hybrid_lam, dtype=pl.Float64) * pl.col("sz").cast(pl.Float64)
                        + pl.lit(1.0 - use_hybrid_lam, dtype=pl.Float64) * pl.col("sr").cast(pl.Float64)
                )
                .cast(pl.Float32)
                .alias("score"),
            )
        )
    else:
        test_blend = _combine_files(test_files, names, best_w, best_mode)

    save_submission(_rank_top_k(test_blend, top_k=10), test_req, OUTPUTS_DIR / "answer.csv")
    print("Run `python -m src.submit_check` before uploading outputs/answer.csv!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Modular offline ensemble training pipeline")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["smoke", "alpha", "build7d", "lgb7d", "cat7d", "xgb7d", "blend", "all"],
    )
    parser.add_argument("--alpha", type=float, default=None, help="Override user-balancing exponent u_reqs^-alpha")
    parser.add_argument("--val-es-lgb", type=int, default=20_000, help="Val query count for LightGBM early stopping")
    parser.add_argument("--val-es-cb", type=int, default=10_000,
                        help="Val query count for CatBoost/XGBoost early stopping")
    parser.add_argument("--include-v13", action="store_true", help="Include saved v1.3 4d LightGBM preds in blend")
    parser.add_argument("--force", action="store_true", help="Recompute already cached artifacts/models")
    parser.add_argument("--feat-set", choices=["v35", "v4"], default="v35", help="Feature set version")
    parser.add_argument("--models", default=None, help="Comma-separated subset of model names to train")
    args = parser.parse_args()
    global TRAIN_7D_PATH, VAL_FEATS_PATH, TEST_FEATS_PATH, MODEL_PREFIX, MODEL_FILTER
    if args.feat_set == "v4":
        TRAIN_7D_PATH = TRAIN_7D_V4_PATH
        VAL_FEATS_PATH = VAL_FEATS_V4_PATH
        TEST_FEATS_PATH = TEST_FEATS_V4_PATH
        MODEL_PREFIX = "v4_"
    if args.models:
        MODEL_FILTER = {m.strip() for m in args.models.split(",") if m.strip()}

    if args.stage == "build7d":
        stage_build7d(force=args.force)
        return

    ctx = build_eval_context(print_bins=(args.stage in ("smoke", "alpha", "all")))
    if args.stage == "smoke":
        stage_smoke(ctx)
    elif args.stage == "alpha":
        stage_alpha(ctx, val_es_lgb=args.val_es_lgb, force=args.force)
    elif args.stage == "lgb7d":
        stage_lgb7d(ctx, alpha=_load_best_alpha(args.alpha), val_es_lgb=args.val_es_lgb, force=args.force)
    elif args.stage == "cat7d":
        stage_cat7d(ctx, alpha=_load_best_alpha(args.alpha), val_es_cb=args.val_es_cb, force=args.force)
    elif args.stage == "xgb7d":
        stage_xgb7d(ctx, alpha=_load_best_alpha(args.alpha), val_es_xgb=args.val_es_cb, force=args.force)
    elif args.stage == "blend":
        stage_blend(ctx, include_v13=args.include_v13)
    elif args.stage == "all":
        stage_alpha(ctx, val_es_lgb=args.val_es_lgb, force=args.force)
        a = _load_best_alpha(args.alpha)
        stage_build7d(force=args.force)
        stage_lgb7d(ctx, alpha=a, val_es_lgb=args.val_es_lgb, force=args.force)
        stage_cat7d(ctx, alpha=a, val_es_cb=args.val_es_cb, force=args.force)
        stage_xgb7d(ctx, alpha=a, val_es_xgb=args.val_es_cb, force=args.force)
        stage_blend(ctx, include_v13=args.include_v13)


if __name__ == "__main__":
    main()
