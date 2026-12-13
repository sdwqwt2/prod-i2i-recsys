from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb
from catboost import CatBoost, FeaturesData, Pool

from src.als_s1 import CUTOFF_HOURS_11D
from src.config import HISTORY_BY_MC_DIR, US_IN_HOUR, VAL_CUTOFF_US
from src.baseline import save_submission
from src.config import (
    ACTIVE_CATALOG_PATH,
    ARTIFACTS_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
    REQUESTS_PATH,
)
from src.features import add_extra_features
from src.validation import load_or_create_val_split

ENS_DIR = ARTIFACTS_DIR / "ens_preds"
MODEL_DIR = ARTIFACTS_DIR / "v5_models"
LOG_PATH = ENS_DIR / "v5_experiments.jsonl"

TRAIN_V5_11D = ARTIFACTS_DIR / "train_feats_v5_11d_unif09.parquet"
VAL_SAMP_V5 = ARTIFACTS_DIR / "val_sampled_v5_unif09.parquet"
VAL_V5_PATH = ARTIFACTS_DIR / "val_feats_v5.parquet"
TEST_V5_PATH = ARTIFACTS_DIR / "test_feats_v5.parquet"

NON_FEAT_COLS = {
    "req_idx",
    "item_id",
    "group_id",
    "label",
    "user_id",
    "anchor_item_id",
    "microcat_id",
    "region_id",
    "ui_viewed_after_anchor",
}
SUB4_WEIGHTS = {
    "v4_xgb_rank_norrf": 0.27,
    "v4_xgb_bin_full": 0.18,
    "v4_lgb_bin_norrf": 0.10,
    "v4_lgb_rank_norrf": 0.09,
    "v4_lgb_bin_full": 0.06,
    "v4_lgb_rank_full": 0.05,
    "v4_cat_qsoftmax_d6": 0.16,
    "v4_cat_logloss_d7_norrf": 0.05,
    "v4_cat_logloss_d6": 0.04,
}


@dataclass
class EvalCtx:
    dedup_req: pl.DataFrame
    dedup_pos_ids: pl.DataFrame
    val_tgt_u: pl.DataFrame
    n_dedup: int
    n_full: int
    u_inv: np.ndarray
    n_users: int
    u_cnt: np.ndarray
    full_idcg: pl.DataFrame
    ref_sub4_nd: np.ndarray | None
    ref_sub4_mean: float


def _f64(val: float) -> pl.Expr:
    return pl.lit(val, dtype=pl.Float64)


def get_feat_cols(path: Path, drop_rrf: bool) -> list[str]:
    sample = add_extra_features(pl.scan_parquet(path).head(1).collect())
    cols = [c for c in sample.columns if c not in NON_FEAT_COLS]
    if drop_rrf:
        cols = [c for c in cols if not c.startswith("rrf_") and "_rrf" not in c]
    return cols


def _idcg10_expr(n_rel_col: str) -> pl.Expr:
    expr = _f64(0.0)
    for k in range(1, 11):
        disc = 1.0 / float(np.log2(k + 1))
        expr = expr + pl.when(pl.col(n_rel_col) >= k).then(_f64(disc)).otherwise(_f64(0.0))
    return expr


def _score_dedup_vec(preds: pl.DataFrame, ctx: EvalCtx) -> tuple[np.ndarray, float, float, float]:
    d_ids = ctx.dedup_req.select("req_idx")
    top100 = (
        preds.with_columns(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
        .join(d_ids, on="req_idx", how="semi")
        .sort(["req_idx", "score", "item_id"], descending=[False, True, False])
        .group_by("req_idx", maintain_order=True)
        .head(100)
        .with_columns((pl.int_range(pl.len()).over("req_idx") + 1).alias("rank"))
    )
    hits = top100.join(ctx.val_tgt_u.select("req_idx", "item_id"), on=["req_idx", "item_id"], how="inner")
    agg = hits.group_by("req_idx").agg(
        pl.when(pl.col("rank") <= 10)
        .then(_f64(1.0) / (pl.col("rank").cast(pl.Float64) + _f64(1.0)).log(base=2))
        .otherwise(_f64(0.0))
        .sum()
        .alias("dcg10"),
        (pl.col("rank") <= 10).sum().cast(pl.Float64).alias("h10"),
        pl.len().cast(pl.Float64).alias("h100"),
    )
    j = ctx.dedup_req.join(agg, on="req_idx", how="left", maintain_order="left")
    nd = (j["dcg10"].fill_null(0.0) / j["idcg10"]).to_numpy()
    r10 = float((j["h10"].fill_null(0.0) / j["n_rel"]).mean())
    r100 = float((j["h100"].fill_null(0.0) / j["n_rel"]).mean())
    umac = float(np.mean(np.bincount(ctx.u_inv, weights=nd, minlength=ctx.n_users) / ctx.u_cnt))
    return nd, umac, r10, r100


def _score_full_summary(preds: pl.DataFrame, ctx: EvalCtx) -> tuple[float, float]:
    top100 = (
        preds.with_columns(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
        .join(ctx.full_idcg.select("req_idx"), on="req_idx", how="semi")
        .sort(["req_idx", "score", "item_id"], descending=[False, True, False])
        .group_by("req_idx", maintain_order=True)
        .head(100)
        .with_columns((pl.int_range(pl.len()).over("req_idx") + 1).alias("rank"))
    )
    hits = top100.join(ctx.val_tgt_u.select("req_idx", "item_id"), on=["req_idx", "item_id"], how="inner")
    agg = hits.group_by("req_idx").agg(
        pl.when(pl.col("rank") <= 10)
        .then(_f64(1.0) / (pl.col("rank").cast(pl.Float64) + _f64(1.0)).log(base=2))
        .otherwise(_f64(0.0))
        .sum()
        .alias("dcg10"),
        pl.len().cast(pl.Float64).alias("h100"),
    )
    j = ctx.full_idcg.join(agg, on="req_idx", how="left", maintain_order="left")
    nd = float((j["dcg10"].fill_null(0.0) / j["idcg10"]).sum()) / ctx.n_full
    r100 = float((j["h100"].fill_null(0.0) / j["n_rel"]).sum()) / ctx.n_full
    return nd, r100


def load_or_create_true_dedup_val_reqs(force: bool = False) -> pl.DataFrame:
    """Return val req_idx for each bucket's genuine last raw view in [-6h, cutoff].

    Deduplicating after filtering requests with |R_q| >= 1 creates "ghost anchors"
    whose true last view disappeared because it became the sole message target.
    Matching against raw history timestamps removes that validation leakage.
    """
    cache_path = ARTIFACTS_DIR / "true_dedup_val_reqs.parquet"
    if cache_path.exists() and not force:
        return pl.read_parquet(cache_path).select(pl.col("req_idx").cast(pl.UInt32))

    val_req, val_tgt = load_or_create_val_split()
    cat = pl.read_parquet(
        ACTIVE_CATALOG_PATH, columns=["item_id", "microcat_id", "region_id"]
    ).with_columns(pl.col("item_id").cast(pl.Int32))
    vd = (
        val_req.select(
            pl.col("req_idx").cast(pl.UInt32),
            "user_id",
            pl.col("anchor_item_id").cast(pl.Int32),
            "anchor_view_offset_us",
        )
        .join(cat, left_on="anchor_item_id", right_on="item_id", how="left")
        .sort(["user_id", "microcat_id", "region_id", "anchor_view_offset_us", "req_idx"])
        .group_by(["user_id", "microcat_id", "region_id"], maintain_order=True)
        .tail(1)
        .join(val_tgt.select(pl.col("req_idx").cast(pl.UInt32)).unique(), on="req_idx", how="semi")
    )
    mc_dt = vd.schema["microcat_id"]
    t_lo = VAL_CUTOFF_US - 6 * US_IN_HOUR
    max_parts: list[pl.DataFrame] = []
    for (mc_id,), grp in vd.partition_by(["microcat_id"], as_dict=True).items():
        shard_path = HISTORY_BY_MC_DIR / f"mc_{mc_id}.parquet"
        if not shard_path.exists():
            continue
        h = (
            pl.scan_parquet(shard_path)
            .filter(
                (pl.col("event_code") == 0)
                & (pl.col("event_time_offset_us") >= t_lo)
                & (pl.col("event_time_offset_us") <= VAL_CUTOFF_US)
            )
            .join(grp.select("user_id", "region_id").unique().lazy(), on=["user_id", "region_id"], how="semi")
            .group_by(["user_id", "region_id"])
            .agg(pl.col("event_time_offset_us").max().alias("raw_max_ts"))
            .collect()
            .with_columns(pl.lit(mc_id).cast(mc_dt).alias("microcat_id"))
        )
        max_parts.append(h)

    true_ids = (
        vd.join(pl.concat(max_parts), on=["user_id", "microcat_id", "region_id"], how="left")
        .filter(pl.col("anchor_view_offset_us") == pl.col("raw_max_ts"))
        .select(pl.col("req_idx").cast(pl.UInt32))
        .sort("req_idx")
    )
    assert len(true_ids) > 0, "Empty TRUE_DEDUP_VAL request set"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    true_ids.write_parquet(cache_path)
    return true_ids


def build_eval_ctx(val_path: Path = VAL_V5_PATH) -> EvalCtx:
    val_req, val_tgt = load_or_create_val_split()
    cat = pl.read_parquet(ACTIVE_CATALOG_PATH, columns=["item_id", "microcat_id", "region_id"]).with_columns(
        pl.col("item_id").cast(pl.Int32)
    )
    val_tgt_u = (
        val_tgt.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
        .unique()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("label"))
    )
    nrel = val_tgt_u.group_by("req_idx").agg(pl.len().cast(pl.Float64).alias("n_rel")).with_columns(
        _idcg10_expr("n_rel").alias("idcg10")
    )
    dedup_req = (
        val_req.select(
            pl.col("req_idx").cast(pl.UInt32),
            "user_id",
            pl.col("anchor_item_id").cast(pl.Int32),
            "anchor_view_offset_us",
        )
        .join(cat, left_on="anchor_item_id", right_on="item_id", how="left")
        .sort(["user_id", "microcat_id", "region_id", "anchor_view_offset_us", "req_idx"])
        .group_by(["user_id", "microcat_id", "region_id"], maintain_order=True)
        .tail(1)
        .select("req_idx", "user_id")
        .join(nrel, on="req_idx", how="inner")
        .sort("req_idx")
    )
    dedup_req = dedup_req.join(load_or_create_true_dedup_val_reqs(), on="req_idx", how="semi").sort("req_idx")
    dedup_pos_ids = (
        pl.scan_parquet(val_path)
        .select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
        .join(dedup_req.select("req_idx").lazy(), on="req_idx", how="semi")
        .join(val_tgt_u.select("req_idx", "item_id").lazy(), on=["req_idx", "item_id"], how="semi")
        .select("req_idx")
        .unique()
        .sort("req_idx")
        .collect()
    )
    _, u_inv = np.unique(dedup_req["user_id"].to_numpy(), return_inverse=True)
    n_users = int(u_inv.max()) + 1
    u_cnt = np.bincount(u_inv, minlength=n_users).astype(np.float64)

    ctx = EvalCtx(
        dedup_req=dedup_req,
        dedup_pos_ids=dedup_pos_ids,
        val_tgt_u=val_tgt_u,
        n_dedup=len(dedup_req),
        n_full=len(val_req),
        u_inv=u_inv,
        n_users=n_users,
        u_cnt=u_cnt,
        full_idcg=nrel,
        ref_sub4_nd=None,
        ref_sub4_mean=0.0,
    )

    if all((ENS_DIR / f"val_preds_{m}.parquet").exists() for m in SUB4_WEIGHTS):
        d_ids = dedup_req.select("req_idx").lazy()
        bl = None
        for m, w in SUB4_WEIGHTS.items():
            df = (
                pl.scan_parquet(ENS_DIR / f"val_preds_{m}.parquet")
                .select(
                    pl.col("req_idx").cast(pl.UInt32),
                    pl.col("item_id").cast(pl.Int32),
                    pl.col("score").cast(pl.Float64),
                )
                .join(d_ids, on="req_idx", how="semi")
                .collect()
            )
            sd = pl.col("score").std().over("req_idx").fill_null(0.0).fill_nan(0.0)
            z = (pl.col("score") - pl.col("score").mean().over("req_idx")) / (sd + _f64(1e-6))
            part = df.select("req_idx", "item_id", (z * _f64(w)).alias("ws"))
            bl = (
                part.rename({"ws": "score"})
                if bl is None
                else bl.join(part, on=["req_idx", "item_id"], how="inner").select(
                    "req_idx", "item_id", (pl.col("score") + pl.col("ws")).alias("score")
                )
            )
        ref_nd, _, _, _ = _score_dedup_vec(bl, ctx)
        ctx.ref_sub4_nd = ref_nd
        ctx.ref_sub4_mean = float(ref_nd.mean())
    return ctx


def _paired_vs_sub4(nd: np.ndarray, ctx: EvalCtx) -> tuple[float, float, float]:
    if ctx.ref_sub4_nd is None:
        return 0.0, 0.0, 0.0
    d = nd - ctx.ref_sub4_nd
    mu = float(d.mean())
    if abs(mu) < 1e-12:
        return 0.0, 0.0, 0.0
    g_sum = np.bincount(ctx.u_inv, weights=d, minlength=ctx.n_users)
    se_u = float(np.sqrt(np.sum((g_sum - mu * ctx.u_cnt) ** 2))) / ctx.n_dedup
    return mu, se_u, (mu / se_u if se_u > 0 else 0.0)


def _load_slice_meta(refit_12d: bool) -> pl.DataFrame:
    cat = pl.read_parquet(ACTIVE_CATALOG_PATH, columns=["item_id", "microcat_id", "region_id"]).with_columns(
        pl.col("item_id").cast(pl.Int32)
    )
    slices: list[tuple[int, pl.DataFrame]] = []
    if refit_12d:
        val_req, _ = load_or_create_val_split()
        slices.append((0, val_req))
    for s_idx, h in enumerate(CUTOFF_HOURS_11D, start=1):
        slices.append((s_idx, pl.read_parquet(ARTIFACTS_DIR / f"train_m{abs(h)}_requests.parquet")))

    parts: list[pl.DataFrame] = []
    for s_idx, req_df in slices:
        d = (
            req_df.select(
                pl.col("req_idx").cast(pl.UInt32),
                "user_id",
                pl.col("anchor_item_id").cast(pl.Int32),
                "anchor_view_offset_us",
            )
            .join(cat, left_on="anchor_item_id", right_on="item_id", how="left")
            .sort(["user_id", "microcat_id", "region_id", "anchor_view_offset_us", "req_idx"])
            .with_columns(
                (pl.col("req_idx").cast(pl.Int64) + s_idx * 10_000_000).alias("group_id"),
                pl.len().over(["user_id", "microcat_id", "region_id"]).cast(pl.Float64).alias("ub_reqs"),
                pl.len().over("user_id").cast(pl.Float64).alias("u_reqs"),
                (
                        pl.int_range(pl.len()).over(["user_id", "microcat_id", "region_id"])
                        == (pl.len().over(["user_id", "microcat_id", "region_id"]) - 1)
                ).alias("is_last"),
                pl.lit(s_idx, dtype=pl.Int32).alias("slice_idx"),
            )
            .select("group_id", "ub_reqs", "u_reqs", "is_last", "slice_idx")
        )
        parts.append(d)
    return pl.concat(parts)


def _compute_row_weights(
        g_ids: np.ndarray,
        meta_df: pl.DataFrame,
        weight_mode: str,
        alpha: float,
        slice_decay: float,
        refit_12d: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert np.all(g_ids[:-1] <= g_ids[1:]), "group_id array must be sorted ascending"
    uniq_g, counts = np.unique(g_ids, return_counts=True)
    j = pl.DataFrame({"group_id": uniq_g}).join(meta_df, on="group_id", how="left", maintain_order="left")
    if weight_mode == "bucket":
        base = np.power(j["ub_reqs"].fill_null(1.0).to_numpy(), -alpha)
    elif weight_mode == "user":
        base = np.power(j["u_reqs"].fill_null(1.0).to_numpy(), -alpha)
    elif weight_mode == "none":
        base = np.ones(len(uniq_g), dtype=np.float64)
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")

    s_idx = j["slice_idx"].fill_null(1).to_numpy().astype(np.float64)
    dec_exp = s_idx if refit_12d else np.maximum(0.0, s_idx - 1.0)
    w_grp = base * np.power(slice_decay, dec_exp)
    w_grp_norm = (w_grp / np.mean(w_grp)).astype(np.float32)

    w_row = np.repeat(w_grp, counts)
    w_row_norm = (w_row / np.mean(w_row)).astype(np.float32)
    return counts.astype(np.int32), w_grp_norm, w_row_norm


def _load_train_arrays(
        paths: list[Path],
        feat_cols: list[str],
        keep_gids: pl.DataFrame | None = None,
        max_rows: int | None = None,
        chunk_size: int = 400_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f_exprs = [pl.col(c).cast(pl.Float32) for c in feat_cols]
    total = 0
    for p in paths:
        lf = pl.scan_parquet(p).select("group_id")
        if keep_gids is not None:
            lf = lf.join(keep_gids.lazy(), on="group_id", how="semi")
        total += int(lf.select(pl.len()).collect().item())
    if max_rows is not None:
        total = min(total, max_rows)

    x = np.empty((total, len(feat_cols)), dtype=np.float32)
    y = np.empty(total, dtype=np.float32)
    g = np.empty(total, dtype=np.int64)
    cur = 0
    for p in paths:
        lf = pl.scan_parquet(p)
        n_p = int(lf.select(pl.len()).collect().item())
        for off in range(0, n_p, chunk_size):
            if cur >= total:
                break
            ch = lf.slice(off, chunk_size).collect()
            if keep_gids is not None:
                ch = ch.join(keep_gids, on="group_id", how="semi")
            if ch.is_empty():
                continue
            m = min(len(ch), total - cur)
            ch = add_extra_features(ch.head(m))
            x[cur: cur + m] = ch.select(f_exprs).to_numpy()
            y[cur: cur + m] = ch["label"].to_numpy().astype(np.float32)
            g[cur: cur + m] = ch["group_id"].to_numpy().astype(np.int64)
            cur += m
    if cur < total:
        x, y, g = x[:cur], y[:cur], g[:cur]
    if not np.all(g[:-1] <= g[1:]):
        order = np.argsort(g, kind="mergesort")
        x, y, g = x[order], y[order], g[order]
    return x, y, g


def _load_val_es_arrays(
        val_path: Path,
        ctx: EvalCtx,
        feat_cols: list[str],
        max_queries: int | None = None,
        chunk_size: int = 500_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_ids = ctx.dedup_pos_ids.head(max_queries) if max_queries is not None else ctx.dedup_pos_ids
    f_exprs = [pl.col(c).cast(pl.Float32) for c in feat_cols]
    lf = pl.scan_parquet(val_path)
    total_file = int(lf.select(pl.len()).collect().item())
    n_val = int(
        lf.select(pl.col("req_idx").cast(pl.UInt32))
        .join(q_ids.lazy(), on="req_idx", how="semi")
        .select(pl.len())
        .collect()
        .item()
    )
    x = np.empty((n_val, len(feat_cols)), dtype=np.float32)
    y = np.empty(n_val, dtype=np.float32)
    r = np.empty(n_val, dtype=np.uint32)
    cur = 0
    for off in range(0, total_file, chunk_size):
        ch = (
            lf.slice(off, chunk_size)
            .collect()
            .with_columns(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
            .join(q_ids, on="req_idx", how="semi")
        )
        m = len(ch)
        if m == 0:
            continue
        ch = add_extra_features(
            ch.join(ctx.val_tgt_u, on=["req_idx", "item_id"], how="left", maintain_order="left").with_columns(
                pl.col("label").fill_null(0)
            )
        )
        x[cur: cur + m] = ch.select(f_exprs).to_numpy()
        y[cur: cur + m] = ch["label"].to_numpy().astype(np.float32)
        r[cur: cur + m] = ch["req_idx"].to_numpy().astype(np.uint32)
        cur += m
    assert cur == n_val, f"Val ES mismatch: {cur} vs {n_val}"
    assert np.all(r[:-1] <= r[1:]), "val_feats_v5 must be sorted by req_idx"
    _, counts = np.unique(r, return_counts=True)
    return x, y, r, counts.astype(np.int32)


def _to_cb_features(x: np.ndarray, feat_cols: list[str]) -> FeaturesData:
    cat_idx = feat_cols.index("microcat_idx")
    num_mask = np.ones(len(feat_cols), dtype=bool)
    num_mask[cat_idx] = False
    num_cols = [c for i, c in enumerate(feat_cols) if i != cat_idx]
    x_num = np.ascontiguousarray(x[:, num_mask], dtype=np.float32)
    ci = np.nan_to_num(x[:, cat_idx], nan=0.0).astype(np.int32)
    mx = max(32, int(ci.max()) + 1) if len(ci) > 0 else 32
    lut = np.empty(mx, dtype=object)
    for v in range(mx):
        lut[v] = str(v).encode("ascii")
    x_cat = np.ascontiguousarray(lut[np.clip(ci, 0, mx - 1)].reshape(-1, 1))
    return FeaturesData(
        num_feature_data=x_num,
        cat_feature_data=x_cat,
        num_feature_names=num_cols,
        cat_feature_names=["microcat_idx"],
    )


def _predict_stream(
        family: str,
        model,
        path: Path,
        feat_cols: list[str],
        best_iter: int,
        to_logit: bool,
        chunk_size: int = 500_000,
) -> pl.DataFrame:
    lf = pl.scan_parquet(path)
    total = int(lf.select(pl.len()).collect().item())
    f_exprs = [pl.col(c).cast(pl.Float32) for c in feat_cols]
    ftypes = ["c" if c == "microcat_idx" else "q" for c in feat_cols]
    parts: list[pl.DataFrame] = []
    for off in range(0, total, chunk_size):
        ch = add_extra_features(lf.slice(off, chunk_size).collect())
        xc = ch.select(f_exprs).to_numpy()
        if family == "lgb":
            p = model.predict(xc, num_iteration=best_iter).astype(np.float64)
            if to_logit:
                p = np.clip(p, 1e-6, 1.0 - 1e-6)
                p = np.log(p / (1.0 - p))
        elif family == "xgb":
            dm = xgb.DMatrix(xc, feature_names=feat_cols, feature_types=ftypes, enable_categorical=True, nthread=-1)
            p = model.predict(dm, iteration_range=(0, best_iter), output_margin=True).astype(np.float64)
            del dm
        elif family == "cat":
            pl_c = Pool(_to_cb_features(xc, feat_cols), thread_count=-1)
            p = model.predict(pl_c, prediction_type="RawFormulaVal", thread_count=-1).astype(np.float64)
            del pl_c
        else:
            raise ValueError(family)
        parts.append(
            ch.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)).with_columns(
                pl.Series("score", p.astype(np.float32))
            )
        )
    return pl.concat(parts)


MODEL_SPECS = {
    "lgb_bin": ("lgb", "binary", True, 0.035, 95, 25.0, 0.45, 0),
    "lgb_rank": ("lgb", "lambdarank", False, 0.035, 95, 25.0, 0.45, 1),
    "lgb_xendcg": ("lgb", "rank_xendcg", False, 0.035, 95, 25.0, 0.45, 2),
    "xgb_bin": ("xgb", "binary:logistic", True, 0.035, 7, 40.0, 0.45, 20),
    "xgb_rank": ("xgb", "rank:ndcg", False, 0.035, 6, 80.0, 0.45, 21),
    "cat_logloss": ("cat", "Logloss", True, 0.050, 6, 22.0, 1.0, 10),
    "cat_logloss_d7": ("cat", "Logloss", True, 0.045, 7, 28.0, 1.0, 12),
    "cat_qsoftmax": ("cat", "QuerySoftMax", False, 0.055, 6, 18.0, 1.0, 11),
}


def train_one(
        spec_key: str,
        save_name: str,
        drop_rrf: bool,
        weight_mode: str,
        alpha: float,
        slice_decay: float,
        dedup_train: bool,
        refit_12d: bool,
        fixed_iters: int | None,
        seed_offset: int,
        force: bool,
        ctx: EvalCtx | None,
) -> None:
    ENS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    vp_path = ENS_DIR / f"val_preds_{save_name}.parquet"
    tp_path = ENS_DIR / f"test_preds_{save_name}.parquet"
    if not force and tp_path.exists() and (refit_12d or vp_path.exists()):
        print(f"Skipping completed {save_name}")
        return

    if refit_12d:
        assert fixed_iters is not None and fixed_iters > 0, "--refit-12d requires --iters N"

    family, obj, is_bin, lr, depth_or_leaves, l2, colsample, base_seed = MODEL_SPECS[spec_key]
    seed = RANDOM_SEED + base_seed + seed_offset
    train_paths = [VAL_SAMP_V5, TRAIN_V5_11D] if refit_12d else [TRAIN_V5_11D]
    feat_cols = get_feat_cols(TRAIN_V5_11D, drop_rrf=drop_rrf)
    meta_df = _load_slice_meta(refit_12d=refit_12d)
    keep_gids = meta_df.filter(pl.col("is_last")).select("group_id") if dedup_train else None

    t0 = time.time()
    print(
        f"\n=== TRAIN {save_name} ({family}/{obj}, feats={len(feat_cols)}, drop_rrf={drop_rrf}, "
        f"w={weight_mode}:{alpha:.2f}, decay={slice_decay:.2f}, dedup_tr={dedup_train}, refit12d={refit_12d}) ==="
    )
    x_tr, y_tr, g_tr = _load_train_arrays(train_paths, feat_cols, keep_gids=keep_gids)
    g_tr_cnt, w_tr_grp, w_tr_row = _compute_row_weights(g_tr, meta_df, weight_mode, alpha, slice_decay, refit_12d)
    print(
        f"  Loaded train: {len(y_tr):,} rows ({len(g_tr_cnt):,} q), pos_rate={float(y_tr.mean()):.4f} ({time.time() - t0:.1f}s)")

    x_va = y_va = r_va = g_va_cnt = None
    if not refit_12d:
        assert ctx is not None
        x_va, y_va, r_va, g_va_cnt = _load_val_es_arrays(VAL_V5_PATH, ctx, feat_cols)
        print(f"  Loaded DEDUP_VAL ES: {len(y_va):,} rows ({len(g_va_cnt):,} q)")

    t_fit = time.time()
    if family == "lgb":
        ds_p = {
            "max_bin": 255,
            "feature_pre_filter": False,
            "force_col_wise": True,
            "data_random_seed": seed,
            "verbose": -1,
        }
        dtr = lgb.Dataset(
            x_tr,
            label=y_tr.astype(np.int32),
            group=None if (is_bin and refit_12d) else g_tr_cnt,
            weight=w_tr_row,
            feature_name=feat_cols,
            categorical_feature=["microcat_idx"],
            params=ds_p,
            free_raw_data=True,
        ).construct()
        del x_tr, y_tr, g_tr
        gc.collect()
        dva = None
        if not refit_12d:
            dva = lgb.Dataset(
                x_va,
                label=y_va.astype(np.int32),
                group=g_va_cnt,
                reference=dtr,
                feature_name=feat_cols,
                categorical_feature=["microcat_idx"],
                params=ds_p,
                free_raw_data=True,
            ).construct()
            del x_va, y_va, r_va
            gc.collect()
        params = {
            **ds_p,
            "objective": obj,
            "boosting_type": "gbdt",
            "learning_rate": lr,
            "num_leaves": depth_or_leaves,
            "min_child_samples": 400,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": colsample,
            "reg_alpha": 4.0,
            "reg_lambda": l2,
            "cat_smooth": 150.0,
            "cat_l2": 30.0,
            "n_jobs": -1,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
            "deterministic": True,
            "first_metric_only": True,
            "label_gain": [0, 1],
        }
        if obj == "lambdarank":
            params["lambdarank_truncation_level"] = 10
        if not refit_12d:
            params["metric"] = ["ndcg"]
            params["eval_at"] = [10]
            model = lgb.train(
                params,
                dtr,
                num_boost_round=fixed_iters or 2800,
                valid_sets=[dva],
                valid_names=["dedup_es"],
                callbacks=[lgb.early_stopping(120, verbose=True), lgb.log_evaluation(100)],
            )
            best_iter = int(model.best_iteration)
        else:
            model = lgb.train(
                params,
                dtr,
                num_boost_round=int(fixed_iters),
                callbacks=[lgb.log_evaluation(100)],
            )
            best_iter = int(fixed_iters)
        model.save_model(str(MODEL_DIR / f"{save_name}.txt"))
        gains = model.feature_importance("gain")
        tg = float(gains.sum()) + 1e-9
        top_idx = np.argsort(gains)[::-1][:10]
        print("  Top-10 gain: " + ", ".join(f"{feat_cols[i]}:{gains[i] / tg * 100:.1f}%" for i in top_idx))
        del dtr, dva
        gc.collect()

    elif family == "xgb":
        ftypes = ["c" if c == "microcat_idx" else "q" for c in feat_cols]
        dtr = (
            xgb.QuantileDMatrix(
                x_tr,
                label=y_tr,
                weight=w_tr_row,
                max_bin=256,
                feature_names=feat_cols,
                feature_types=ftypes,
                enable_categorical=True,
                nthread=-1,
            )
            if is_bin
            else xgb.QuantileDMatrix(
                x_tr,
                label=y_tr,
                group=g_tr_cnt,
                weight=w_tr_grp,
                max_bin=256,
                feature_names=feat_cols,
                feature_types=ftypes,
                enable_categorical=True,
                nthread=-1,
            )
        )
        del x_tr, y_tr, g_tr
        gc.collect()
        dva = None
        if not refit_12d:
            dva = xgb.QuantileDMatrix(
                x_va,
                label=y_va,
                group=g_va_cnt,
                ref=dtr,
                max_bin=256,
                feature_names=feat_cols,
                feature_types=ftypes,
                enable_categorical=True,
                nthread=-1,
            )
            del x_va, y_va, r_va
            gc.collect()
        params = {
            "objective": obj,
            "tree_method": "hist",
            "max_bin": 256,
            "max_cat_to_onehot": 32,
            "max_depth": depth_or_leaves,
            "learning_rate": lr,
            "subsample": 0.8,
            "colsample_bytree": colsample,
            "min_child_weight": 50.0,
            "reg_alpha": 4.0,
            "reg_lambda": l2,
            "nthread": -1,
            "seed": seed,
        }
        if not refit_12d:
            params["eval_metric"] = "ndcg@10"
            model = xgb.train(
                params,
                dtr,
                num_boost_round=fixed_iters or 2400,
                evals=[(dva, "dedup_es")],
                early_stopping_rounds=120,
                verbose_eval=100,
            )
            best_iter = int(model.best_iteration) + 1
        else:
            model = xgb.train(params, dtr, num_boost_round=int(fixed_iters), verbose_eval=100)
            best_iter = int(fixed_iters)
        model.save_model(str(MODEL_DIR / f"{save_name}.ubj"))
        del dtr, dva
        gc.collect()

    elif family == "cat":
        fd_tr = _to_cb_features(x_tr, feat_cols)
        del x_tr
        gc.collect()
        tr_pool = Pool(
            fd_tr,
            label=y_tr,
            group_id=g_tr,
            weight=w_tr_row if is_bin else None,
            group_weight=None if is_bin else w_tr_row,
            thread_count=-1,
        )
        del fd_tr, y_tr, g_tr
        gc.collect()
        tr_pool.quantize(border_count=64, nan_mode="Min", task_type="CPU")

        va_pool = None
        b_file = MODEL_DIR / f".tmp_borders_{save_name}.tsv"
        if not refit_12d:
            tr_pool.save_quantization_borders(str(b_file))
            fd_va = _to_cb_features(x_va, feat_cols)
            del x_va
            gc.collect()
            va_pool = Pool(fd_va, label=y_va, group_id=r_va.astype(np.int64), thread_count=-1)
            del fd_va, y_va, r_va
            gc.collect()
            va_pool.quantize(input_borders=str(b_file), task_type="CPU")
            b_file.unlink(missing_ok=True)

        cb_params = {
            "loss_function": obj,
            "iterations": int(fixed_iters) if refit_12d else (fixed_iters or 2200),
            "learning_rate": lr,
            "depth": depth_or_leaves,
            "l2_leaf_reg": l2,
            "rsm": 0.5,
            "border_count": 64,
            "max_ctr_complexity": 1,
            "one_hot_max_size": 32,
            "has_time": True,
            "random_seed": seed,
            "thread_count": -1,
            "allow_writing_files": False,
        }
        if not refit_12d:
            cb_params["eval_metric"] = "NDCG:top=10"
            cb_params["early_stopping_rounds"] = 120
            model = CatBoost(cb_params)
            model.fit(tr_pool, eval_set=va_pool, verbose=100, use_best_model=True)
            best_iter = int(model.get_best_iteration()) + 1
        else:
            model = CatBoost(cb_params)
            model.fit(tr_pool, verbose=100)
            best_iter = int(fixed_iters)
        model.save_model(str(MODEL_DIR / f"{save_name}.cbm"))
        del tr_pool, va_pool
        gc.collect()
    else:
        raise ValueError(family)

    fit_s = time.time() - t_fit
    tp = _predict_stream(family, model, TEST_V5_PATH, feat_cols, best_iter, to_logit=is_bin)
    tp.write_parquet(tp_path)
    del tp

    if not refit_12d and ctx is not None:
        vp = _predict_stream(family, model, VAL_V5_PATH, feat_cols, best_iter, to_logit=is_bin)
        vp.write_parquet(vp_path)
        nd, umac, r10, r100 = _score_dedup_vec(vp, ctx)
        diff, se_u, z_val = _paired_vs_sub4(nd, ctx)
        f_nd, f_r100 = _score_full_summary(vp, ctx)
        del vp
        tot_s = time.time() - t0
        print(
            f">>> {save_name} | iter={best_iter} | DEDUP={float(nd.mean()):.5f} "
            f"({diff:+.5f} vs Sub4, SE={se_u:.5f}, z={z_val:+.2f}) | "
            f"umac={umac:.5f} | dR@10={r10:.5f} | dR@100={r100:.5f} | "
            f"FULL={f_nd:.5f} | fR@100={f_r100:.5f} ({tot_s:.0f}s)"
        )
        rec = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "name": save_name,
            "spec": spec_key,
            "drop_rrf": drop_rrf,
            "weight_mode": weight_mode,
            "alpha": alpha,
            "dedup_train": dedup_train,
            "refit_12d": False,
            "best_iter": best_iter,
            "dedup_ndcg": round(float(nd.mean()), 6),
            "diff_sub4": round(diff, 6),
            "se_u": round(se_u, 6),
            "z_sub4": round(z_val, 3),
            "dedup_umacro": round(umac, 6),
            "dedup_r10": round(r10, 6),
            "dedup_r100": round(r100, 6),
            "full_ndcg": round(f_nd, 6),
            "full_r100": round(f_r100, 6),
            "fit_s": round(fit_s, 1),
        }
    else:
        print(f">>> {save_name} [REFIT 12D] | iter={best_iter} | saved {tp_path.name} ({time.time() - t0:.0f}s)")
        rec = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "name": save_name,
            "spec": spec_key,
            "drop_rrf": drop_rrf,
            "weight_mode": weight_mode,
            "alpha": alpha,
            "refit_12d": True,
            "best_iter": best_iter,
            "fit_s": round(fit_s, 1),
        }

    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    del model
    gc.collect()


def run_smoke() -> None:
    print("=== V5 SMOKE CHECK ===")
    for p in (TRAIN_V5_11D, VAL_SAMP_V5, VAL_V5_PATH, TEST_V5_PATH):
        assert p.exists(), f"Missing {p}"
        print(f"  OK {p.name} ({p.stat().st_size / 1e9:.2f} GB)")
    f_full = get_feat_cols(TRAIN_V5_11D, drop_rrf=False)
    f_nr = get_feat_cols(TRAIN_V5_11D, drop_rrf=True)
    dropped = [c for c in f_full if c not in set(f_nr)]
    print(f"  Features: full={len(f_full)}, no_rrf={len(f_nr)} | dropped({len(dropped)})={dropped}")

    ctx = build_eval_ctx()
    print(
        f"  DEDUP_VAL: {ctx.n_dedup:,} buckets ({ctx.n_users:,} users) | with >=1 hit in v5 pool: {len(ctx.dedup_pos_ids):,}")
    if ctx.ref_sub4_nd is not None:
        print(f"  Ref SUB4_cb25 (LB=0.18945) on DEDUP_VAL: {ctx.ref_sub4_mean:.5f}")

    x_tr, y_tr, g_tr = _load_train_arrays([VAL_SAMP_V5, TRAIN_V5_11D], f_full, max_rows=6_000)
    assert not np.isinf(x_tr).any(), "Found inf values in train_feats_v5!"
    print(f"  OK no inf in train_feats_v5 (cols with NaN: {int(np.isnan(x_tr).any(axis=0).sum())})")

    meta = _load_slice_meta(refit_12d=True)
    g_cnt, w_grp, w_row = _compute_row_weights(g_tr, meta, "bucket", 1.0, 0.95, refit_12d=True)
    x_va, y_va, r_va, g_va_cnt = _load_val_es_arrays(VAL_V5_PATH, ctx, f_full, max_queries=60)
    assert not np.isinf(x_va).any(), "Found inf values in val_feats_v5!"
    print(f"  OK no inf in val_feats_v5 (cols with NaN: {int(np.isnan(x_va).any(axis=0).sum())})")

    # LightGBM
    dtr = lgb.Dataset(
        x_tr,
        label=y_tr.astype(np.int32),
        group=g_cnt,
        weight=w_row,
        feature_name=f_full,
        categorical_feature=["microcat_idx"],
        params={"verbose": -1, "force_col_wise": True},
    ).construct()
    dva = lgb.Dataset(
        x_va,
        label=y_va.astype(np.int32),
        group=g_va_cnt,
        reference=dtr,
        feature_name=f_full,
        categorical_feature=["microcat_idx"],
        params={"verbose": -1, "force_col_wise": True},
    ).construct()
    lb = lgb.train({"objective": "binary", "metric": "ndcg", "eval_at": [10], "verbose": -1}, dtr, num_boost_round=5,
                   valid_sets=[dva])
    lr_m = lgb.train(
        {"objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "label_gain": [0, 1], "verbose": -1}, dtr,
        num_boost_round=5, valid_sets=[dva])
    assert len(lb.predict(x_va[:10], num_iteration=5)) == 10 and len(lr_m.predict(x_va[:10], num_iteration=5)) == 10
    print("  OK LightGBM (binary, lambdarank)")

    # XGBoost
    ftypes = ["c" if c == "microcat_idx" else "q" for c in f_full]
    xd_b = xgb.QuantileDMatrix(x_tr, label=y_tr, weight=w_row, max_bin=64, feature_names=f_full, feature_types=ftypes, enable_categorical=True)
    xd_vb = xgb.QuantileDMatrix(x_va, label=y_va, group=g_va_cnt, ref=xd_b, max_bin=64, feature_names=f_full, feature_types=ftypes, enable_categorical=True)
    xd_chk = xgb.DMatrix(x_va[:10], feature_names=f_full, feature_types=ftypes, enable_categorical=True)
    mb = xgb.train({"objective": "binary:logistic", "eval_metric": "ndcg@10", "tree_method": "hist", "max_bin": 64, "max_depth": 4, "max_cat_to_onehot": 32}, xd_b, num_boost_round=5, evals=[(xd_vb, "v")], verbose_eval=False)
    xd_r = xgb.QuantileDMatrix(x_tr, label=y_tr, group=g_cnt, weight=w_grp, max_bin=64, feature_names=f_full, feature_types=ftypes, enable_categorical=True)
    xd_vr = xgb.QuantileDMatrix(x_va, label=y_va, group=g_va_cnt, ref=xd_r, max_bin=64, feature_names=f_full, feature_types=ftypes, enable_categorical=True)
    mr = xgb.train({"objective": "rank:ndcg", "eval_metric": "ndcg@10", "tree_method": "hist", "max_bin": 64, "max_depth": 4, "max_cat_to_onehot": 32}, xd_r, num_boost_round=5, evals=[(xd_vr, "v")], verbose_eval=False)
    assert len(mb.predict(xd_chk, iteration_range=(0, 5), output_margin=True)) == 10
    assert len(mr.predict(xd_chk, iteration_range=(0, 5), output_margin=True)) == 10
    print("  OK XGBoost (binary:logistic, rank:ndcg)")

    # CatBoost
    fd_tr = _to_cb_features(x_tr, f_full)
    fd_va = _to_cb_features(x_va, f_full)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bf = MODEL_DIR / ".tmp_smoke_borders.tsv"
    cp_b = Pool(fd_tr, label=y_tr, group_id=g_tr, weight=w_row, thread_count=-1)
    cp_b.quantize(border_count=64, nan_mode="Min", task_type="CPU")
    cp_b.save_quantization_borders(str(bf))
    cp_vb = Pool(fd_va, label=y_va, group_id=r_va.astype(np.int64), thread_count=-1)
    cp_vb.quantize(input_borders=str(bf), task_type="CPU")
    cp_q = Pool(fd_tr, label=y_tr, group_id=g_tr, group_weight=w_row, thread_count=-1)
    cp_q.quantize(border_count=64, nan_mode="Min", task_type="CPU")
    cp_q.save_quantization_borders(str(bf))
    cp_vq = Pool(fd_va, label=y_va, group_id=r_va.astype(np.int64), thread_count=-1)
    cp_vq.quantize(input_borders=str(bf), task_type="CPU")
    bf.unlink(missing_ok=True)
    cb_common = {"eval_metric": "NDCG:top=10", "iterations": 5, "depth": 4, "rsm": 0.5, "max_ctr_complexity": 1, "one_hot_max_size": 32, "has_time": True, "thread_count": -1, "allow_writing_files": False}
    cb_b = CatBoost({"loss_function": "Logloss", **cb_common})
    cb_b.fit(cp_b, eval_set=cp_vb, verbose=False)
    cb_q = CatBoost({"loss_function": "QuerySoftMax", **cb_common})
    cb_q.fit(cp_q, eval_set=cp_vq, verbose=False)
    assert len(cb_b.predict(cp_vb, prediction_type="RawFormulaVal", thread_count=-1)) == len(y_va)
    assert len(cb_q.predict(cp_vq, prediction_type="RawFormulaVal", thread_count=-1)) == len(y_va)
    print("  OK CatBoost (Logloss, QuerySoftMax, quantization, predict)")
    print("V5 SMOKE CHECK PASSED!")


def _parse_weights(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in spec.split(","):
        k, v = part.strip().split(":")
        out[k.strip()] = float(v.strip())
    tot = sum(out.values())
    assert tot > 0, "Weight sum must be positive"
    return {k: v / tot for k, v in out.items()}


def _blend_zscore(
        split: str,
        weights: dict[str, float],
        base_pool_path: Path,
        fill_z: float = -2.0,
        req_filter: pl.DataFrame | None = None,
) -> pl.DataFrame:
    base_lf = pl.scan_parquet(base_pool_path).select(
        pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)
    )
    if req_filter is not None:
        base_lf = base_lf.join(req_filter.lazy(), on="req_idx", how="semi")
    blend = base_lf.collect().with_columns(_f64(0.0).alias("score"))
    n_exp = len(blend)
    for name, w in weights.items():
        p = ENS_DIR / f"{split}_preds_{name}.parquet"
        assert p.exists(), f"Missing {p}"
        lf = pl.scan_parquet(p).select(
            pl.col("req_idx").cast(pl.UInt32),
            pl.col("item_id").cast(pl.Int32),
            pl.col("score").cast(pl.Float64),
        )
        if req_filter is not None:
            lf = lf.join(req_filter.lazy(), on="req_idx", how="semi")
        df = lf.collect()
        sd = pl.col("score").std().over("req_idx").fill_null(0.0).fill_nan(0.0)
        part = df.select(
            "req_idx",
            "item_id",
            ((pl.col("score") - pl.col("score").mean().over("req_idx")) / (sd + _f64(1e-6))).alias("z"),
        )
        blend = blend.join(part, on=["req_idx", "item_id"], how="left", maintain_order="left").select(
            "req_idx",
            "item_id",
            (pl.col("score") + pl.col("z").fill_null(_f64(fill_z)) * _f64(w)).alias("score"),
        )
        assert len(blend) == n_exp, f"Row mismatch after {name}: {len(blend)} vs {n_exp}"
    s = blend["score"]
    assert s.null_count() == 0 and not s.is_nan().any() and not s.is_infinite().any(), "Invalid blend scores!"
    return blend.with_columns(pl.col("score").cast(pl.Float32))


def _filter_valid_test_preds(df: pl.DataFrame, test_req: pl.DataFrame) -> pl.DataFrame:
    """Enforce hard serving constraints against full history and active catalog before top-10 cut.

    Stage-1 generators filter messaged items within each (microcat_id, region_id) shard;
    this final guard also catches rare cross-bucket pairs where catalog metadata shifted.
    """
    from src.config import CATALOG_PATH, HISTORY_PATH

    cat = pl.read_parquet(CATALOG_PATH, columns=["item_id", "microcat_id", "region_id"]).with_columns(
        pl.col("item_id").cast(pl.Int32)
    )
    req_meta = (
        test_req.select(pl.col("req_idx").cast(pl.UInt32), "user_id", pl.col("anchor_item_id").cast(pl.Int32))
        .join(
            cat.rename({"item_id": "anchor_item_id", "microcat_id": "a_mc", "region_id": "a_reg"}),
            on="anchor_item_id",
            how="left",
        )
    )
    req_users = req_meta.select("user_id").unique().lazy()
    messaged = (
        pl.scan_parquet(HISTORY_PATH)
        .filter(pl.col("event_type") == "first_text_message")
        .join(req_users, on="user_id", how="semi")
        .select("user_id", pl.col("item_id").cast(pl.Int32))
        .unique()
        .collect()
    )
    n_before = len(df)
    out = (
        df.join(req_meta, on="req_idx", how="left")
        .join(cat, on="item_id", how="inner")
        .filter(
            (pl.col("item_id") != pl.col("anchor_item_id"))
            & (pl.col("microcat_id") == pl.col("a_mc"))
            & (pl.col("region_id") == pl.col("a_reg"))
        )
        .join(messaged, on=["user_id", "item_id"], how="anti")
        .select("req_idx", "item_id", "score")
    )
    removed = n_before - len(out)
    if removed:
        print(f"  Post-filter removed {removed:,} ineligible candidate pair(s) before top-10 cut")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["smoke", "train", "eval", "sub"], required=True)
    parser.add_argument("--spec", choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--name", default=None)
    parser.add_argument("--drop-rrf", action="store_true")
    parser.add_argument("--weight-mode", choices=["bucket", "user", "none"], default="bucket")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--slice-decay", type=float, default=0.95)
    parser.add_argument("--dedup-train", action="store_true")
    parser.add_argument("--refit-12d", action="store_true")
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--weights", default=None, help="Comma-separated model:weight pairs for eval/sub")
    parser.add_argument("--fill-z", type=float, default=-2.0)
    parser.add_argument("--out", default=str(OUTPUTS_DIR / "answer.csv"))
    args = parser.parse_args()

    if args.stage == "smoke":
        run_smoke()
    elif args.stage == "train":
        assert args.spec and args.name, "--stage train requires --spec and --name"
        ctx = None if args.refit_12d else build_eval_ctx()
        train_one(
            spec_key=args.spec,
            save_name=args.name,
            drop_rrf=args.drop_rrf,
            weight_mode=args.weight_mode,
            alpha=args.alpha,
            slice_decay=args.slice_decay,
            dedup_train=args.dedup_train,
            refit_12d=args.refit_12d,
            fixed_iters=args.iters,
            seed_offset=args.seed_offset,
            force=args.force,
            ctx=ctx,
        )
    elif args.stage == "eval":
        assert args.weights, "--stage eval requires --weights"
        ws = _parse_weights(args.weights)
        ctx = build_eval_ctx()
        bl = _blend_zscore("val", ws, VAL_V5_PATH, fill_z=args.fill_z, req_filter=ctx.dedup_req.select("req_idx"))
        nd, umac, r10, r100 = _score_dedup_vec(bl, ctx)
        diff, se_u, z_val = _paired_vs_sub4(nd, ctx)
        print(f"Weights: { {k: round(v, 4) for k, v in ws.items()} }")
        print(
            f"DEDUP={float(nd.mean()):.5f} ({diff:+.5f} vs Sub4, SE={se_u:.5f}, z={z_val:+.2f}) | "
            f"umac={umac:.5f} | dR@10={r10:.5f} | dR@100={r100:.5f}"
        )
    elif args.stage == "sub":
        assert args.weights, "--stage sub requires --weights"
        ws = _parse_weights(args.weights)
        print(f"Building submission with fill_z={args.fill_z}: { {k: round(v, 4) for k, v in ws.items()} }")
        bl = _blend_zscore("test", ws, TEST_V5_PATH, fill_z=args.fill_z)
        test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
        bl = _filter_valid_test_preds(bl, test_req)
        top10 = (
            bl.sort(["req_idx", "score", "item_id"], descending=[False, True, False])
            .group_by("req_idx", maintain_order=True)
            .head(10)
            .with_columns((pl.int_range(pl.len()).over("req_idx") + 1).cast(pl.UInt16).alias("rank"))
        )
        out_p = Path(args.out)
        save_submission(top10, test_req, out_p)
        print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
