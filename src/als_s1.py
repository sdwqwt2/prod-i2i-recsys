from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import time

import numpy as np
import polars as pl

from src.als_features import (
    _chunked_dot,
    _compute_noself_centroid_cos,
    _diff_max_expr,
    _fit_bm25_als,
    _lookup_idx,
    _z_expr,
)
from src.config import (
    ACTIVE_CATALOG_PATH,
    ARTIFACTS_DIR,
    HISTORY_BY_MC_DIR,
    HISTORY_PATH,
    RANDOM_SEED,
    REQUESTS_PATH,
    TEST_CUTOFF_US,
    US_IN_HOUR,
    VAL_CUTOFF_US,
)
from src.generators import EMPTY_REG_SCHEMA
from src.metrics import evaluate_predictions
from src.u2u import U2U_VERSION
from src.validation import load_or_create_val_split

POOL_V2_VERSION = "v2als"
ALS_V2_VERSION = "v2"
CUTOFF_HOURS_11D = (-48, -72, -96, -120, -144, -168, -192, -216, -240, -264, -288)
K_RAW = 60

HEAD_CAPS = {
    "base_u2i_dot": 20,
    "rec_u2i_cos": 25,
    "rec_u2i_dot": 15,
    "base_i2i_cos": 15,
    "rec_i2i_cos": 15,
}
HEAD_NAMES = tuple(HEAD_CAPS.keys())

ALS_V2_COLS = [
    # Stage-1 retrieval metadata (global bucket top-60 ranks, 999 if absent)
    "is_new_als",
    "r_als_base_u2i_dot",
    "r_als_rec_u2i_cos",
    "r_als_rec_u2i_dot",
    "r_als_base_i2i_cos",
    "r_als_rec_i2i_cos",
    "als_n_heads",
    "als_rrf_s1",
    # Base 28d BM25-ALS (d=48)
    "als_u_dot",
    "als_u_cos",
    "als_anc_dot",
    "als_anc_cos",
    "als_u5_noself_cos",
    "als_hi_noself_cos",
    "als_u_norm",
    "als_i_norm",
    "als_anc_i_norm_ratio",
    "als_u5_minus_u_cos",
    # Recent 4d BM25-ALS (d=32)
    "als_rec_u_dot",
    "als_rec_u_cos",
    "als_rec_anc_cos",
    "als_rec_u5_noself_cos",
    # Full-pool within-request normalizations
    "als_u_dot_z",
    "als_u_dot_diff_max",
    "als_u_cos_z",
    "als_u_cos_diff_max",
    "als_anc_cos_z",
    "als_anc_cos_diff_max",
    "als_u5_noself_cos_z",
    "als_rec_u_dot_z",
    "als_rec_u_cos_z",
    "als_rec_u_cos_diff_max",
]

EMPTY_RANK_DF = pl.DataFrame(
    schema={"req_idx": pl.UInt32, "item_id": pl.Int32, "_r": pl.Int16}
)
EMPTY_PAIRS = pl.DataFrame(schema={"req_idx": pl.UInt32, "item_id": pl.Int32})


def _empty_als_v2(pairs: pl.DataFrame) -> pl.DataFrame:
    rank_set = {f"r_als_{h}" for h in HEAD_NAMES}
    return pairs.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        *[
            pl.lit(999.0 if c in rank_set else 0.0, dtype=pl.Float32).alias(c)
            for c in ALS_V2_COLS
        ],
    )


def _raw_u2i_head(
        reg_req: pl.DataFrame,
        active_ids: pl.DataFrame,
        u_ids: np.ndarray,
        i_ids: np.ndarray,
        q_mat: np.ndarray,
        i_mat: np.ndarray,
        u_valid: np.ndarray,
        msg_ui: pl.DataFrame,
) -> pl.DataFrame:
    up = _lookup_idx(u_ids, reg_req["user_id"].unique().to_numpy())
    up = up[up >= 0]
    up = up[u_valid[up]]
    if len(up) == 0:
        return EMPTY_RANK_DF
    excl = _build_msg_exclude(msg_ui, u_ids, i_ids, up)
    qu, ci, rk = _topk_batch(q_mat, i_mat, up, i_ids, k=K_RAW, exclude_map=excl)
    if len(qu) == 0:
        return EMPTY_RANK_DF
    cand_u = (
        pl.DataFrame(
            {"user_id": u_ids[qu], "item_id": pl.Series(ci).cast(pl.Int32), "_r": rk}
        )
        .join(active_ids, on="item_id", how="semi")
    )
    if cand_u.is_empty():
        return EMPTY_RANK_DF
    return (
        reg_req.select(
            pl.col("req_idx").cast(pl.UInt32),
            "user_id",
            pl.col("anchor_item_id").cast(pl.Int32),
        )
        .join(cand_u, on="user_id", how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select("req_idx", "item_id", "_r")
    )


def _raw_i2i_head(
        reg_req: pl.DataFrame,
        active_ids: pl.DataFrame,
        i_ids: np.ndarray,
        q_mat: np.ndarray,
        i_mat: np.ndarray,
        i_valid: np.ndarray,
        msg_ui: pl.DataFrame,
) -> pl.DataFrame:
    ap = _lookup_idx(i_ids, reg_req["anchor_item_id"].unique().to_numpy())
    ap = ap[ap >= 0]
    ap = ap[i_valid[ap]]
    if len(ap) == 0:
        return EMPTY_RANK_DF
    excl = {qi: np.array([qi], dtype=np.int32) for qi in ap.tolist()}
    qa, ci, rk = _topk_batch(q_mat, i_mat, ap, i_ids, k=K_RAW, exclude_map=excl)
    if len(qa) == 0:
        return EMPTY_RANK_DF
    cand_a = (
        pl.DataFrame(
            {
                "anchor_item_id": pl.Series(i_ids[qa]).cast(pl.Int32),
                "item_id": pl.Series(ci).cast(pl.Int32),
                "_r": rk,
            }
        )
        .join(active_ids, on="item_id", how="semi")
    )
    if cand_a.is_empty():
        return EMPTY_RANK_DF
    df = reg_req.select(
        pl.col("req_idx").cast(pl.UInt32),
        "user_id",
        pl.col("anchor_item_id").cast(pl.Int32),
    ).join(cand_a, on="anchor_item_id", how="inner")
    if not msg_ui.is_empty():
        df = df.join(msg_ui, on=["user_id", "item_id"], how="anti")
    return df.select("req_idx", "item_id", "_r")


def _process_region_als_s1(
        reg_req: pl.DataFrame,
        reg_hist: pl.DataFrame,
        active_reg: pl.DataFrame,
        base_u2u: pl.DataFrame,
        cutoff_us: int,
        u2u_schema: dict[str, pl.DataType],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    base_pairs = base_u2u.select(
        pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)
    )
    if len(reg_hist) < 20 or base_u2u.is_empty():
        return base_u2u.sort(["req_idx", "item_id"]), _empty_als_v2(
            base_pairs.sort(["req_idx", "item_id"])
        )

    decay_7d = -0.69314718 / (7.0 * 24.0)
    decay_1d = -0.69314718 / 24.0
    t_96h = cutoff_us - 96 * US_IN_HOUR
    f64 = lambda v: pl.lit(v, dtype=pl.Float64)

    ev_w = (
        pl.when(pl.col("event_code") == 2)
        .then(5.0)
        .when(pl.col("event_code") == 1)
        .then(3.0)
        .otherwise(1.0)
    )
    hist_w = reg_hist.with_columns(
        ((pl.lit(cutoff_us, dtype=pl.Int64) - pl.col("event_time_offset_us")).cast(pl.Float64) / float(
            US_IN_HOUR)).alias("age_h"),
        ev_w.cast(pl.Float64).alias("ev_w"),
    )
    reg_users = reg_req.select("user_id").unique()
    active_ids = active_reg.select(pl.col("item_id").cast(pl.Int32))
    msg_ui = (
        reg_hist.filter(pl.col("event_code") == 2)
        .join(reg_users, on="user_id", how="semi")
        .select("user_id", pl.col("item_id").cast(pl.Int32))
        .unique()
    )

    ui_base = (
        hist_w.with_columns((pl.col("ev_w") * (pl.col("age_h") * decay_7d).exp()).alias("ew"))
        .group_by(["user_id", "item_id"])
        .agg(
            pl.col("ew").sum().log1p().alias("w_ui"),
            pl.col("event_time_offset_us").max().alias("last_ts"),
            pl.col("event_code").max().alias("max_ev"),
        )
    )
    fit_base = _fit_bm25_als(
        ui_base.select("user_id", "item_id", "w_ui"),
        factors=48,
        iterations=12,
        reg=0.10,
        alpha=15.0,
        seed=RANDOM_SEED,
    )

    ui_rec = None
    fit_rec = None
    rec_hist = hist_w.filter(pl.col("event_time_offset_us") > t_96h)
    if len(rec_hist) >= 20:
        ui_rec = (
            rec_hist.with_columns((pl.col("ev_w") * (pl.col("age_h") * decay_1d).exp()).alias("ew"))
            .group_by(["user_id", "item_id"])
            .agg(
                pl.col("ew").sum().log1p().alias("w_ui"),
                pl.col("event_time_offset_us").max().alias("last_ts"),
            )
        )
        fit_rec = _fit_bm25_als(
            ui_rec.select("user_id", "item_id", "w_ui"),
            factors=32,
            iterations=10,
            reg=0.12,
            alpha=15.0,
            seed=RANDOM_SEED + 17,
        )

    # 1. Retrieve global top-60 per head & pick up to HEAD_CAPS[h] new candidates per req
    raw_heads: dict[str, pl.DataFrame] = {}
    if fit_base is not None:
        u_ids, i_ids, u_fac, i_fac, u_norm, i_norm, _, _, u_valid, i_valid = fit_base
        raw_heads["base_u2i_dot"] = _raw_u2i_head(reg_req, active_ids, u_ids, i_ids, u_fac, i_fac, u_valid, msg_ui)
        raw_heads["base_i2i_cos"] = _raw_i2i_head(reg_req, active_ids, i_ids, i_norm, i_norm, i_valid, msg_ui)
    if fit_rec is not None:
        ru_ids, ri_ids, ru_fac, ri_fac, ru_norm, ri_norm, _, _, ru_valid, ri_valid = fit_rec
        raw_heads["rec_u2i_cos"] = _raw_u2i_head(reg_req, active_ids, ru_ids, ri_ids, ru_norm, ri_norm, ru_valid,
                                                 msg_ui)
        raw_heads["rec_u2i_dot"] = _raw_u2i_head(reg_req, active_ids, ru_ids, ri_ids, ru_fac, ri_fac, ru_valid, msg_ui)
        raw_heads["rec_i2i_cos"] = _raw_i2i_head(reg_req, active_ids, ri_ids, ri_norm, ri_norm, ri_valid, msg_ui)

    new_parts: list[pl.DataFrame] = []
    for hname, hdf in raw_heads.items():
        if hdf.is_empty():
            continue
        cap = HEAD_CAPS[hname]
        picked = (
            hdf.join(base_pairs, on=["req_idx", "item_id"], how="anti")
            .sort(["req_idx", "_r"])
            .group_by("req_idx", maintain_order=True)
            .head(cap)
            .select("req_idx", "item_id")
        )
        if not picked.is_empty():
            new_parts.append(picked)

    if new_parts:
        new_pairs = pl.concat(new_parts, how="vertical").unique(subset=["req_idx", "item_id"])
        req_u_meta = base_u2u.group_by("req_idx").agg(
            pl.col("u_max_twin_sim").first(),
            pl.col("u_rec_max_twin_sim").first(),
        )
        item_loc = active_reg.select(pl.col("item_id").cast(pl.Int32), "location_id")
        new_u2u = (
            new_pairs.join(
                reg_req.select(pl.col("req_idx").cast(pl.UInt32), "anchor_location_id"),
                on="req_idx",
                how="left",
            )
            .join(item_loc, on="item_id", how="left")
            .join(req_u_meta, on="req_idx", how="left")
            .with_columns(
                (pl.col("anchor_location_id") == pl.col("location_id")).fill_null(False).cast(pl.Int8).alias(
                    "same_loc"),
                pl.lit(0, dtype=pl.Int8).alias("is_new_u2u"),
                pl.col("u_max_twin_sim").fill_null(pl.lit(0.0, dtype=pl.Float32)),
                pl.col("u_rec_max_twin_sim").fill_null(pl.lit(0.0, dtype=pl.Float32)),
            )
        )
        have_cols = set(new_u2u.columns)
        new_u2u = new_u2u.select(
            [
                pl.col(c).cast(dt) if c in have_cols else pl.lit(0, dtype=dt).alias(c)
                for c, dt in u2u_schema.items()
            ]
        )
        full_u2u = pl.concat([base_u2u.select(list(u2u_schema.keys())), new_u2u], how="vertical").sort(
            ["req_idx", "item_id"]
        )
        full_pairs = pl.concat(
            [
                base_pairs.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("is_new_als")),
                new_pairs.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("is_new_als")),
            ],
            how="vertical",
        ).sort(["req_idx", "item_id"])
    else:
        full_u2u = base_u2u.select(list(u2u_schema.keys())).sort(["req_idx", "item_id"])
        full_pairs = base_pairs.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("is_new_als")).sort(
            ["req_idx", "item_id"]
        )

    # 2. Score all pairs (existing + new ALS) with BM25-ALS factors & global head ranks
    n = len(full_pairs)
    pairs_meta = full_pairs.select("req_idx", "item_id").join(
        reg_req.select(pl.col("req_idx").cast(pl.UInt32), "user_id", "anchor_item_id"),
        on="req_idx",
        how="left",
        maintain_order="left",
    )
    pair_u = pairs_meta["user_id"].to_numpy()
    pair_a = pairs_meta["anchor_item_id"].to_numpy()
    pair_i = pairs_meta["item_id"].to_numpy()

    zeros = lambda: np.zeros(n, dtype=np.float32)
    cols: dict[str, np.ndarray] = {
        "als_u_dot": zeros(),
        "als_u_cos": zeros(),
        "als_anc_dot": zeros(),
        "als_anc_cos": zeros(),
        "als_u5_noself_cos": zeros(),
        "als_hi_noself_cos": zeros(),
        "als_u_norm": zeros(),
        "als_i_norm": zeros(),
        "als_anc_i_norm_ratio": zeros(),
        "als_rec_u_dot": zeros(),
        "als_rec_u_cos": zeros(),
        "als_rec_anc_cos": zeros(),
        "als_rec_u5_noself_cos": zeros(),
    }

    if fit_base is not None:
        u_ids, i_ids, u_fac, i_fac, u_norm, i_norm, u_norms, i_norms, u_valid, i_valid = fit_base
        u_ui = ui_base.join(reg_users, on="user_id", how="semi")
        u5_seed = (
            u_ui.sort(["user_id", "last_ts", "item_id"], descending=[False, True, False])
            .group_by("user_id", maintain_order=True)
            .head(5)
            .with_columns((f64(1.0) / (pl.int_range(pl.len()).over("user_id") + 1).cast(pl.Float64)).alias("w"))
            .select("user_id", "item_id", "w")
        )
        hi_seed = (
            u_ui.filter(pl.col("max_ev") >= 1)
            .sort(["user_id", "last_ts", "item_id"], descending=[False, True, False])
            .group_by("user_id", maintain_order=True)
            .head(15)
            .with_columns(
                (
                        pl.when(pl.col("max_ev") == 2).then(f64(2.0)).otherwise(f64(1.0))
                        / (f64(1.0) + (pl.lit(cutoff_us, dtype=pl.Int64) - pl.col("last_ts")).cast(pl.Float64) / f64(
                    24.0 * float(US_IN_HOUR)))
                ).alias("w")
            )
            .select("user_id", "item_id", "w")
        )
        pu = _lookup_idx(u_ids, pair_u)
        pa = _lookup_idx(i_ids, pair_a)
        pi = _lookup_idx(i_ids, pair_i)
        cols["als_u_dot"] = _chunked_dot(u_fac, i_fac, pu, pi)
        cols["als_u_cos"] = _chunked_dot(u_norm, i_norm, pu, pi, u_valid, i_valid)
        cols["als_anc_dot"] = _chunked_dot(i_fac, i_fac, pa, pi)
        cols["als_anc_cos"] = _chunked_dot(i_norm, i_norm, pa, pi, i_valid, i_valid)
        cols["als_u5_noself_cos"] = _compute_noself_centroid_cos(u5_seed, pair_u, pair_i, pi, i_ids, i_norm, i_valid)
        cols["als_hi_noself_cos"] = _compute_noself_centroid_cos(hi_seed, pair_u, pair_i, pi, i_ids, i_norm, i_valid)
        u_ok = pu >= 0
        i_ok = pi >= 0
        cols["als_u_norm"][u_ok] = u_norms[pu[u_ok]]
        cols["als_i_norm"][i_ok] = i_norms[pi[i_ok]]
        both_ai = (pa >= 0) & i_ok
        both_ai[both_ai] &= i_valid[pa[both_ai]]
        cols["als_anc_i_norm_ratio"][both_ai] = np.clip(
            i_norms[pi[both_ai]] / i_norms[pa[both_ai]], 0.0, 100.0
        ).astype(np.float32)

    if fit_rec is not None and ui_rec is not None:
        ru_ids, ri_ids, ru_fac, ri_fac, ru_norm, ri_norm, _, _, ru_valid, ri_valid = fit_rec
        rpu = _lookup_idx(ru_ids, pair_u)
        rpa = _lookup_idx(ri_ids, pair_a)
        rpi = _lookup_idx(ri_ids, pair_i)
        u5_rec_seed = (
            ui_rec.join(reg_users, on="user_id", how="semi")
            .sort(["user_id", "last_ts", "item_id"], descending=[False, True, False])
            .group_by("user_id", maintain_order=True)
            .head(5)
            .with_columns((f64(1.0) / (pl.int_range(pl.len()).over("user_id") + 1).cast(pl.Float64)).alias("w"))
            .select("user_id", "item_id", "w")
        )
        cols["als_rec_u_dot"] = _chunked_dot(ru_fac, ri_fac, rpu, rpi)
        cols["als_rec_u_cos"] = _chunked_dot(ru_norm, ri_norm, rpu, rpi, ru_valid, ri_valid)
        cols["als_rec_anc_cos"] = _chunked_dot(ri_norm, ri_norm, rpa, rpi, ri_valid, ri_valid)
        cols["als_rec_u5_noself_cos"] = _compute_noself_centroid_cos(
            u5_rec_seed, pair_u, pair_i, rpi, ri_ids, ri_norm, ri_valid
        )

    df_out = full_pairs
    for hname in HEAD_NAMES:
        rcol = f"r_als_{hname}"
        hdf = raw_heads.get(hname)
        if hdf is not None and not hdf.is_empty():
            df_out = df_out.join(
                hdf.rename({"_r": rcol}), on=["req_idx", "item_id"], how="left", maintain_order="left"
            ).with_columns(pl.col(rcol).cast(pl.Float64).fill_null(f64(999.0)))
        else:
            df_out = df_out.with_columns(f64(999.0).alias(rcol))

    hit_exprs = [pl.when(pl.col(f"r_als_{h}") < f64(999.0)).then(f64(1.0)).otherwise(f64(0.0)) for h in HEAD_NAMES]
    rrf_exprs = [
        pl.when(pl.col(f"r_als_{h}") < f64(999.0))
        .then(f64(1.0) / (f64(20.0) + pl.col(f"r_als_{h}")))
        .otherwise(f64(0.0))
        for h in HEAD_NAMES
    ]

    df_out = (
        df_out.with_columns(
            pl.sum_horizontal(hit_exprs).alias("als_n_heads"),
            pl.sum_horizontal(rrf_exprs).alias("als_rrf_s1"),
            *[pl.Series(k, v).cast(pl.Float64) for k, v in cols.items()],
        )
        .with_columns(
            (pl.col("als_u5_noself_cos") - pl.col("als_u_cos")).alias("als_u5_minus_u_cos"),
            _z_expr("als_u_dot"),
            _diff_max_expr("als_u_dot"),
            _z_expr("als_u_cos"),
            _diff_max_expr("als_u_cos"),
            _z_expr("als_anc_cos"),
            _diff_max_expr("als_anc_cos"),
            _z_expr("als_u5_noself_cos"),
            _z_expr("als_rec_u_dot"),
            _z_expr("als_rec_u_cos"),
            _diff_max_expr("als_rec_u_cos"),
        )
        .select(
            pl.col("req_idx").cast(pl.UInt32),
            pl.col("item_id").cast(pl.Int32),
            *[pl.col(c).fill_null(0.0).fill_nan(0.0).cast(pl.Float32) for c in ALS_V2_COLS],
        )
    )
    return full_u2u, df_out


def build_als_s1_for_split(
        tag: str,
        requests_df: pl.DataFrame,
        cutoff_us: int,
        force: bool = False,
        max_mcs: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    pool_out = ARTIFACTS_DIR / f"{tag}_u2u_{POOL_V2_VERSION}.parquet"
    als_out = ARTIFACTS_DIR / f"{tag}_als_{ALS_V2_VERSION}.parquet"
    if max_mcs is None and pool_out.exists() and als_out.exists() and not force:
        print(f"Using cached {pool_out.name} & {als_out.name}")
        return pl.read_parquet(pool_out, columns=["req_idx", "item_id"]), pl.read_parquet(als_out)

    base_path = ARTIFACTS_DIR / f"{tag}_u2u_{U2U_VERSION}.parquet"
    assert base_path.exists(), f"Missing base pool: {base_path}"

    t0 = time.time()
    active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)
    base_df = pl.read_parquet(base_path).with_columns(
        pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)
    )
    u2u_schema = dict(base_df.schema)
    n_base = len(base_df)

    req_meta = requests_df.select(pl.col("req_idx").cast(pl.UInt32), "user_id",
                                  pl.col("anchor_item_id").cast(pl.Int32)).join(
        active_cat.select(
            pl.col("item_id").cast(pl.Int32).alias("anchor_item_id"),
            "microcat_id",
            "region_id",
            pl.col("location_id").alias("anchor_location_id"),
        ),
        on="anchor_item_id",
        how="left",
    )
    req_by_mc = req_meta.partition_by(["microcat_id"], as_dict=True)
    cat_by_mc = active_cat.partition_by(["microcat_id"], as_dict=True)
    base_by_mc = base_df.join(req_meta.select("req_idx", "microcat_id", "region_id"), on="req_idx",
                              how="left").partition_by(
        ["microcat_id"], as_dict=True
    )
    del base_df
    gc.collect()

    mc_list = sorted(k[0] for k in req_by_mc.keys())
    if max_mcs is not None:
        mc_list = mc_list[:max_mcs]

    u2u_parts: list[pl.DataFrame] = []
    als_parts: list[pl.DataFrame] = []
    empty_base = pl.DataFrame(schema={**u2u_schema, "region_id": pl.Int32})

    for idx, mc_id in enumerate(mc_list, start=1):
        req_mc = req_by_mc[(mc_id,)]
        cat_mc = cat_by_mc[(mc_id,)]
        needed_regs = req_mc.select("region_id").unique()

        shard_path = HISTORY_BY_MC_DIR / f"mc_{mc_id}.parquet"
        if shard_path.exists():
            mc_hist = (
                pl.scan_parquet(shard_path)
                .filter(pl.col("event_time_offset_us") <= cutoff_us)
                .join(needed_regs.lazy(), on="region_id", how="semi")
                .collect()
            )
            hist_by_reg = mc_hist.partition_by(["region_id"], as_dict=True)
            del mc_hist
        else:
            hist_by_reg = {}

        cat_by_reg = cat_mc.join(needed_regs, on="region_id", how="semi").partition_by(["region_id"], as_dict=True)
        req_by_reg = req_mc.partition_by(["region_id"], as_dict=True)
        b_mc = base_by_mc.pop((mc_id,), empty_base)
        base_by_reg = b_mc.partition_by(["region_id"], as_dict=True)
        del b_mc

        for (reg_id,), reg_req in sorted(req_by_reg.items(), key=lambda x: x[0][0]):
            reg_hist = hist_by_reg.get((reg_id,), pl.DataFrame(schema=EMPTY_REG_SCHEMA))
            reg_base = base_by_reg.get((reg_id,), empty_base).select(list(u2u_schema.keys()))
            fu, fa = _process_region_als_s1(reg_req, reg_hist, cat_by_reg[(reg_id,)], reg_base, cutoff_us, u2u_schema)
            u2u_parts.append(fu)
            als_parts.append(fa)

        del hist_by_reg, cat_by_reg, req_by_reg, base_by_reg
        if idx % 5 == 0 or idx == len(mc_list):
            gc.collect()
            print(f"  [als_s1 {tag}] microcats {idx}/{len(mc_list)} done ({time.time() - t0:.1f}s)")

    out_u2u = pl.concat(u2u_parts, how="vertical").sort(["req_idx", "item_id"])
    out_als = pl.concat(als_parts, how="vertical").sort(["req_idx", "item_id"])
    del u2u_parts, als_parts
    gc.collect()

    assert len(out_u2u) == len(out_als), f"Row mismatch: {len(out_u2u)} vs {len(out_als)}"
    if max_mcs is None:
        assert len(out_u2u) >= n_base, f"Expanded pool shrank: {len(out_u2u)} < {n_base}"
        out_u2u.write_parquet(pool_out)
        out_als.write_parquet(als_out)
        n_req = len(requests_df)
        avg_tot = len(out_u2u) / max(1, n_req)
        avg_new = (len(out_u2u) - n_base) / max(1, n_req)
        print(
            f"Saved {pool_out.name} ({pool_out.stat().st_size / 1e6:.0f} MB) & {als_out.name} ({als_out.stat().st_size / 1e6:.0f} MB): "
            f"{len(out_u2u):,} rows ({avg_tot:.1f}/req, +{avg_new:.1f} new ALS/req) in {time.time() - t0:.1f}s"
        )
    else:
        n_new = int((out_als["is_new_als"] > 0.5).sum())
        print(
            f"[SMOKE] {tag}: {len(out_u2u):,} rows (+{n_new:,} new ALS) across {len(mc_list)} microcats in {time.time() - t0:.1f}s")
    return out_u2u, out_als


def _check_smoke(u2u_df: pl.DataFrame, als_df: pl.DataFrame) -> None:
    ref_schema = dict(pl.scan_parquet(ARTIFACTS_DIR / f"val_u2u_{U2U_VERSION}.parquet").collect_schema())
    assert dict(u2u_df.schema) == ref_schema, f"Schema mismatch: {u2u_df.schema} vs {ref_schema}"
    assert u2u_df.select(["req_idx", "item_id"]).is_unique().all(), "Duplicate (req_idx, item_id) found!"
    for c in ALS_V2_COLS:
        s = als_df[c]
        assert s.null_count() == 0, f"Nulls in {c}"
        assert not s.is_nan().any(), f"NaNs in {c}"
        assert not s.is_infinite().any(), f"Infs in {c}"
    new_share = float(als_df["is_new_als"].mean()) * 100.0
    print(f"Smoke checks passed (exact u2u schema, 0 dupes, 0 nulls/NaNs/infs, new_als={new_share:.1f}%).")


def _eval_val(pool_v2: pl.DataFrame, val_req: pl.DataFrame, val_tgt: pl.DataFrame) -> None:
    base_v1 = pl.read_parquet(ARTIFACTS_DIR / f"val_u2u_{U2U_VERSION}.parquet",
                              columns=["req_idx", "item_id"]).with_columns(
        pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)
    )
    p2 = pool_v2.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
    vr = val_req.with_columns(pl.col("req_idx").cast(pl.UInt32), pl.col("anchor_item_id").cast(pl.Int32))
    vt = val_tgt.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
    cat = pl.read_parquet(ACTIVE_CATALOG_PATH, columns=["item_id", "microcat_id", "region_id"]).with_columns(
        pl.col("item_id").cast(pl.Int32)
    )
    vr_dedup = (
        vr.join(cat, left_on="anchor_item_id", right_on="item_id", how="left")
        .sort(["user_id", "microcat_id", "region_id", "anchor_view_offset_us", "req_idx"])
        .group_by(["user_id", "microcat_id", "region_id"], maintain_order=True)
        .tail(1)
        .sort("req_idx")
    )
    warm_items = (
        pl.scan_parquet(HISTORY_PATH)
        .filter(pl.col("event_time_offset_us") <= VAL_CUTOFF_US)
        .select(pl.col("item_id").cast(pl.Int32))
        .unique()
        .collect()
    )

    def _rec(pool_df: pl.DataFrame, req_df: pl.DataFrame, tgt_df: pl.DataFrame) -> tuple[float, float]:
        hits = (
            pool_df.join(tgt_df, on=["req_idx", "item_id"], how="semi")
            .with_columns((pl.int_range(pl.len()).over("req_idx") + 1).cast(pl.UInt16).alias("rank"))
        )
        m = evaluate_predictions(hits, tgt_df, req_df, k_ndcg=10, k_recalls=(500,), warm_items=warm_items)
        return float(m["Recall@500"]), float(m["Recall@500_warm_only"])

    r1, rw1 = _rec(base_v1, vr, vt)
    r2, rw2 = _rec(p2, vr, vt)
    d_ids = vr_dedup.select("req_idx")
    vt_d = vt.join(d_ids, on="req_idx", how="semi")
    dr1, drw1 = _rec(base_v1.join(d_ids, on="req_idx", how="semi"), vr_dedup, vt_d)
    dr2, drw2 = _rec(p2.join(d_ids, on="req_idx", how="semi"), vr_dedup, vt_d)
    print("\n=== POOL RECALL GAIN: v2+U2U -> v2+U2U+BM25-ALS ===")
    print(
        f"  FULL VAL  (n={len(vr):,})     | Recall: {r1:.5f} -> {r2:.5f} ({r2 - r1:+.5f}) | warm: {rw1:.5f} -> {rw2:.5f} ({rw2 - rw1:+.5f})")
    print(
        f"  DEDUP VAL (n={len(vr_dedup):,}) [KEY] | Recall: {dr1:.5f} -> {dr2:.5f} ({dr2 - dr1:+.5f}) | warm: {drw1:.5f} -> {drw2:.5f} ({drw2 - drw1:+.5f})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="val", help="Comma-separated tags or 'all11'")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    val_req, val_tgt = load_or_create_val_split()
    if args.smoke:
        u2u_s, als_s = build_als_s1_for_split("val", val_req, VAL_CUTOFF_US, force=True, max_mcs=2)
        _check_smoke(u2u_s, als_s)
        return

    tags = (
        ["val", "test"] + [f"train_m{abs(h)}" for h in CUTOFF_HOURS_11D]
        if args.splits == "all11"
        else [t.strip() for t in args.splits.split(",") if t.strip()]
    )
    for tag in tags:
        if tag == "val":
            p2, _ = build_als_s1_for_split("val", val_req, VAL_CUTOFF_US, force=args.force)
            if args.eval:
                _eval_val(p2, val_req, val_tgt)
        elif tag == "test":
            test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
            build_als_s1_for_split("test", test_req, TEST_CUTOFF_US, force=args.force)
        elif tag.startswith("train_m"):
            hours = -int(tag.replace("train_m", ""))
            req_df = pl.read_parquet(ARTIFACTS_DIR / f"{tag}_requests.parquet")
            build_als_s1_for_split(tag, req_df, hours * US_IN_HOUR, force=args.force)
        else:
            raise ValueError(f"Unknown split tag: {tag}")


if __name__ == "__main__":
    main()


def _build_msg_exclude(
        msg_ui: pl.DataFrame, u_ids: np.ndarray, i_ids: np.ndarray, q_u_indices: np.ndarray
) -> dict[int, np.ndarray]:
    if msg_ui.is_empty() or len(q_u_indices) == 0:
        return {}
    up = _lookup_idx(u_ids, msg_ui["user_id"].to_numpy())
    ip = _lookup_idx(i_ids, msg_ui["item_id"].to_numpy())
    m = (up >= 0) & (ip >= 0) & np.isin(up, q_u_indices)
    if not np.any(m):
        return {}
    up_m, ip_m = up[m], ip[m]
    order = np.argsort(up_m)
    up_s, ip_s = up_m[order], ip_m[order]
    uniq_u, splits = np.unique(up_s, return_index=True)
    return dict(zip(uniq_u.tolist(), np.split(ip_s, splits[1:])))


def _topk_batch(
        q_mat: np.ndarray,
        i_mat: np.ndarray,
        q_indices: np.ndarray,
        i_ids: np.ndarray,
        k: int,
        exclude_map: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_q = len(q_indices)
    n_items = i_mat.shape[0]
    if n_q == 0 or n_items == 0 or k <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)

    k_eff = min(k, n_items)
    batch_size = max(16, min(256, 25_000_000 // max(1, n_items)))
    i_t = np.ascontiguousarray(i_mat.T, dtype=np.float32)

    out_q, out_i, out_r = [], [], []
    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        qb = q_indices[s:e]
        scores = q_mat[qb] @ i_t
        if exclude_map:
            for row_j, qi in enumerate(qb.tolist()):
                ex = exclude_map.get(qi)
                if ex is not None:
                    scores[row_j, ex] = -np.inf
        if k_eff < n_items:
            part_idx = np.argpartition(-scores, k_eff - 1, axis=1)[:, :k_eff]
            part_sc = np.take_along_axis(scores, part_idx, axis=1)
            order = np.argsort(-part_sc, axis=1)
            top_idx = np.take_along_axis(part_idx, order, axis=1)
            top_sc = np.take_along_axis(part_sc, order, axis=1)
        else:
            top_idx = np.argsort(-scores, axis=1)
            top_sc = np.take_along_axis(scores, top_idx, axis=1)

        valid = np.isfinite(top_sc) & (top_sc > 0.0)
        rows, cols = np.nonzero(valid)
        if len(rows) > 0:
            out_q.append(qb[rows].astype(np.int32))
            out_i.append(i_ids[top_idx[rows, cols]].astype(np.int32))
            out_r.append((cols + 1).astype(np.int16))

    if not out_q:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int16)
    return np.concatenate(out_q), np.concatenate(out_i), np.concatenate(out_r)
