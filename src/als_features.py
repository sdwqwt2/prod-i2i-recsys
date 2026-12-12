from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time
import numpy as np
import polars as pl
from implicit.als import AlternatingLeastSquares
from scipy import sparse

from src.config import (
    ACTIVE_CATALOG_PATH,
    ARTIFACTS_DIR,
    HISTORY_BY_MC_DIR,
    RANDOM_SEED,
    REQUESTS_PATH,
    TEST_CUTOFF_US,
    US_IN_HOUR,
    VAL_CUTOFF_US,
)
from src.generators import EMPTY_REG_SCHEMA, _top_k_with_rank
from src.metrics import evaluate_predictions
from src.u2u import U2U_VERSION
from src.validation import load_or_create_val_split

ALS_VERSION = "v1"
TRAIN_CUTOFF_HOURS_7D = (-48, -72, -96, -120, -144, -168, -192)

ALS_COLS = [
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
    # Within-request normalizations on full candidate pool
    "als_u_dot_z",
    "als_u_dot_diff_max",
    "als_u_cos_z",
    "als_u_cos_diff_max",
    "als_anc_cos_z",
    "als_anc_cos_diff_max",
    "als_u5_noself_cos_z",
    "als_rec_u_dot_z",
]


def _empty_out(base_pairs: pl.DataFrame) -> pl.DataFrame:
    return base_pairs.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        *[pl.lit(0.0, dtype=pl.Float32).alias(c) for c in ALS_COLS],
    )


def _lookup_idx(sorted_ids: np.ndarray, query_vals: np.ndarray) -> np.ndarray:
    if len(sorted_ids) == 0 or len(query_vals) == 0:
        return np.full(len(query_vals), -1, dtype=np.int32)
    pos = np.searchsorted(sorted_ids, query_vals)
    clipped = np.minimum(pos, len(sorted_ids) - 1)
    ok = (pos < len(sorted_ids)) & (sorted_ids[clipped] == query_vals)
    return np.where(ok, pos, -1).astype(np.int32)


def _chunked_dot(
        mat_a: np.ndarray,
        mat_b: np.ndarray,
        idx_a: np.ndarray,
        idx_b: np.ndarray,
        valid_a: np.ndarray | None = None,
        valid_b: np.ndarray | None = None,
        chunk_size: int = 250_000,
) -> np.ndarray:
    n = len(idx_a)
    out = np.zeros(n, dtype=np.float32)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        ia = idx_a[s:e]
        ib = idx_b[s:e]
        m = (ia >= 0) & (ib >= 0)
        if valid_a is not None:
            m[m] &= valid_a[ia[m]]
        if valid_b is not None:
            m[m] &= valid_b[ib[m]]
        if not np.any(m):
            continue
        buf = np.zeros(e - s, dtype=np.float32)
        buf[m] = np.einsum("ij,ij->i", mat_a[ia[m]], mat_b[ib[m]], optimize=False)
        out[s:e] = buf
    return out


def _fit_bm25_als(
        ui_df: pl.DataFrame,
        factors: int,
        iterations: int,
        reg: float = 0.10,
        alpha: float = 15.0,
        k1: float = 1.2,
        b: float = 0.75,
        max_user_items: int = 500,
        seed: int = RANDOM_SEED,
) -> tuple[
         np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fits BM25-weighted ALS on unique (user_id, item_id, w_ui) pairs inside a bucket."""
    df = ui_df.with_columns(pl.len().over("user_id").alias("_uc")).filter(
        (pl.col("_uc") >= 2) & (pl.col("_uc") <= max_user_items)
    )
    if df.is_empty():
        return None
    df = df.with_columns(pl.len().over("item_id").alias("_ic")).filter(pl.col("_ic") >= 2)
    if len(df) < 20:
        return None

    u_raw = df["user_id"].to_numpy()
    i_raw = df["item_id"].to_numpy()
    w_vals = df["w_ui"].to_numpy().astype(np.float64)

    u_ids = np.unique(u_raw)
    i_ids = np.unique(i_raw)
    n_users = len(u_ids)
    n_items = len(i_ids)
    eff_factors = min(factors, n_users - 1, n_items - 1)
    if eff_factors < 4:
        return None

    u_pos = np.searchsorted(u_ids, u_raw)
    i_pos = np.searchsorted(i_ids, i_raw)

    df_i = np.bincount(i_pos, minlength=n_items).astype(np.float64)
    idf = np.log((n_users - df_i + 0.5) / (df_i + 0.5) + 1.0)
    doc_len = np.bincount(u_pos, weights=w_vals, minlength=n_users).astype(np.float64)
    avg_dl = float(np.mean(doc_len)) + 1e-9
    bm25 = idf[i_pos] * (w_vals * (k1 + 1.0)) / (w_vals + k1 * (1.0 - b + b * doc_len[u_pos] / avg_dl))
    conf = (alpha * bm25).astype(np.float32)

    mat = sparse.csr_matrix((conf, (u_pos, i_pos)), shape=(n_users, n_items), dtype=np.float32)
    model = AlternatingLeastSquares(
        factors=eff_factors,
        regularization=reg,
        iterations=iterations,
        random_state=seed,
        num_threads=0,
    )
    model.fit(mat, show_progress=False)

    u_fac = np.ascontiguousarray(np.nan_to_num(model.user_factors, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    i_fac = np.ascontiguousarray(np.nan_to_num(model.item_factors, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    assert u_fac.shape[0] == n_users and i_fac.shape[0] == n_items, "Unexpected ALS factor orientation"

    u_norms = np.linalg.norm(u_fac, axis=1).astype(np.float32)
    i_norms = np.linalg.norm(i_fac, axis=1).astype(np.float32)
    u_valid = u_norms > 1e-8
    i_valid = i_norms > 1e-8

    u_norm = np.zeros_like(u_fac, dtype=np.float32)
    i_norm = np.zeros_like(i_fac, dtype=np.float32)
    u_norm[u_valid] = u_fac[u_valid] / u_norms[u_valid, None]
    i_norm[i_valid] = i_fac[i_valid] / i_norms[i_valid, None]

    return u_ids, i_ids, u_fac, i_fac, u_norm, i_norm, u_norms, i_norms, u_valid, i_valid


def _compute_noself_centroid_cos(
        seed_df: pl.DataFrame,
        pair_u_ids: np.ndarray,
        pair_i_ids: np.ndarray,
        pair_i_idx: np.ndarray,
        i_ids: np.ndarray,
        i_norm: np.ndarray,
        i_valid: np.ndarray,
        chunk_size: int = 250_000,
) -> np.ndarray:
    """Cosine to weighted user seed centroid with exact leave-one-out removal of the candidate item."""
    n = len(pair_u_ids)
    out = np.zeros(n, dtype=np.float32)
    if seed_df.is_empty() or n == 0:
        return out

    su_raw = seed_df["user_id"].to_numpy()
    si_raw = seed_df["item_id"].to_numpy()
    sw_raw = seed_df["w"].to_numpy().astype(np.float64)
    si_idx = _lookup_idx(i_ids, si_raw)
    keep = (si_idx >= 0) & (sw_raw > 0.0)
    keep[keep] &= i_valid[si_idx[keep]]
    if not np.any(keep):
        return out

    filt_u = su_raw[keep]
    filt_i = si_raw[keep]
    filt_w = sw_raw[keep]
    filt_idx = si_idx[keep]

    su_ids = np.unique(filt_u)
    su_pos = np.searchsorted(su_ids, filt_u)
    s_mat = np.zeros((len(su_ids), i_norm.shape[1]), dtype=np.float64)
    np.add.at(s_mat, su_pos, filt_w[:, None] * i_norm[filt_idx].astype(np.float64))
    s_norm2 = np.einsum("ij,ij->i", s_mat, s_mat, optimize=False)

    p_u_idx = _lookup_idx(su_ids, pair_u_ids)
    filt_tbl = pl.DataFrame({"user_id": filt_u, "item_id": filt_i, "w": filt_w})
    w_self = (
        pl.DataFrame({"user_id": pair_u_ids, "item_id": pair_i_ids})
        .join(filt_tbl, on=["user_id", "item_id"], how="left", maintain_order="left")["w"]
        .fill_null(0.0)
        .to_numpy()
        .astype(np.float64)
    )

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        pu = p_u_idx[s:e]
        pi = pair_i_idx[s:e]
        m = (pu >= 0) & (pi >= 0)
        m[m] &= i_valid[pi[m]]
        if not np.any(m):
            continue
        pu_m = pu[m]
        pi_m = pi[m]
        ws_m = w_self[s:e][m]
        raw_dot = np.einsum("ij,ij->i", s_mat[pu_m], i_norm[pi_m].astype(np.float64), optimize=False)
        adj_dot = raw_dot - ws_m
        adj_n2 = s_norm2[pu_m] - 2.0 * ws_m * raw_dot + ws_m * ws_m
        good = adj_n2 > 1e-6
        vals = np.zeros(len(pu_m), dtype=np.float32)
        vals[good] = np.clip(adj_dot[good] / np.sqrt(adj_n2[good]), -1.0, 1.0).astype(np.float32)
        buf = np.zeros(e - s, dtype=np.float32)
        buf[m] = vals
        out[s:e] = buf
    return out


def _z_expr(col: str) -> pl.Expr:
    c = pl.col(col)
    sd = c.std().over("req_idx").fill_null(0.0).fill_nan(0.0)
    return ((c - c.mean().over("req_idx")) / (sd + 1e-6)).alias(f"{col}_z")


def _diff_max_expr(col: str) -> pl.Expr:
    c = pl.col(col)
    return (c - c.max().over("req_idx")).alias(f"{col}_diff_max")


def _process_region_als(
        reg_req: pl.DataFrame,
        reg_hist: pl.DataFrame,
        base_reg: pl.DataFrame,
        cutoff_us: int,
        base_factors: int = 48,
        base_iters: int = 12,
        rec_factors: int = 32,
        rec_iters: int = 10,
) -> pl.DataFrame:
    base_pairs = base_reg.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
    if len(reg_hist) < 20 or base_pairs.is_empty():
        return _empty_out(base_pairs)

    n = len(base_pairs)
    pairs = base_pairs.join(
        reg_req.select("req_idx", "user_id", "anchor_item_id"),
        on="req_idx",
        how="left",
        maintain_order="left",
    )
    pair_u = pairs["user_id"].to_numpy()
    pair_a = pairs["anchor_item_id"].to_numpy()
    pair_i = pairs["item_id"].to_numpy()
    reg_users = reg_req.select("user_id").unique()

    decay_7d = -0.69314718 / (7.0 * 24.0)
    decay_1d = -0.69314718 / 24.0
    t_96h = cutoff_us - 96 * US_IN_HOUR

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

    ui_base = (
        hist_w.with_columns((pl.col("ev_w") * (pl.col("age_h") * decay_7d).exp()).alias("ew"))
        .group_by(["user_id", "item_id"])
        .agg(
            pl.col("ew").sum().log1p().alias("w_ui"),
            pl.col("event_time_offset_us").max().alias("last_ts"),
            pl.col("event_code").max().alias("max_ev"),
        )
    )

    u_ui = ui_base.join(reg_users, on="user_id", how="semi")
    u5_seed = (
        u_ui.sort(["user_id", "last_ts", "item_id"], descending=[False, True, False])
        .group_by("user_id", maintain_order=True)
        .head(5)
        .with_columns((1.0 / (pl.int_range(pl.len()).over("user_id") + 1).cast(pl.Float64)).alias("w"))
        .select("user_id", "item_id", "w")
    )
    hi_seed = (
        u_ui.filter(pl.col("max_ev") >= 1)
        .sort(["user_id", "last_ts", "item_id"], descending=[False, True, False])
        .group_by("user_id", maintain_order=True)
        .head(15)
        .with_columns(
            (
                    pl.when(pl.col("max_ev") == 2).then(2.0).otherwise(1.0)
                    / (1.0 + (pl.lit(cutoff_us, dtype=pl.Int64) - pl.col("last_ts")).cast(pl.Float64) / (
                        24.0 * float(US_IN_HOUR)))
            ).alias("w")
        )
        .select("user_id", "item_id", "w")
    )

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

    fit_base = _fit_bm25_als(
        ui_base.select("user_id", "item_id", "w_ui"),
        factors=base_factors,
        iterations=base_iters,
        reg=0.10,
        alpha=15.0,
        seed=RANDOM_SEED,
    )
    if fit_base is not None:
        u_ids, i_ids, u_fac, i_fac, u_norm, i_norm, u_norms, i_norms, u_valid, i_valid = fit_base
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
            factors=rec_factors,
            iterations=rec_iters,
            reg=0.12,
            alpha=15.0,
            seed=RANDOM_SEED + 17,
        )
        if fit_rec is not None:
            ru_ids, ri_ids, ru_fac, ri_fac, ru_norm, ri_norm, _, _, ru_valid, ri_valid = fit_rec
            rpu = _lookup_idx(ru_ids, pair_u)
            rpa = _lookup_idx(ri_ids, pair_a)
            rpi = _lookup_idx(ri_ids, pair_i)

            u5_rec_seed = (
                ui_rec.join(reg_users, on="user_id", how="semi")
                .sort(["user_id", "last_ts", "item_id"], descending=[False, True, False])
                .group_by("user_id", maintain_order=True)
                .head(5)
                .with_columns((1.0 / (pl.int_range(pl.len()).over("user_id") + 1).cast(pl.Float64)).alias("w"))
                .select("user_id", "item_id", "w")
            )
            cols["als_rec_u_dot"] = _chunked_dot(ru_fac, ri_fac, rpu, rpi)
            cols["als_rec_u_cos"] = _chunked_dot(ru_norm, ri_norm, rpu, rpi, ru_valid, ri_valid)
            cols["als_rec_anc_cos"] = _chunked_dot(ri_norm, ri_norm, rpa, rpi, ri_valid, ri_valid)
            cols["als_rec_u5_noself_cos"] = _compute_noself_centroid_cos(
                u5_rec_seed, pair_u, pair_i, rpi, ri_ids, ri_norm, ri_valid
            )

    df_out = base_pairs.with_columns([pl.Series(k, v).cast(pl.Float64) for k, v in cols.items()]).with_columns(
        (pl.col("als_u5_noself_cos") - pl.col("als_u_cos")).alias("als_u5_minus_u_cos"),
        _z_expr("als_u_dot"),
        _diff_max_expr("als_u_dot"),
        _z_expr("als_u_cos"),
        _diff_max_expr("als_u_cos"),
        _z_expr("als_anc_cos"),
        _diff_max_expr("als_anc_cos"),
        _z_expr("als_u5_noself_cos"),
        _z_expr("als_rec_u_dot"),
    )
    return df_out.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        *[pl.col(c).fill_null(0.0).fill_nan(0.0).cast(pl.Float32) for c in ALS_COLS],
    )


def build_als_for_split(
        tag: str,
        requests_df: pl.DataFrame,
        cutoff_us: int,
        force: bool = False,
        max_mcs: int | None = None,
) -> pl.DataFrame:
    out_path = ARTIFACTS_DIR / f"{tag}_als_{ALS_VERSION}.parquet"
    if max_mcs is None and out_path.exists() and not force:
        print(f"Using cached {out_path.name}")
        return pl.read_parquet(out_path)

    pool_path = ARTIFACTS_DIR / f"{tag}_u2u_{U2U_VERSION}.parquet"
    assert pool_path.exists(), f"Missing candidate pool: {pool_path}"

    t0 = time.time()
    active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)
    pool_df = pl.read_parquet(pool_path, columns=["req_idx", "item_id"])

    req_meta = requests_df.select(pl.col("req_idx").cast(pl.UInt32), "user_id", "anchor_item_id").join(
        active_cat.select(pl.col("item_id").alias("anchor_item_id"), "microcat_id", "region_id"),
        on="anchor_item_id",
        how="left",
    )

    pool_by_mc = pool_df.join(req_meta.select("req_idx", "microcat_id", "region_id"), on="req_idx",
                              how="left").partition_by(
        ["microcat_id"], as_dict=True
    )
    req_by_mc = req_meta.partition_by(["microcat_id"], as_dict=True)
    mc_list = sorted(k[0] for k in req_by_mc.keys())
    if max_mcs is not None:
        mc_list = mc_list[:max_mcs]

    parts: list[pl.DataFrame] = []
    for idx, mc_id in enumerate(mc_list, start=1):
        req_mc = req_by_mc[(mc_id,)]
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
        else:
            hist_by_reg = {}

        req_by_reg = req_mc.partition_by(["region_id"], as_dict=True)
        base_by_reg = pool_by_mc[(mc_id,)].partition_by(["region_id"], as_dict=True)

        for (reg_id,), reg_req in sorted(req_by_reg.items(), key=lambda x: x[0][0]):
            reg_hist = hist_by_reg.get((reg_id,), pl.DataFrame(schema=EMPTY_REG_SCHEMA))
            parts.append(_process_region_als(reg_req, reg_hist, base_by_reg[(reg_id,)], cutoff_us))

        if idx % 5 == 0 or idx == len(mc_list):
            print(f"  [als {tag}] microcats {idx}/{len(mc_list)} done ({time.time() - t0:.1f}s)")

    out = pl.concat(parts, how="vertical").sort(["req_idx", "item_id"])
    if max_mcs is None:
        assert len(out) == len(pool_df), f"Row mismatch for {tag}: {len(out)} vs {len(pool_df)}"
        out.write_parquet(out_path)
        size_mb = out_path.stat().st_size / 1e6
        print(
            f"Saved {out_path.name}: {len(out):,} rows, {len(ALS_COLS)} feats ({size_mb:.1f} MB) in {time.time() - t0:.1f}s")
    else:
        print(f"[SMOKE] {tag}: {len(out):,} rows across {len(mc_list)} microcats in {time.time() - t0:.1f}s")
    return out


def _check_smoke(df: pl.DataFrame) -> None:
    for c in ALS_COLS:
        s = df[c]
        assert s.null_count() == 0, f"Nulls in {c}"
        assert not s.is_nan().any(), f"NaNs in {c}"
        assert not s.is_infinite().any(), f"Infs in {c}"
    print("Smoke checks passed (0 nulls/NaNs/infs). Non-zero rates:")
    for c in (
            "als_u_dot",
            "als_u_cos",
            "als_anc_cos",
            "als_u5_noself_cos",
            "als_hi_noself_cos",
            "als_rec_u_dot",
            "als_rec_anc_cos",
    ):
        nz = float((df[c] != 0.0).mean()) * 100.0
        print(f"  {c:<22} | non-zero={nz:5.1f}% | mean={float(df[c].mean()):.5f}")


def _eval_val(val_als: pl.DataFrame, val_req: pl.DataFrame, val_tgt: pl.DataFrame) -> None:
    print("\n=== SOLO BM25-ALS SIGNALS (on val pool) ===")
    for col in (
            "als_u_dot",
            "als_u_cos",
            "als_anc_cos",
            "als_u5_noself_cos",
            "als_hi_noself_cos",
            "als_rec_u_dot",
            "als_rec_u_cos",
            "als_rec_anc_cos",
            "als_rec_u5_noself_cos",
    ):
        sub = val_als.filter(pl.col(col) > 0.0).select("req_idx", "item_id", col)
        ranked = _top_k_with_rank(sub, ["req_idx"], col, "rank", 100)
        m = evaluate_predictions(ranked.select("req_idx", "item_id", "rank"), val_tgt, val_req, k_ndcg=10,
                                 k_recalls=(10, 100))
        print(
            f"  {col:<22} | NDCG@10={m['NDCG@10']:.5f} | user_macro={m['NDCG@10_user_macro']:.5f} | "
            f"R@10={m['Recall@10']:.5f} | R@100={m['Recall@100']:.5f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="val", help="Comma-separated tags (val,test,train_m48,...) or 'all'")
    parser.add_argument("--smoke", action="store_true", help="Run on first 2 microcategories of val without saving")
    parser.add_argument("--eval", action="store_true", help="Evaluate solo signal strength on val")
    parser.add_argument("--force", action="store_true", help="Overwrite cached parquet files")
    args = parser.parse_args()

    val_req, val_tgt = load_or_create_val_split()
    if args.smoke:
        df = build_als_for_split("val", val_req, VAL_CUTOFF_US, force=True, max_mcs=2)
        _check_smoke(df)
        return

    if args.splits == "all":
        tags = ["val", "test"] + [f"train_m{abs(h)}" for h in TRAIN_CUTOFF_HOURS_7D]
    else:
        tags = [t.strip() for t in args.splits.split(",") if t.strip()]

    for tag in tags:
        if tag == "val":
            val_als = build_als_for_split("val", val_req, VAL_CUTOFF_US, force=args.force)
            if args.eval:
                _eval_val(val_als, val_req, val_tgt)
        elif tag == "test":
            test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
            build_als_for_split("test", test_req, TEST_CUTOFF_US, force=args.force)
        elif tag.startswith("train_m"):
            hours = -int(tag.replace("train_m", ""))
            req_df = pl.read_parquet(ARTIFACTS_DIR / f"{tag}_requests.parquet")
            build_als_for_split(tag, req_df, hours * US_IN_HOUR, force=args.force)
        else:
            raise ValueError(f"Unknown split tag: {tag}")


if __name__ == "__main__":
    main()
