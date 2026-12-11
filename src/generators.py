import time
import numpy as np
import polars as pl
from scipy import sparse

from src.config import (
    ACTIVE_CATALOG_PATH,
    ARTIFACTS_DIR,
    HISTORY_BY_MC_DIR,
    HISTORY_PATH,
    US_IN_HOUR,
    VAL_CUTOFF_US,
)
from src.metrics import evaluate_generator_ablation, evaluate_predictions
from src.prepare import prepare_data
from src.validation import load_or_create_val_split

CAND_VERSION = "v2"
DEFAULT_TOP_K_FINAL = 180

SOURCE_NAMES = [
    "funnel",
    "i2i_knn",
    "i2i_knn_rec",
    "i2i_knn_int",
    "i2i_covis",
    "i2i_act",
    "u2i_knn",
    "u2i_knn_short",
    "u2i_knn_high",
    "u2i_knn_rec",
    "u2i_knn_int",
    "u2i_covis",
    "u2i_act",
    "pop_loc24",
    "pop_new24",
    "pop_loc72",
    "pop_reg24",
    "fallback",
]

AUX_COLS = [
    "u2i_knn_max",
    "u2i_knn_n_seeds",
    "u2i_rec_n_seeds",
    "i2i_co_users",
    "u2i_co_users_max",
    "u2i_co_n_seeds",
]

RRF_PARAMS: dict[str, tuple[float, float]] = {
    "funnel": (6.0, 5.0),
    "u2i_knn": (3.2, 10.0),
    "u2i_knn_int": (3.0, 10.0),
    "u2i_knn_rec": (2.8, 10.0),
    "u2i_knn_short": (2.6, 10.0),
    "u2i_knn_high": (2.6, 10.0),
    "u2i_act": (2.2, 10.0),
    "u2i_covis": (1.8, 10.0),
    "i2i_knn": (2.1, 10.0),
    "i2i_knn_int": (2.0, 10.0),
    "i2i_knn_rec": (1.9, 10.0),
    "i2i_act": (1.6, 10.0),
    "i2i_covis": (1.4, 10.0),
    "pop_loc24": (1.2, 15.0),
    "pop_new24": (1.2, 15.0),
    "pop_loc72": (0.8, 20.0),
    "pop_reg24": (0.4, 25.0),
    "fallback": (0.05, 50.0),
}

EMPTY_REG_SCHEMA = {
    "user_id": pl.Int32,
    "item_id": pl.Int32,
    "event_code": pl.Int8,
    "event_time_offset_us": pl.Int64,
    "region_id": pl.Int32,
    "location_id": pl.Int32,
}


def _empty_src(name: str) -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "req_idx": pl.UInt32,
            "item_id": pl.Int32,
            f"s_{name}": pl.Float32,
            f"r_{name}": pl.UInt16,
        }
    )


def _format_src(df: pl.DataFrame, name: str) -> pl.DataFrame:
    if df.is_empty():
        return _empty_src(name)
    return df.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        pl.col(f"s_{name}").cast(pl.Float32),
        pl.col(f"r_{name}").cast(pl.UInt16),
    )


def _top_k_with_rank(
        df: pl.DataFrame,
        group_cols: list[str],
        score_col: str,
        rank_col: str,
        top_k: int,
        item_col: str = "item_id",
) -> pl.DataFrame:
    if df.is_empty():
        return df.with_columns(pl.lit(0, dtype=pl.UInt16).alias(rank_col))
    return (
        df.sort(
            group_cols + [score_col, item_col],
            descending=[False] * len(group_cols) + [True, False],
        )
        .group_by(group_cols, maintain_order=True)
        .head(top_k)
        .with_columns(
            (pl.int_range(pl.len()).over(group_cols) + 1).cast(pl.UInt16).alias(rank_col)
        )
    )


def _extract_topk_from_csr(
        mat: sparse.csr_matrix,
        seed_ids: np.ndarray,
        cand_ids: np.ndarray,
        top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data

    out_seeds: list[np.ndarray] = []
    out_cands: list[np.ndarray] = []
    out_scores: list[np.ndarray] = []

    for row_i in range(mat.shape[0]):
        start = indptr[row_i]
        end = indptr[row_i + 1]
        if start == end:
            continue

        row_cids = cand_ids[indices[start:end]]
        row_vals = data[start:end]
        s_id = seed_ids[row_i]

        mask = (row_cids != s_id) & (row_vals > 0.0)
        if not np.any(mask):
            continue
        row_cids = row_cids[mask]
        row_vals = row_vals[mask]

        if len(row_vals) > top_k:
            part_idx = np.argpartition(row_vals, -top_k)[-top_k:]
            row_cids = row_cids[part_idx]
            row_vals = row_vals[part_idx]

        order = np.lexsort((row_cids, -row_vals))
        out_seeds.append(np.full(len(order), s_id, dtype=np.int32))
        out_cands.append(row_cids[order].astype(np.int32, copy=False))
        out_scores.append(row_vals[order].astype(np.float32, copy=False))

    if not out_seeds:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
        )
    return np.concatenate(out_seeds), np.concatenate(out_cands), np.concatenate(out_scores)


def _run_sparse_knn(
        df_sub: pl.DataFrame,
        seed_df: pl.DataFrame,
        active_ids_df: pl.DataFrame,
        seed_col: str,
        cand_col: str,
        out_col: str,
        top_k: int = 100,
        alpha: float = 0.5,
        beta_u: float = 0.75,
        beta_i: float = 0.35,
        batch_size: int = 512,
) -> pl.DataFrame:
    """Асимметричный RP3beta ItemKNN внутри одного бакета (microcat_id, region_id)."""
    empty = pl.DataFrame(schema={"seed_item": pl.Int32, "item_id": pl.Int32, out_col: pl.Float32})
    if df_sub.is_empty():
        return empty

    user_deg = df_sub.group_by("user_id").agg(pl.col(cand_col).sum().alias("u_deg"))
    seed_deg = df_sub.group_by("item_id").agg(pl.col(seed_col).sum().alias("s_deg"))
    cand_deg = df_sub.group_by("item_id").agg(pl.col(cand_col).sum().alias("c_deg"))

    seed_rows = df_sub.join(seed_df, on="item_id", how="semi")
    if seed_rows.is_empty():
        return empty

    seed_users = seed_rows.select("user_id").unique()
    cand_rows = df_sub.join(seed_users, on="user_id", how="semi").join(active_ids_df, on="item_id", how="semi")
    if cand_rows.is_empty():
        return empty

    common_users = cand_rows.select("user_id").unique()
    seed_rows = (
        seed_rows.join(common_users, on="user_id", how="semi")
        .join(seed_deg, on="item_id", how="left")
    )
    cand_rows = cand_rows.join(user_deg, on="user_id", how="left")

    u_ids = common_users["user_id"].sort().to_numpy()
    s_ids = seed_rows["item_id"].unique().sort().to_numpy()
    c_ids = cand_rows["item_id"].unique().sort().to_numpy()

    s_u = np.searchsorted(u_ids, seed_rows["user_id"].to_numpy())
    s_c = np.searchsorted(s_ids, seed_rows["item_id"].to_numpy())
    s_w = (seed_rows[seed_col].to_numpy() / np.power(seed_rows["s_deg"].to_numpy() + 2.0, alpha)).astype(np.float32)

    c_u = np.searchsorted(u_ids, cand_rows["user_id"].to_numpy())
    c_c = np.searchsorted(c_ids, cand_rows["item_id"].to_numpy())
    c_w = (cand_rows[cand_col].to_numpy() / np.power(cand_rows["u_deg"].to_numpy() + 1.0, beta_u)).astype(np.float32)

    x_seed = sparse.csc_matrix((s_w, (s_u, s_c)), shape=(len(u_ids), len(s_ids)), dtype=np.float32)
    x_cand = sparse.csr_matrix((c_w, (c_u, c_c)), shape=(len(u_ids), len(c_ids)), dtype=np.float32)

    cand_deg_df = pl.DataFrame({"item_id": c_ids}).join(cand_deg, on="item_id", how="left").sort("item_id")
    cand_norm = np.power(cand_deg_df["c_deg"].to_numpy() + 5.0, -beta_i).astype(np.float32)

    all_s: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    all_v: list[np.ndarray] = []

    for start in range(0, len(s_ids), batch_size):
        end = min(start + batch_size, len(s_ids))
        sim = x_seed[:, start:end].T.dot(x_cand).tocsr()
        if sim.nnz == 0:
            continue
        sim.data *= cand_norm[sim.indices]
        bs, bc, bv = _extract_topk_from_csr(sim, s_ids[start:end], c_ids, top_k)
        if len(bs) > 0:
            all_s.append(bs)
            all_c.append(bc)
            all_v.append(bv)

    if not all_s:
        return empty
    return pl.DataFrame(
        {
            "seed_item": np.concatenate(all_s),
            "item_id": np.concatenate(all_c),
            out_col: np.concatenate(all_v),
        }
    )


def _compute_bucket_covis(
        ui_df: pl.DataFrame,
        seed_df: pl.DataFrame,
        active_ids_df: pl.DataFrame,
        cutoff_us: int,
        top_k: int = 80,
        window_hours: float = 6.0,
        half_life_days: float = 7.0,
        max_user_items: int = 250,
        user_chunk_size: int = 10_000,
) -> pl.DataFrame:
    """Сессионный co-visitation (окно +-window_hours) с подсчётом числа уникальных пользователей co_cnt."""
    empty = pl.DataFrame(
        schema={
            "seed_item": pl.Int32,
            "item_id": pl.Int32,
            "covis_sym": pl.Float32,
            "covis_act": pl.Float32,
            "co_cnt": pl.Float32,
        }
    )
    df = ui_df.filter((pl.col("u_cnt") >= 2) & (pl.col("u_cnt") <= max_user_items))
    if df.is_empty():
        return empty

    seed_ev = df.join(seed_df, on="item_id", how="semi").select(
        "user_id",
        pl.col("item_id").alias("seed_item"),
        pl.col("last_ts").alias("ts_s"),
        "u_cnt",
    )
    if seed_ev.is_empty():
        return empty

    seed_users = seed_ev.select("user_id").unique()
    cand_ev = (
        df.join(seed_users, on="user_id", how="semi")
        .join(active_ids_df, on="item_id", how="semi")
        .select(
            "user_id",
            "item_id",
            pl.col("last_ts").alias("ts_c"),
            pl.col("max_ev").alias("max_ev_c"),
        )
    )
    if cand_ev.is_empty():
        return empty

    window_us = int(window_hours * US_IN_HOUR)
    decay_coeff = -0.69314718 / (half_life_days * 24.0)

    def _agg_chunk(s_chunk: pl.DataFrame, c_chunk: pl.DataFrame) -> pl.DataFrame:
        pairs = s_chunk.join(c_chunk, on="user_id", how="inner").filter(
            (pl.col("seed_item") != pl.col("item_id"))
            & ((pl.col("ts_c") - pl.col("ts_s")).abs() <= window_us)
        )
        if pairs.is_empty():
            return pl.DataFrame(
                schema={
                    "seed_item": pl.Int32,
                    "item_id": pl.Int32,
                    "w_sym": pl.Float32,
                    "w_act": pl.Float32,
                    "co_cnt": pl.Float32,
                }
            )
        dt_h = (pl.col("ts_c") - pl.col("ts_s")).abs().cast(pl.Float32) / US_IN_HOUR
        prox_w = 1.0 / (1.0 + dt_h / 0.5)
        max_ts = pl.max_horizontal("ts_s", "ts_c")
        rec_w = (((cutoff_us - max_ts).cast(pl.Float32) / US_IN_HOUR) * decay_coeff).exp()
        user_w = 1.0 / pl.col("u_cnt").cast(pl.Float32).sqrt()
        base_w = prox_w * rec_w * user_w

        cand_ev_w = (
            pl.when(pl.col("max_ev_c") == 2).then(10.0)
            .when(pl.col("max_ev_c") == 1).then(4.0)
            .otherwise(1.0)
        )
        dir_w = pl.when(pl.col("ts_c") >= pl.col("ts_s")).then(1.3).otherwise(0.7)

        return (
            pairs.with_columns(
                base_w.cast(pl.Float32).alias("bw"),
                (base_w * cand_ev_w * dir_w).cast(pl.Float32).alias("aw"),
            )
            .group_by(["seed_item", "item_id"])
            .agg(
                pl.col("bw").sum().alias("w_sym"),
                pl.col("aw").sum().alias("w_act"),
                pl.len().cast(pl.Float32).alias("co_cnt"),
            )
        )

    n_users = len(seed_users)
    if n_users <= user_chunk_size:
        agg = _agg_chunk(seed_ev, cand_ev)
    else:
        chunks: list[pl.DataFrame] = []
        for start in range(0, n_users, user_chunk_size):
            u_batch = seed_users.slice(start, user_chunk_size)
            c_res = _agg_chunk(
                seed_ev.join(u_batch, on="user_id", how="semi"),
                cand_ev.join(u_batch, on="user_id", how="semi"),
            )
            if not c_res.is_empty():
                chunks.append(c_res)
        if not chunks:
            return empty
        agg = pl.concat(chunks).group_by(["seed_item", "item_id"]).agg(
            pl.col("w_sym").sum(),
            pl.col("w_act").sum(),
            pl.col("co_cnt").sum(),
        )

    if agg.is_empty():
        return empty

    i_cnt = df.group_by("item_id").agg(pl.len().cast(pl.Float32).alias("i_cnt"))
    agg = (
        agg.join(i_cnt.rename({"item_id": "seed_item", "i_cnt": "cnt_s"}), on="seed_item", how="left")
        .join(i_cnt.rename({"i_cnt": "cnt_c"}), on="item_id", how="left")
        .with_columns(
            (pl.col("w_sym") / ((pl.col("cnt_s") + 3.0) * (pl.col("cnt_c") + 5.0)).pow(0.25))
            .cast(pl.Float32)
            .alias("covis_sym"),
            (pl.col("w_act") / (pl.col("cnt_s") + 3.0).pow(0.25))
            .cast(pl.Float32)
            .alias("covis_act"),
        )
        .select("seed_item", "item_id", "covis_sym", "covis_act", "co_cnt")
    )

    top_sym = _top_k_with_rank(agg, ["seed_item"], "covis_sym", "_rs", top_k).select("seed_item", "item_id")
    top_act = _top_k_with_rank(agg, ["seed_item"], "covis_act", "_ra", top_k).select("seed_item", "item_id")
    keep_pairs = pl.concat([top_sym, top_act]).unique()
    return agg.join(keep_pairs, on=["seed_item", "item_id"], how="semi")


def _build_pop(
        reg_df: pl.DataFrame,
        active_reg: pl.DataFrame,
        cutoff_us: int,
        window_hours: int,
        half_life_hours: float,
        score_name: str,
) -> pl.DataFrame:
    start_us = cutoff_us - window_hours * US_IN_HOUR
    decay = -0.69314718 / half_life_hours
    sub = reg_df.filter(pl.col("event_time_offset_us") > start_us)
    if sub.is_empty():
        return pl.DataFrame(schema={"item_id": pl.Int32, "location_id": pl.Int32, score_name: pl.Float32})
    ev_w = (
        pl.when(pl.col("event_code") == 2).then(5.0)
        .when(pl.col("event_code") == 1).then(3.0)
        .otherwise(1.0)
    )
    return (
        sub.with_columns(
            (ev_w * (((cutoff_us - pl.col("event_time_offset_us")) / US_IN_HOUR) * decay).exp())
            .cast(pl.Float32)
            .alias("w")
        )
        .group_by("item_id")
        .agg(pl.col("w").sum().cast(pl.Float32).alias(score_name))
        .join(active_reg.select("item_id", "location_id"), on="item_id", how="inner")
    )


def _expand_i2i_to_requests(
        i2i_tbl: pl.DataFrame,
        reg_req: pl.DataFrame,
        blocked_reg: pl.DataFrame,
        score_col: str,
        name: str,
        top_k: int,
) -> pl.DataFrame:
    if i2i_tbl.is_empty():
        return _empty_src(name)
    raw = (
        reg_req.select("req_idx", "user_id", "anchor_item_id")
        .join(i2i_tbl.select("seed_item", "item_id", score_col), left_on="anchor_item_id", right_on="seed_item",
              how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(blocked_reg, on=["user_id", "item_id"], how="anti")
        .select("req_idx", "item_id", pl.col(score_col).alias(f"s_{name}"))
    )
    return _format_src(_top_k_with_rank(raw, ["req_idx"], f"s_{name}", f"r_{name}", top_k), name)


def _expand_u2i_to_requests(
        user_scores_df: pl.DataFrame,
        req_reg: pl.DataFrame,
        score_col: str,
        name: str,
        top_k: int,
) -> pl.DataFrame:
    if user_scores_df.is_empty():
        return _empty_src(name)
    pos_df = user_scores_df.filter(pl.col(score_col) > 0.0)
    if pos_df.is_empty():
        return _empty_src(name)
    top_u = _top_k_with_rank(pos_df, ["user_id"], score_col, "_ru", top_k + 1).select(
        "user_id", "item_id", pl.col(score_col).alias(f"s_{name}")
    )
    expanded = (
        req_reg.select("req_idx", "user_id", "anchor_item_id")
        .join(top_u, on="user_id", how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select("req_idx", "item_id", f"s_{name}")
    )
    ranked = _top_k_with_rank(expanded, ["req_idx"], f"s_{name}", f"r_{name}", top_k)
    return _format_src(ranked, name)


def _expand_pop_to_requests(
        pop_df: pl.DataFrame,
        req_reg: pl.DataFrame,
        req_join_cols: list[str],
        pop_join_cols: list[str],
        score_col: str,
        name: str,
        top_k: int,
        blocked_reg: pl.DataFrame,
) -> pl.DataFrame:
    if pop_df.is_empty():
        return _empty_src(name)
    if pop_join_cols:
        needed_keys = req_reg.select(req_join_cols).unique()
        if req_join_cols != pop_join_cols:
            needed_keys = needed_keys.rename(dict(zip(req_join_cols, pop_join_cols)))
        filtered = pop_df.join(needed_keys, on=pop_join_cols, how="semi")
        if filtered.is_empty():
            return _empty_src(name)
        top_p = _top_k_with_rank(filtered, pop_join_cols, score_col, "_rp", top_k + 15)
        expanded = req_reg.select(["req_idx", "user_id", "anchor_item_id"] + req_join_cols).join(
            top_p.select(pop_join_cols + ["item_id", pl.col(score_col).alias(f"s_{name}")]),
            left_on=req_join_cols,
            right_on=pop_join_cols,
            how="inner",
        )
    else:
        top_p = (
            pop_df.sort([score_col, "item_id"], descending=[True, False])
            .head(top_k + 15)
            .select("item_id", pl.col(score_col).alias(f"s_{name}"))
        )
        expanded = req_reg.select("req_idx", "user_id", "anchor_item_id").join(top_p, how="cross")

    if expanded.is_empty():
        return _empty_src(name)

    expanded = (
        expanded.filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(blocked_reg, on=["user_id", "item_id"], how="anti")
        .select("req_idx", "item_id", f"s_{name}")
    )
    ranked = _top_k_with_rank(expanded, ["req_idx"], f"s_{name}", f"r_{name}", top_k)
    return _format_src(ranked, name)


def _process_region(
        reg_req: pl.DataFrame,
        reg_hist: pl.DataFrame,
        active_reg: pl.DataFrame,
        blocked_reg: pl.DataFrame,
        cutoff_us: int,
        top_k_final: int,
        n_user_seeds_knn: int,
        n_user_seeds_cov: int,
        k_funnel: int,
        k_i2i: int,
        k_u2i: int,
        k_pop_loc24: int,
        k_pop_new24: int,
        k_pop_loc72: int,
        k_pop_reg24: int,
        k_fallback: int,
) -> pl.DataFrame:
    reg_users_df = reg_req.select("user_id").unique()
    active_ids_df = active_reg.select("item_id")

    sources: dict[str, pl.DataFrame] = {name: _empty_src(name) for name in SOURCE_NAMES}
    aux_u2i_knn = pl.DataFrame(
        schema={"user_id": pl.Int32, "item_id": pl.Int32, "u2i_knn_max": pl.Float32, "u2i_knn_n_seeds": pl.Float32})
    aux_u2i_rec = pl.DataFrame(schema={"user_id": pl.Int32, "item_id": pl.Int32, "u2i_rec_n_seeds": pl.Float32})
    aux_i2i_cov = pl.DataFrame(schema={"anchor_item_id": pl.Int32, "item_id": pl.Int32, "i2i_co_users": pl.Float32})
    aux_u2i_cov = pl.DataFrame(
        schema={"user_id": pl.Int32, "item_id": pl.Int32, "u2i_co_users_max": pl.Float32, "u2i_co_n_seeds": pl.Float32})

    if not reg_hist.is_empty():
        user_hist_reg = reg_hist.join(reg_users_df, on="user_id", how="semi")
        empty_seeds = pl.DataFrame(schema={"user_id": pl.Int32, "seed_item": pl.Int32, "seed_w": pl.Float32})
        user_seeds_knn = empty_seeds
        user_seeds_short = empty_seeds
        user_seeds_high = empty_seeds
        user_seeds_cov = empty_seeds

        # 1. Личная воронка пользователя и три набора затравок (seeds) для U2I
        if not user_hist_reg.is_empty():
            u_items = (
                user_hist_reg.filter(pl.col("event_code") != 2)
                .group_by(["user_id", "item_id"])
                .agg(
                    (pl.col("event_code") == 1).any().cast(pl.Float32).alias("has_fav"),
                    (pl.col("event_code") == 0).sum().cast(pl.Float32).alias("n_views"),
                    pl.col("event_time_offset_us").max().alias("last_ts"),
                )
                .join(active_reg.select("item_id", "location_id"), on="item_id", how="inner")
                .join(blocked_reg, on=["user_id", "item_id"], how="anti")
            )
            if not u_items.is_empty():
                f_df = (
                    reg_req.select("req_idx", "user_id", "anchor_item_id", "anchor_location_id")
                    .join(u_items, on="user_id", how="inner")
                    .filter(pl.col("item_id") != pl.col("anchor_item_id"))
                    .with_columns(
                        (pl.col("location_id") == pl.col("anchor_location_id")).cast(pl.Float32).alias("same_loc"),
                        ((cutoff_us - pl.col("last_ts")).clip(lower_bound=0).cast(pl.Float32) / US_IN_HOUR).alias(
                            "hours_ago"),
                    )
                    .with_columns(
                        (
                                pl.col("has_fav") * 250.0
                                + pl.col("same_loc") * 120.0
                                + (1.0 / (1.0 + pl.col("hours_ago") / 6.0)) * 80.0
                                + pl.col("n_views").log1p() * 15.0
                                + 1.0
                        ).cast(pl.Float32).alias("s_funnel")
                    )
                    .select("req_idx", "item_id", "s_funnel")
                )
                sources["funnel"] = _format_src(
                    _top_k_with_rank(f_df, ["req_idx"], "s_funnel", "r_funnel", k_funnel),
                    "funnel",
                )

            seeds_base = (
                user_hist_reg.group_by(["user_id", "item_id"])
                .agg(
                    pl.col("event_code").max().alias("max_ev"),
                    pl.col("event_time_offset_us").max().alias("last_ts"),
                )
                .with_columns(
                    pl.when(pl.col("max_ev") == 2).then(4.0)
                    .when(pl.col("max_ev") == 1).then(2.5)
                    .otherwise(1.0)
                    .alias("ev_w"),
                    ((cutoff_us - pl.col("last_ts")).clip(lower_bound=0).cast(pl.Float32) / US_IN_HOUR).alias("age_h"),
                )
                .with_columns((pl.col("ev_w") / (1.0 + pl.col("age_h") / 16.0)).cast(pl.Float32).alias("seed_w"))
            )
            ranked_seeds = _top_k_with_rank(seeds_base, ["user_id"], "seed_w", "_rs", n_user_seeds_knn)
            user_seeds_knn = ranked_seeds.select("user_id", pl.col("item_id").alias("seed_item"), "seed_w")
            user_seeds_cov = (
                ranked_seeds.filter(pl.col("_rs") <= n_user_seeds_cov)
                .select("user_id", pl.col("item_id").alias("seed_item"), "seed_w")
            )

            # Короткий фокус текущей сессии: 3 самых свежих взаимодействия
            user_seeds_short = (
                seeds_base.sort(["user_id", "last_ts", "max_ev", "item_id"], descending=[False, True, True, False])
                .group_by("user_id", maintain_order=True)
                .head(3)
                .with_columns(
                    (1.0 / (1.0 + 0.5 * pl.int_range(pl.len()).over("user_id").cast(pl.Float32)))
                    .cast(pl.Float32)
                    .alias("seed_w")
                )
                .select("user_id", pl.col("item_id").alias("seed_item"), "seed_w")
            )

            # Затравки высокой интенции: только favorite и first_text_message
            high_raw = seeds_base.filter(pl.col("max_ev") >= 1).with_columns(
                (
                        pl.when(pl.col("max_ev") == 2).then(2.0).otherwise(1.0)
                        / (1.0 + pl.col("age_h") / 24.0)
                ).cast(pl.Float32).alias("high_w")
            )
            if not high_raw.is_empty():
                user_seeds_high = _top_k_with_rank(high_raw, ["user_id"], "high_w", "_rh", 10).select(
                    "user_id", pl.col("item_id").alias("seed_item"), pl.col("high_w").alias("seed_w")
                )

        seed_df_knn = pl.concat(
            [
                reg_req.select(pl.col("anchor_item_id").alias("item_id")),
                user_seeds_knn.select(pl.col("seed_item").alias("item_id")),
                user_seeds_short.select(pl.col("seed_item").alias("item_id")),
                user_seeds_high.select(pl.col("seed_item").alias("item_id")),
            ]
        ).unique()

        seed_df_cov = pl.concat(
            [
                reg_req.select(pl.col("anchor_item_id").alias("item_id")),
                user_seeds_cov.select(pl.col("seed_item").alias("item_id")),
            ]
        ).unique()

        # Единая агрегация (user_id, item_id) по бакету для всех трёх графов RP3beta и co-visitation
        decay_7d = -0.69314718 / (7.0 * 24.0)
        decay_1d = -0.69314718 / 24.0
        t_rec = cutoff_us - 4 * 24 * US_IN_HOUR

        age_h_expr = (cutoff_us - pl.col("event_time_offset_us")).cast(pl.Float32) / US_IN_HOUR
        w_base_ev = (
            pl.when(pl.col("event_code") == 2).then(5.0)
            .when(pl.col("event_code") == 1).then(3.0)
            .otherwise(1.0)
        )
        w_int_ev = (
            pl.when(pl.col("event_code") == 2).then(18.0)
            .when(pl.col("event_code") == 1).then(6.0)
            .otherwise(1.0)
        )
        dec7 = (age_h_expr * decay_7d).exp()

        ui_df = (
            reg_hist.with_columns(
                (w_base_ev * dec7).cast(pl.Float32).alias("ew_base"),
                (w_int_ev * dec7).cast(pl.Float32).alias("ew_int"),
                pl.when(pl.col("event_time_offset_us") > t_rec)
                .then((w_base_ev * (age_h_expr * decay_1d).exp()).cast(pl.Float32))
                .otherwise(pl.lit(0.0, dtype=pl.Float32))
                .alias("ew_rec"),
            )
            .group_by(["user_id", "item_id"])
            .agg(
                pl.col("ew_base").sum().log1p().cast(pl.Float32).alias("w_ui"),
                pl.col("ew_int").sum().log1p().cast(pl.Float32).alias("w_int"),
                pl.col("ew_rec").sum().log1p().cast(pl.Float32).alias("w_rec"),
                pl.col("event_time_offset_us").max().alias("last_ts"),
                pl.col("event_code").max().alias("max_ev"),
            )
            .with_columns(pl.len().over("user_id").alias("u_cnt"))
        )
        ui_knn_28d = ui_df.filter((pl.col("u_cnt") >= 2) & (pl.col("u_cnt") <= 450))

        # 2a. Базовый RP3beta (28 дней, half-life 7д)
        knn_base = _run_sparse_knn(
            ui_knn_28d, seed_df_knn, active_ids_df, "w_ui", "w_ui", "s_knn",
            top_k=120, alpha=0.5, beta_u=0.75, beta_i=0.35,
        )
        if not knn_base.is_empty():
            sources["i2i_knn"] = _expand_i2i_to_requests(knn_base, reg_req, blocked_reg, "s_knn", "i2i_knn", k_i2i)
            if not user_seeds_knn.is_empty():
                u2i_all = (
                    user_seeds_knn.join(knn_base, on="seed_item", how="inner")
                    .join(blocked_reg, on=["user_id", "item_id"], how="anti")
                    .group_by(["user_id", "item_id"])
                    .agg(
                        (pl.col("seed_w") * pl.col("s_knn")).sum().cast(pl.Float32).alias("s_u2i_knn"),
                        pl.col("s_knn").max().cast(pl.Float32).alias("u2i_knn_max"),
                        pl.len().cast(pl.Float32).alias("u2i_knn_n_seeds"),
                    )
                )
                sources["u2i_knn"] = _expand_u2i_to_requests(u2i_all, reg_req, "s_u2i_knn", "u2i_knn", k_u2i)
                aux_u2i_knn = u2i_all.select("user_id", "item_id", "u2i_knn_max", "u2i_knn_n_seeds")

            if not user_seeds_short.is_empty():
                u2i_short = (
                    user_seeds_short.join(knn_base, on="seed_item", how="inner")
                    .join(blocked_reg, on=["user_id", "item_id"], how="anti")
                    .group_by(["user_id", "item_id"])
                    .agg((pl.col("seed_w") * pl.col("s_knn")).sum().cast(pl.Float32).alias("s_u2i_knn_short"))
                )
                sources["u2i_knn_short"] = _expand_u2i_to_requests(u2i_short, reg_req, "s_u2i_knn_short",
                                                                   "u2i_knn_short", 80)

            if not user_seeds_high.is_empty():
                u2i_high = (
                    user_seeds_high.join(knn_base, on="seed_item", how="inner")
                    .join(blocked_reg, on=["user_id", "item_id"], how="anti")
                    .group_by(["user_id", "item_id"])
                    .agg((pl.col("seed_w") * pl.col("s_knn")).sum().cast(pl.Float32).alias("s_u2i_knn_high"))
                )
                sources["u2i_knn_high"] = _expand_u2i_to_requests(u2i_high, reg_req, "s_u2i_knn_high", "u2i_knn_high",
                                                                  80)

        # 2b. Intent-weighted RP3beta (усиление переходов в favorite и first_text_message)
        knn_int = _run_sparse_knn(
            ui_knn_28d, seed_df_knn, active_ids_df, "w_ui", "w_int", "s_knn_int",
            top_k=90, alpha=0.5, beta_u=0.75, beta_i=0.25,
        )
        if not knn_int.is_empty():
            sources["i2i_knn_int"] = _expand_i2i_to_requests(knn_int, reg_req, blocked_reg, "s_knn_int", "i2i_knn_int",
                                                             70)
            if not user_seeds_knn.is_empty():
                u2i_int = (
                    user_seeds_knn.join(knn_int, on="seed_item", how="inner")
                    .join(blocked_reg, on=["user_id", "item_id"], how="anti")
                    .group_by(["user_id", "item_id"])
                    .agg((pl.col("seed_w") * pl.col("s_knn_int")).sum().cast(pl.Float32).alias("s_u2i_knn_int"))
                )
                sources["u2i_knn_int"] = _expand_u2i_to_requests(u2i_int, reg_req, "s_u2i_knn_int", "u2i_knn_int", 90)

        # 2c. Свежий RP3beta (последние 4 дня, half-life 24ч)
        ui_knn_rec = (
            ui_df.filter(pl.col("w_rec") > 0.0)
            .with_columns(pl.len().over("user_id").alias("u_cnt_rec"))
            .filter((pl.col("u_cnt_rec") >= 2) & (pl.col("u_cnt_rec") <= 300))
        )
        knn_rec = _run_sparse_knn(
            ui_knn_rec, seed_df_knn, active_ids_df, "w_rec", "w_rec", "s_knn_rec",
            top_k=90, alpha=0.45, beta_u=0.75, beta_i=0.20,
        )
        if not knn_rec.is_empty():
            sources["i2i_knn_rec"] = _expand_i2i_to_requests(knn_rec, reg_req, blocked_reg, "s_knn_rec", "i2i_knn_rec",
                                                             70)
            if not user_seeds_knn.is_empty():
                u2i_rec = (
                    user_seeds_knn.join(knn_rec, on="seed_item", how="inner")
                    .join(blocked_reg, on=["user_id", "item_id"], how="anti")
                    .group_by(["user_id", "item_id"])
                    .agg(
                        (pl.col("seed_w") * pl.col("s_knn_rec")).sum().cast(pl.Float32).alias("s_u2i_knn_rec"),
                        pl.len().cast(pl.Float32).alias("u2i_rec_n_seeds"),
                    )
                )
                sources["u2i_knn_rec"] = _expand_u2i_to_requests(u2i_rec, reg_req, "s_u2i_knn_rec", "u2i_knn_rec", 90)
                aux_u2i_rec = u2i_rec.select("user_id", "item_id", "u2i_rec_n_seeds")

        # 3. Сессионный co-visitation (окно +-6ч) + счётчик уникальных со-посетителей
        cov_tbl = _compute_bucket_covis(ui_df, seed_df_cov, active_ids_df, cutoff_us=cutoff_us, top_k=80)
        if not cov_tbl.is_empty():
            aux_i2i_cov = cov_tbl.select(
                pl.col("seed_item").alias("anchor_item_id"),
                "item_id",
                pl.col("co_cnt").alias("i2i_co_users"),
            )
            sources["i2i_covis"] = _expand_i2i_to_requests(cov_tbl, reg_req, blocked_reg, "covis_sym", "i2i_covis", 60)
            sources["i2i_act"] = _expand_i2i_to_requests(cov_tbl, reg_req, blocked_reg, "covis_act", "i2i_act", 60)

            if not user_seeds_cov.is_empty():
                u2i_cov = (
                    user_seeds_cov.join(cov_tbl, on="seed_item", how="inner")
                    .join(blocked_reg, on=["user_id", "item_id"], how="anti")
                    .group_by(["user_id", "item_id"])
                    .agg(
                        (pl.col("seed_w") * pl.col("covis_sym")).sum().cast(pl.Float32).alias("s_u2i_covis"),
                        (pl.col("seed_w") * pl.col("covis_act")).sum().cast(pl.Float32).alias("s_u2i_act"),
                        pl.col("co_cnt").max().cast(pl.Float32).alias("u2i_co_users_max"),
                        pl.len().cast(pl.Float32).alias("u2i_co_n_seeds"),
                    )
                )
                sources["u2i_covis"] = _expand_u2i_to_requests(u2i_cov, reg_req, "s_u2i_covis", "u2i_covis", 75)
                sources["u2i_act"] = _expand_u2i_to_requests(u2i_cov, reg_req, "s_u2i_act", "u2i_act", 75)
                aux_u2i_cov = u2i_cov.select("user_id", "item_id", "u2i_co_users_max", "u2i_co_n_seeds")

        # 4. Свежая популярность и новинки последних 24ч
        pop24 = _build_pop(reg_hist, active_reg, cutoff_us, window_hours=24, half_life_hours=6.0, score_name="p24")
        pop72 = _build_pop(reg_hist, active_reg, cutoff_us, window_hours=72, half_life_hours=18.0, score_name="p72")

        new_items_24h = (
            reg_hist.group_by("item_id")
            .agg(pl.col("event_time_offset_us").min().alias("first_ts"))
            .filter(pl.col("first_ts") > cutoff_us - 24 * US_IN_HOUR)
            .select("item_id")
        )
        pop_new24 = pop24.join(new_items_24h, on="item_id", how="semi").rename({"p24": "pn24"})

        sources["pop_loc24"] = _expand_pop_to_requests(
            pop24, reg_req, ["anchor_location_id"], ["location_id"], "p24", "pop_loc24", k_pop_loc24, blocked_reg
        )
        sources["pop_new24"] = _expand_pop_to_requests(
            pop_new24, reg_req, ["anchor_location_id"], ["location_id"], "pn24", "pop_new24", k_pop_new24, blocked_reg
        )
        sources["pop_loc72"] = _expand_pop_to_requests(
            pop72, reg_req, ["anchor_location_id"], ["location_id"], "p72", "pop_loc72", k_pop_loc72, blocked_reg
        )
        sources["pop_reg24"] = _expand_pop_to_requests(
            pop24, reg_req, [], [], "p24", "pop_reg24", k_pop_reg24, blocked_reg
        )

    # 5. Резервная добивка из активного каталога
    fb_df = (
        active_reg.select("item_id")
        .sort("item_id")
        .head(k_fallback + 15)
        .with_columns((100.0 - pl.int_range(pl.len()).cast(pl.Float32)).alias("fb_score"))
    )
    sources["fallback"] = _expand_pop_to_requests(
        fb_df, reg_req, [], [], "fb_score", "fallback", k_fallback, blocked_reg
    )

    agg_exprs: list[pl.Expr] = []
    for name in SOURCE_NAMES:
        agg_exprs.append(pl.col(f"s_{name}").max().fill_null(0.0).cast(pl.Float32).alias(f"s_{name}"))
        agg_exprs.append(pl.col(f"r_{name}").min().fill_null(999).cast(pl.UInt16).alias(f"r_{name}"))

    merged = pl.concat(list(sources.values()), how="diagonal").group_by(["req_idx", "item_id"]).agg(agg_exprs)

    rrf_terms = [
        pl.when(pl.col(f"r_{name}") < 999)
        .then(pl.lit(w, dtype=pl.Float32) / (pl.lit(k_val, dtype=pl.Float32) + pl.col(f"r_{name}").cast(pl.Float32)))
        .otherwise(pl.lit(0.0, dtype=pl.Float32))
        for name, (w, k_val) in RRF_PARAMS.items()
    ]
    n_sources_expr = pl.sum_horizontal([(pl.col(f"r_{name}") < 999).cast(pl.UInt8) for name in SOURCE_NAMES])

    merged = (
        merged.join(reg_req.select("req_idx", "user_id", "anchor_item_id", "anchor_location_id"), on="req_idx",
                    how="left")
        .join(active_reg.select("item_id", "location_id"), on="item_id", how="left")
        .join(aux_u2i_knn, on=["user_id", "item_id"], how="left")
        .join(aux_u2i_rec, on=["user_id", "item_id"], how="left")
        .join(aux_i2i_cov, on=["anchor_item_id", "item_id"], how="left")
        .join(aux_u2i_cov, on=["user_id", "item_id"], how="left")
        .with_columns(
            [pl.col(c).fill_null(0.0).cast(pl.Float32) for c in AUX_COLS]
            + [
                (pl.col("location_id") == pl.col("anchor_location_id")).fill_null(False).cast(pl.Int8).alias(
                    "same_loc"),
                n_sources_expr.alias("n_sources"),
                pl.sum_horizontal(rrf_terms).cast(pl.Float32).alias("rrf_raw"),
            ]
        )
        .with_columns(
            (
                    pl.col("rrf_raw") * (1.0 + 0.35 * pl.col("same_loc").cast(pl.Float32))
                    + pl.when(pl.col("r_funnel") <= 60).then(10.0).otherwise(0.0)
            ).cast(pl.Float32).alias("pool_score")
        )
        .drop(["user_id", "anchor_item_id", "anchor_location_id", "location_id"])
    )

    return _top_k_with_rank(merged, ["req_idx"], "pool_score", "rank", top_k_final).drop("pool_score")


def generate_candidates(
        requests_df: pl.DataFrame,
        cutoff_us: int,
        top_k_final: int = DEFAULT_TOP_K_FINAL,
        n_user_seeds_knn: int = 20,
        n_user_seeds_cov: int = 12,
        k_funnel: int = 80,
        k_i2i: int = 80,
        k_u2i: int = 110,
        k_pop_loc24: int = 35,
        k_pop_new24: int = 35,
        k_pop_loc72: int = 25,
        k_pop_reg24: int = 25,
        k_fallback: int = 15,
        verbose: bool = True,
) -> pl.DataFrame:
    prepare_data()
    t0 = time.time()

    active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)
    req_meta = (
        requests_df.select(pl.col("req_idx").cast(pl.UInt32), "user_id", "anchor_item_id", "anchor_view_offset_us")
        .join(
            active_cat.select(
                pl.col("item_id").alias("anchor_item_id"),
                "microcat_id",
                "region_id",
                pl.col("location_id").alias("anchor_location_id"),
            ),
            on="anchor_item_id",
            how="left",
        )
    )

    req_users_lf = req_meta.select("user_id").unique().lazy()
    blocked_all = (
        pl.scan_parquet(HISTORY_PATH)
        .filter((pl.col("event_type") == "first_text_message") & (pl.col("event_time_offset_us") <= cutoff_us))
        .join(req_users_lf, on="user_id", how="semi")
        .select("user_id", "item_id")
        .unique()
        .collect()
    )

    req_by_mc = req_meta.partition_by(["microcat_id"], as_dict=True)
    cat_by_mc = active_cat.partition_by(["microcat_id"], as_dict=True)
    mc_list = sorted(k[0] for k in req_by_mc.keys())

    results: list[pl.DataFrame] = []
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
        else:
            hist_by_reg = {}

        cat_by_reg = cat_mc.join(needed_regs, on="region_id", how="semi").partition_by(["region_id"], as_dict=True)
        req_by_reg = req_mc.partition_by(["region_id"], as_dict=True)

        for (reg_id,), reg_req in sorted(req_by_reg.items(), key=lambda x: x[0][0]):
            reg_hist = hist_by_reg.get((reg_id,), pl.DataFrame(schema=EMPTY_REG_SCHEMA))
            active_reg = cat_by_reg[(reg_id,)]
            blocked_reg = blocked_all.join(reg_req.select("user_id").unique(), on="user_id", how="semi")

            reg_cands = _process_region(
                reg_req=reg_req,
                reg_hist=reg_hist,
                active_reg=active_reg,
                blocked_reg=blocked_reg,
                cutoff_us=cutoff_us,
                top_k_final=top_k_final,
                n_user_seeds_knn=n_user_seeds_knn,
                n_user_seeds_cov=n_user_seeds_cov,
                k_funnel=k_funnel,
                k_i2i=k_i2i,
                k_u2i=k_u2i,
                k_pop_loc24=k_pop_loc24,
                k_pop_new24=k_pop_new24,
                k_pop_loc72=k_pop_loc72,
                k_pop_reg24=k_pop_reg24,
                k_fallback=k_fallback,
            )
            results.append(reg_cands)

        if verbose and (idx % 5 == 0 or idx == len(mc_list)):
            print(
                f"  [cutoff={cutoff_us // US_IN_HOUR}h] microcats {idx}/{len(mc_list)} done ({time.time() - t0:.1f}s)")

    out = pl.concat(results).sort(["req_idx", "rank"])
    if verbose:
        avg_len = len(out) / len(requests_df)
        print(f"Generated {len(out):,} candidates ({avg_len:.1f}/req) in {time.time() - t0:.1f}s")
    return out


def main() -> None:
    val_req, val_tgt = load_or_create_val_split()
    val_cands = generate_candidates(val_req, cutoff_us=VAL_CUTOFF_US, top_k_final=DEFAULT_TOP_K_FINAL)

    out_path = ARTIFACTS_DIR / f"val_cands_{CAND_VERSION}.parquet"
    val_cands.write_parquet(out_path)
    print(f"Saved val candidates to {out_path}")

    warm_items = (
        pl.scan_parquet(HISTORY_PATH)
        .filter(pl.col("event_time_offset_us") <= VAL_CUTOFF_US)
        .select("item_id")
        .unique()
        .collect()
    )
    metrics = evaluate_predictions(
        val_cands.select("req_idx", "item_id", "rank"),
        val_tgt,
        val_req,
        k_ndcg=10,
        k_recalls=(10, 100, DEFAULT_TOP_K_FINAL),
        warm_items=warm_items,
    )
    print(f"\n=== STAGE 1 {CAND_VERSION} (POOL ORDER) VAL METRICS ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.5f}")
    print("  (v1 ref: Recall@100=0.38764 | Recall@150=0.41751 | Recall@150_warm=0.57947)")

    ablation = evaluate_generator_ablation(val_cands, val_tgt, val_req, SOURCE_NAMES, k=100)
    print(f"\n=== PER-GENERATOR RECALL@100 (inside top-{DEFAULT_TOP_K_FINAL} pool) ===")
    for name, rec, avg_c in ablation:
        print(f"  {name:<14} | Recall@100={rec:.5f} | avg_cands={avg_c:5.1f}")


if __name__ == "__main__":
    main()
