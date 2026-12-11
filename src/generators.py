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

SOURCE_NAMES = [
    "funnel",
    "i2i_knn",
    "i2i_covis",
    "i2i_act",
    "u2i_knn",
    "u2i_covis",
    "u2i_act",
    "pop_loc24",
    "pop_loc72",
    "pop_reg24",
    "fallback",
]

# Временные веса RRF только для обрезки пула кандидатов и базового замера до обучения бустинга
RRF_PARAMS: dict[str, tuple[float, float]] = {
    "funnel": (5.0, 5.0),
    "u2i_act": (3.0, 10.0),
    "i2i_act": (2.8, 10.0),
    "u2i_covis": (2.5, 10.0),
    "i2i_covis": (2.4, 10.0),
    "u2i_knn": (2.3, 10.0),
    "i2i_knn": (2.2, 10.0),
    "pop_loc24": (1.4, 15.0),
    "pop_loc72": (1.0, 20.0),
    "pop_reg24": (0.5, 25.0),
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


def _compute_bucket_knn(
        ui_df: pl.DataFrame,
        seed_df: pl.DataFrame,
        active_ids_df: pl.DataFrame,
        top_k: int = 80,
        max_user_items: int = 400,
        alpha: float = 0.5,
        beta_u: float = 0.75,
        beta_i: float = 0.35,
        batch_size: int = 512,
) -> pl.DataFrame:
    """RP3beta-подобный разреженный ItemKNN внутри одного бакета (microcat_id, region_id)."""
    empty = pl.DataFrame(schema={"seed_item": pl.Int32, "item_id": pl.Int32, "s_knn": pl.Float32})
    df = ui_df.filter((pl.col("u_cnt") >= 2) & (pl.col("u_cnt") <= max_user_items))
    if df.is_empty():
        return empty

    # Степени считаем до фильтрации кандидатов по активному каталогу, чтобы учесть закрытые объявления
    user_deg = df.group_by("user_id").agg(pl.col("w_ui").sum().alias("u_deg"))
    item_deg = df.group_by("item_id").agg(pl.col("w_ui").sum().alias("i_deg"))

    seed_rows = df.join(seed_df, on="item_id", how="semi")
    if seed_rows.is_empty():
        return empty

    seed_users = seed_rows.select("user_id").unique()
    cand_rows = df.join(seed_users, on="user_id", how="semi").join(active_ids_df, on="item_id", how="semi")
    if cand_rows.is_empty():
        return empty

    common_users = cand_rows.select("user_id").unique()
    seed_rows = seed_rows.join(common_users, on="user_id", how="semi").join(item_deg, on="item_id", how="left")
    cand_rows = cand_rows.join(user_deg, on="user_id", how="left")

    u_ids = common_users["user_id"].sort().to_numpy()
    s_ids = seed_rows["item_id"].unique().sort().to_numpy()
    c_ids = cand_rows["item_id"].unique().sort().to_numpy()

    s_u = np.searchsorted(u_ids, seed_rows["user_id"].to_numpy())
    s_c = np.searchsorted(s_ids, seed_rows["item_id"].to_numpy())
    s_w = (seed_rows["w_ui"].to_numpy() / np.power(seed_rows["i_deg"].to_numpy() + 2.0, alpha)).astype(np.float32)

    c_u = np.searchsorted(u_ids, cand_rows["user_id"].to_numpy())
    c_c = np.searchsorted(c_ids, cand_rows["item_id"].to_numpy())
    c_w = (cand_rows["w_ui"].to_numpy() / np.power(cand_rows["u_deg"].to_numpy() + 1.0, beta_u)).astype(np.float32)

    x_seed = sparse.csc_matrix((s_w, (s_u, s_c)), shape=(len(u_ids), len(s_ids)), dtype=np.float32)
    x_cand = sparse.csr_matrix((c_w, (c_u, c_c)), shape=(len(u_ids), len(c_ids)), dtype=np.float32)

    cand_deg_df = pl.DataFrame({"item_id": c_ids}).join(item_deg, on="item_id", how="left")
    cand_norm = np.power(cand_deg_df["i_deg"].to_numpy() + 5.0, -beta_i).astype(np.float32)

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
            "s_knn": np.concatenate(all_v),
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
    """
    Сессионный co-visitation (окно +-window_hours):
      covis_sym: симметричная близость по времени внутри сессии;
      covis_act: усиление переходов к favorite (x4) и first_text_message (x10).
    """
    empty = pl.DataFrame(
        schema={
            "seed_item": pl.Int32,
            "item_id": pl.Int32,
            "covis_sym": pl.Float32,
            "covis_act": pl.Float32,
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
                schema={"seed_item": pl.Int32, "item_id": pl.Int32, "w_sym": pl.Float32, "w_act": pl.Float32}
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
        .select("seed_item", "item_id", "covis_sym", "covis_act")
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
        n_user_seeds: int,
        k_funnel: int,
        k_i2i: int,
        k_u2i: int,
        k_pop_loc24: int,
        k_pop_loc72: int,
        k_pop_reg24: int,
        k_fallback: int,
) -> pl.DataFrame:
    reg_users_df = reg_req.select("user_id").unique()
    active_ids_df = active_reg.select("item_id")

    sources: dict[str, pl.DataFrame] = {name: _empty_src(name) for name in SOURCE_NAMES}

    if not reg_hist.is_empty():
        user_hist_reg = reg_hist.join(reg_users_df, on="user_id", how="semi")

        # 1. Личная воронка пользователя (favorite и view без сообщений)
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

            # Затравки (seeds) для U2I: включаем и first_text_message, и закрытые объявления
            seeds_raw = (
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
                .with_columns((pl.col("ev_w") / (1.0 + pl.col("age_h") / 12.0)).cast(pl.Float32).alias("seed_w"))
            )
            user_seeds = _top_k_with_rank(seeds_raw, ["user_id"], "seed_w", "_rs", n_user_seeds).select(
                "user_id", pl.col("item_id").alias("seed_item"), "seed_w"
            )
        else:
            user_seeds = pl.DataFrame(schema={"user_id": pl.Int32, "seed_item": pl.Int32, "seed_w": pl.Float32})

        seed_df = pl.concat(
            [
                reg_req.select(pl.col("anchor_item_id").alias("item_id")),
                user_seeds.select(pl.col("seed_item").alias("item_id")),
            ]
        ).unique()

        # Единая агрегация (user_id, item_id) по бакету для ItemKNN и Session Co-visitation
        decay_7d = -0.69314718 / (7.0 * 24.0)
        ev_w_expr = (
            pl.when(pl.col("event_code") == 2).then(5.0)
            .when(pl.col("event_code") == 1).then(3.0)
            .otherwise(1.0)
        )
        ui_df = (
            reg_hist.with_columns(
                (ev_w_expr * (((cutoff_us - pl.col("event_time_offset_us")) / US_IN_HOUR) * decay_7d).exp())
                .cast(pl.Float32)
                .alias("ew")
            )
            .group_by(["user_id", "item_id"])
            .agg(
                pl.col("ew").sum().log1p().cast(pl.Float32).alias("w_ui"),
                pl.col("event_time_offset_us").max().alias("last_ts"),
                pl.col("event_code").max().alias("max_ev"),
            )
            .with_columns(pl.len().over("user_id").alias("u_cnt"))
        )

        # 2. RP3beta ItemKNN (i2i от якоря + u2i от истории пользователя)
        knn_tbl = _compute_bucket_knn(ui_df, seed_df, active_ids_df, top_k=max(k_i2i, k_u2i))
        if not knn_tbl.is_empty():
            i2i_knn_raw = (
                reg_req.select("req_idx", "user_id", "anchor_item_id")
                .join(knn_tbl, left_on="anchor_item_id", right_on="seed_item", how="inner")
                .filter(pl.col("item_id") != pl.col("anchor_item_id"))
                .join(blocked_reg, on=["user_id", "item_id"], how="anti")
                .select("req_idx", "item_id", pl.col("s_knn").alias("s_i2i_knn"))
            )
            sources["i2i_knn"] = _format_src(
                _top_k_with_rank(i2i_knn_raw, ["req_idx"], "s_i2i_knn", "r_i2i_knn", k_i2i),
                "i2i_knn",
            )

            if not user_seeds.is_empty():
                u2i_knn_user = (
                    user_seeds.join(knn_tbl, on="seed_item", how="inner")
                    .join(blocked_reg, on=["user_id", "item_id"], how="anti")
                    .group_by(["user_id", "item_id"])
                    .agg((pl.col("seed_w") * pl.col("s_knn")).sum().cast(pl.Float32).alias("s_u2i_knn"))
                )
                sources["u2i_knn"] = _expand_u2i_to_requests(
                    u2i_knn_user, reg_req, "s_u2i_knn", "u2i_knn", k_u2i
                )

        # 3. Session Co-visitation (симметричный и направленный на favorite/message)
        cov_tbl = _compute_bucket_covis(ui_df, seed_df, active_ids_df, cutoff_us=cutoff_us, top_k=max(k_i2i, k_u2i))
        if not cov_tbl.is_empty():
            i2i_cov_raw = (
                reg_req.select("req_idx", "user_id", "anchor_item_id")
                .join(cov_tbl, left_on="anchor_item_id", right_on="seed_item", how="inner")
                .filter(pl.col("item_id") != pl.col("anchor_item_id"))
                .join(blocked_reg, on=["user_id", "item_id"], how="anti")
            )
            sources["i2i_covis"] = _format_src(
                _top_k_with_rank(
                    i2i_cov_raw.select("req_idx", "item_id", pl.col("covis_sym").alias("s_i2i_covis")),
                    ["req_idx"],
                    "s_i2i_covis",
                    "r_i2i_covis",
                    k_i2i,
                ),
                "i2i_covis",
            )
            sources["i2i_act"] = _format_src(
                _top_k_with_rank(
                    i2i_cov_raw.select("req_idx", "item_id", pl.col("covis_act").alias("s_i2i_act")),
                    ["req_idx"],
                    "s_i2i_act",
                    "r_i2i_act",
                    k_i2i,
                ),
                "i2i_act",
            )

            if not user_seeds.is_empty():
                u2i_cov_user = (
                    user_seeds.join(cov_tbl, on="seed_item", how="inner")
                    .join(blocked_reg, on=["user_id", "item_id"], how="anti")
                    .group_by(["user_id", "item_id"])
                    .agg(
                        (pl.col("seed_w") * pl.col("covis_sym")).sum().cast(pl.Float32).alias("s_u2i_covis"),
                        (pl.col("seed_w") * pl.col("covis_act")).sum().cast(pl.Float32).alias("s_u2i_act"),
                    )
                )
                sources["u2i_covis"] = _expand_u2i_to_requests(
                    u2i_cov_user.select("user_id", "item_id", "s_u2i_covis"),
                    reg_req,
                    "s_u2i_covis",
                    "u2i_covis",
                    k_u2i,
                )
                sources["u2i_act"] = _expand_u2i_to_requests(
                    u2i_cov_user.select("user_id", "item_id", "s_u2i_act"),
                    reg_req,
                    "s_u2i_act",
                    "u2i_act",
                    k_u2i,
                )

        # 4. Свежая популярность (короткое окно 24ч и среднее окно 72ч)
        pop24 = _build_pop(reg_hist, active_reg, cutoff_us, window_hours=24, half_life_hours=6.0, score_name="p24")
        pop72 = _build_pop(reg_hist, active_reg, cutoff_us, window_hours=72, half_life_hours=18.0, score_name="p72")

        sources["pop_loc24"] = _expand_pop_to_requests(
            pop24, reg_req, ["anchor_location_id"], ["location_id"], "p24", "pop_loc24", k_pop_loc24, blocked_reg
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

    # Объединение всех источников с сохранением сырых скоров и рангов для бустинга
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
        merged.join(reg_req.select("req_idx", "anchor_location_id"), on="req_idx", how="left")
        .join(active_reg.select("item_id", "location_id"), on="item_id", how="left")
        .with_columns(
            (pl.col("location_id") == pl.col("anchor_location_id")).fill_null(False).cast(pl.Int8).alias("same_loc"),
            n_sources_expr.alias("n_sources"),
            pl.sum_horizontal(rrf_terms).cast(pl.Float32).alias("rrf_raw"),
        )
        .with_columns(
            (pl.col("rrf_raw") * (1.0 + 0.35 * pl.col("same_loc").cast(pl.Float32))).cast(pl.Float32).alias(
                "blend_score")
        )
        .drop(["anchor_location_id", "location_id"])
    )

    return _top_k_with_rank(merged, ["req_idx"], "blend_score", "rank", top_k_final)


def generate_candidates(
        requests_df: pl.DataFrame,
        cutoff_us: int,
        top_k_final: int = 150,
        n_user_seeds: int = 8,
        k_funnel: int = 80,
        k_i2i: int = 80,
        k_u2i: int = 80,
        k_pop_loc24: int = 40,
        k_pop_loc72: int = 40,
        k_pop_reg24: int = 30,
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

    # Читаем запрещённые пары из исходного history.parquet, чтобы учесть даже строки с region_id=null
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
                n_user_seeds=n_user_seeds,
                k_funnel=k_funnel,
                k_i2i=k_i2i,
                k_u2i=k_u2i,
                k_pop_loc24=k_pop_loc24,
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
    val_cands = generate_candidates(val_req, cutoff_us=VAL_CUTOFF_US, top_k_final=150)

    out_path = ARTIFACTS_DIR / "val_cands.parquet"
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
        k_recalls=(10, 100, 150),
        warm_items=warm_items,
    )
    print("\n=== STAGE 1 (RRF BLEND) VAL METRICS ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.5f}")

    ablation = evaluate_generator_ablation(val_cands, val_tgt, val_req, SOURCE_NAMES, k=100)
    print("\n=== PER-GENERATOR RECALL@100 (inside top-150 pool) ===")
    for name, rec, avg_c in ablation:
        print(f"  {name:<12} | Recall@100={rec:.5f} | avg_cands={avg_c:5.1f}")


if __name__ == "__main__":
    main()
