import argparse
import time
import numpy as np
import polars as pl
from scipy import sparse

from src.config import (
    ACTIVE_CATALOG_PATH,
    ARTIFACTS_DIR,
    HISTORY_BY_MC_DIR,
    HISTORY_PATH,
    REQUESTS_PATH,
    TEST_CUTOFF_US,
    US_IN_HOUR,
    VAL_CUTOFF_US,
)
from src.generators import CAND_VERSION, EMPTY_REG_SCHEMA, _extract_topk_from_csr, _top_k_with_rank
from src.metrics import evaluate_predictions
from src.prepare import prepare_data
from src.validation import load_or_create_val_split

U2U_VERSION = "v1"
TRAIN_CUTOFF_HOURS = (-48, -72, -96, -120)

U2U_SCORE_COLS = [
    "u2u_g1",
    "u2u_g2",
    "u2u_g3",
    "u2u_int",
    "u2u_msg_w",
    "u2u_fav_w",
    "u2u_any_w",
    "u2u_msg_cnt",
    "u2u_any_cnt",
    "u2u_rec_g2",
    "u2u_rec_int",
    "u2u_from_msg",
    "u2u_from_fav",
]
U2U_USER_COLS = ["u_max_twin_sim", "u_rec_max_twin_sim"]


def _map_ids(sorted_vocab: np.ndarray, query_ids: np.ndarray) -> np.ndarray:
    """Векторизованное отображение произвольных Int32 ID в индексы отсортированного словаря (или -1)."""
    out = np.full(len(query_ids), -1, dtype=np.int32)
    if len(sorted_vocab) == 0 or len(query_ids) == 0:
        return out
    pos = np.searchsorted(sorted_vocab, query_ids)
    in_bounds = pos < len(sorted_vocab)
    matched = np.zeros(len(query_ids), dtype=bool)
    matched[in_bounds] = sorted_vocab[pos[in_bounds]] == query_ids[in_bounds]
    out[matched] = pos[matched]
    return out


def _lookup_csr(mat: sparse.csr_matrix, r_idx: np.ndarray, c_idx: np.ndarray) -> np.ndarray:
    out = np.zeros(len(r_idx), dtype=np.float32)
    valid = (r_idx >= 0) & (c_idx >= 0)
    if np.any(valid):
        vals = np.asarray(mat[r_idx[valid], c_idx[valid]]).ravel()
        out[valid] = vals.astype(np.float32, copy=False)
    return out


def _build_u2u_graph(
        nbr_pool_df: pl.DataFrame,
        tgt_pool_df: pl.DataFrame,
        w_col: str,
        top_m: int = 300,
        max_tgt_items: int = 40,
        max_nbr_items: int = 450,
        shrinkage: float = 0.08,
        batch_size: int = 256,
) -> dict | None:
    """
    Строит разреженную матрицу сходства target_user -> neighbor_user строго без self-loop (v != u).
    IDF-косинус с мягким shrinkage=0.08 штрафует шумных соседей с парой случайных кликов.
    """
    nbr_df = (
        nbr_pool_df.filter(pl.col(w_col) > 0.0)
        .with_columns(pl.len().over("user_id").alias("_uc"))
        .filter((pl.col("_uc") >= 2) & (pl.col("_uc") <= max_nbr_items))
    )
    if nbr_df.is_empty():
        return None

    item_df = nbr_df.group_by("item_id").agg(pl.len().cast(pl.Float32).alias("i_df"))
    tgt_df = tgt_pool_df.filter(pl.col(w_col) > 0.0)
    if tgt_df.is_empty():
        return None

    tgt_df = (
        tgt_df.sort(["user_id", w_col, "item_id"], descending=[False, True, False])
        .group_by("user_id", maintain_order=True)
        .head(max_tgt_items)
        .join(item_df, on="item_id", how="inner")
    )
    if tgt_df.is_empty():
        return None

    nbr_w = nbr_df.join(item_df, on="item_id", how="left").with_columns(
        (pl.col(w_col) / (pl.col("i_df") + 2.0).sqrt()).cast(pl.Float32).alias("xw")
    )
    # Норму соседа считаем по всем его объявлениям в бакете, чтобы штрафовать нецелевые клики
    nbr_norm = nbr_w.group_by("user_id").agg(
        (pl.col("xw").pow(2).sum() + shrinkage).sqrt().cast(pl.Float32).alias("u_norm")
    )

    tgt_w = tgt_df.with_columns(
        (pl.col(w_col) / (pl.col("i_df") + 2.0).sqrt()).cast(pl.Float32).alias("xw")
    )
    tgt_norm = tgt_w.group_by("user_id").agg(
        (pl.col("xw").pow(2).sum() + 1e-6).sqrt().cast(pl.Float32).alias("u_norm")
    )

    common_items = tgt_w.select("item_id").unique()
    nbr_sim = nbr_w.join(common_items, on="item_id", how="semi").join(nbr_norm, on="user_id", how="left")
    if nbr_sim.is_empty():
        return None
    tgt_sim = tgt_w.join(tgt_norm, on="user_id", how="left")

    it_ids = common_items["item_id"].sort().to_numpy()
    t_ids = tgt_sim["user_id"].unique().sort().to_numpy()
    n_ids = nbr_sim["user_id"].unique().sort().to_numpy()

    t_r = np.searchsorted(t_ids, tgt_sim["user_id"].to_numpy())
    t_c = np.searchsorted(it_ids, tgt_sim["item_id"].to_numpy())
    t_v = (tgt_sim["xw"].to_numpy() / tgt_sim["u_norm"].to_numpy()).astype(np.float32)

    n_r = np.searchsorted(it_ids, nbr_sim["item_id"].to_numpy())
    n_c = np.searchsorted(n_ids, nbr_sim["user_id"].to_numpy())
    n_v = (nbr_sim["xw"].to_numpy() / nbr_sim["u_norm"].to_numpy()).astype(np.float32)

    x_tgt = sparse.csr_matrix((t_v, (t_r, t_c)), shape=(len(t_ids), len(it_ids)), dtype=np.float32)
    x_nbr_t = sparse.csr_matrix((n_v, (n_r, n_c)), shape=(len(it_ids), len(n_ids)), dtype=np.float32)

    all_t: list[np.ndarray] = []
    all_n: list[np.ndarray] = []
    all_v: list[np.ndarray] = []
    for start in range(0, len(t_ids), batch_size):
        end = min(start + batch_size, len(t_ids))
        sim = x_tgt[start:end].dot(x_nbr_t).tocsr()
        if sim.nnz == 0:
            continue
        # _extract_topk_from_csr исключает row_cids == s_id, полностью убирая self-loop
        bt, bn, bv = _extract_topk_from_csr(sim, t_ids[start:end], n_ids, top_m)
        if len(bt) > 0:
            all_t.append(bt)
            all_n.append(bn)
            all_v.append(bv)

    if not all_t:
        return None

    cat_t = np.concatenate(all_t)
    cat_n = np.concatenate(all_n)
    cat_v = np.concatenate(all_v)
    active_t = np.unique(cat_t)
    active_n = np.unique(cat_n)

    s_mat = sparse.csr_matrix(
        (cat_v, (np.searchsorted(active_t, cat_t), np.searchsorted(active_n, cat_n))),
        shape=(len(active_t), len(active_n)),
        dtype=np.float32,
    )
    max_sim = np.zeros(len(active_t), dtype=np.float32)
    for i in range(len(active_t)):
        st, en = s_mat.indptr[i], s_mat.indptr[i + 1]
        if st < en:
            max_sim[i] = s_mat.data[st:en].max()

    return {
        "t_ids": active_t,
        "n_ids": active_n,
        "s_mat": s_mat,
        "max_sim": max_sim,
        "item_df": item_df,
    }


def _build_cand_mats(
        nbr_pool_df: pl.DataFrame,
        active_ids_df: pl.DataFrame,
        n_ids: np.ndarray,
        item_df: pl.DataFrame,
        specs: list[tuple[str, str, float]],
) -> tuple[np.ndarray, dict[str, sparse.csr_matrix]]:
    """Собирает разреженные матрицы active_neighbor -> active_item по списку (key, col_name, pop_beta)."""
    sub = (
        nbr_pool_df.join(pl.DataFrame({"user_id": n_ids}), on="user_id", how="semi")
        .join(active_ids_df, on="item_id", how="semi")
        .join(item_df, on="item_id", how="left")
    )
    if sub.is_empty():
        empty_shape = (len(n_ids), 0)
        return np.empty(0, dtype=np.int32), {
            key: sparse.csr_matrix(empty_shape, dtype=np.float32)
            for key, _, _ in specs
        }

    c_ids = sub["item_id"].unique().sort().to_numpy()
    r = np.searchsorted(n_ids, sub["user_id"].to_numpy())
    c = np.searchsorted(c_ids, sub["item_id"].to_numpy())
    i_df_arr = sub["i_df"].fill_null(1.0).to_numpy().astype(np.float32)
    shape = (len(n_ids), len(c_ids))

    mats: dict[str, sparse.csr_matrix] = {}
    for key, col_name, pop_beta in specs:
        vals = np.ones(len(sub), dtype=np.float32) if col_name == "_ones" else sub[col_name].to_numpy().astype(
            np.float32)
        mask = vals > 0.0
        if not np.any(mask):
            mats[key] = sparse.csr_matrix(shape, dtype=np.float32)
            continue
        v = vals[mask]
        if pop_beta > 0.0:
            v = v * np.power(i_df_arr[mask] + 5.0, -pop_beta)
        mats[key] = sparse.csr_matrix((v.astype(np.float32, copy=False), (r[mask], c[mask])), shape=shape,
                                      dtype=np.float32)

    return c_ids, mats


def _pow_csr(mat: sparse.csr_matrix, power: float) -> sparse.csr_matrix:
    if power == 1.0:
        return mat
    out = mat.copy()
    if power == 0.0:
        out.data = np.ones_like(out.data)
    elif power == 2.0:
        out.data = out.data * out.data
    elif power == 3.0:
        out.data = out.data * out.data * out.data
    else:
        out.data = np.power(out.data, power, dtype=np.float32)
    return out


def _extract_proposals(
        t_ids: np.ndarray,
        c_ids: np.ndarray,
        s_mat: sparse.csr_matrix,
        c_mat: sparse.csr_matrix,
        power: float,
        top_k: int,
        weight: float,
        batch_size: int = 256,
) -> pl.DataFrame:
    empty = pl.DataFrame(schema={"user_id": pl.Int32, "item_id": pl.Int32, "p_rrf": pl.Float32})
    if len(c_ids) == 0 or c_mat.nnz == 0:
        return empty

    all_u: list[np.ndarray] = []
    all_i: list[np.ndarray] = []
    all_s: list[np.ndarray] = []
    for start in range(0, len(t_ids), batch_size):
        end = min(start + batch_size, len(t_ids))
        sb = _pow_csr(s_mat[start:end], power)
        scores = sb.dot(c_mat).tocsr()
        if scores.nnz == 0:
            continue
        indptr, indices, data = scores.indptr, scores.indices, scores.data
        for row_i in range(scores.shape[0]):
            st, en = indptr[row_i], indptr[row_i + 1]
            if st == en:
                continue
            rc = c_ids[indices[st:en]]
            rv = data[st:en]
            if len(rv) > top_k:
                pidx = np.argpartition(rv, -top_k)[-top_k:]
                rc = rc[pidx]
                rv = rv[pidx]
            order = np.lexsort((rc, -rv))
            ranks = np.arange(1, len(order) + 1, dtype=np.float32)
            all_u.append(np.full(len(order), t_ids[start + row_i], dtype=np.int32))
            all_i.append(rc[order])
            all_s.append((weight / (10.0 + ranks)).astype(np.float32))

    if not all_u:
        return empty
    return pl.DataFrame(
        {"user_id": np.concatenate(all_u), "item_id": np.concatenate(all_i), "p_rrf": np.concatenate(all_s)}
    )


def _score_pairs_for_graph(
        pair_u: np.ndarray,
        pair_i: np.ndarray,
        graph: dict,
        c_ids: np.ndarray,
        c_mats: dict[str, sparse.csr_matrix],
        out_specs: list[tuple[str, float, str]],
        batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Точный батчевый расчёт скоров для всех пар (user_id, item_id) без искусственных нулей."""
    n_pairs = len(pair_u)
    results = {name: np.zeros(n_pairs, dtype=np.float32) for name, _, _ in out_specs}
    if n_pairs == 0 or len(c_ids) == 0:
        return results

    u_pos = _map_ids(graph["t_ids"], pair_u)
    i_pos = _map_ids(c_ids, pair_i)
    valid_idx = np.flatnonzero((u_pos >= 0) & (i_pos >= 0))
    if len(valid_idx) == 0:
        return results

    vu = u_pos[valid_idx]
    vi = i_pos[valid_idx]
    order = np.argsort(vu, kind="mergesort")
    vu_s = vu[order]
    vi_s = vi[order]
    orig_s = valid_idx[order]

    s_mat = graph["s_mat"]
    n_tgt = len(graph["t_ids"])
    powers_needed = sorted({p for _, p, _ in out_specs})

    for start in range(0, n_tgt, batch_size):
        end = min(start + batch_size, n_tgt)
        lo = int(np.searchsorted(vu_s, start, side="left"))
        hi = int(np.searchsorted(vu_s, end, side="left"))
        if lo == hi:
            continue
        r_loc = vu_s[lo:hi] - start
        c_loc = vi_s[lo:hi]
        dst = orig_s[lo:hi]

        sb_raw = s_mat[start:end]
        sb_map = {p: _pow_csr(sb_raw, p) for p in powers_needed}
        for col_name, power, mat_key in out_specs:
            cm = c_mats[mat_key]
            if cm.nnz == 0:
                continue
            prod = sb_map[power].dot(cm).tocsr()
            results[col_name][dst] = _lookup_csr(prod, r_loc, c_loc)

    return results


def _process_region_u2u(
        reg_req: pl.DataFrame,
        reg_hist: pl.DataFrame,
        active_reg: pl.DataFrame,
        blocked_reg: pl.DataFrame,
        base_reg: pl.DataFrame,
        cutoff_us: int,
        max_new_per_req: int = 30,
) -> pl.DataFrame:
    base_pairs = base_reg.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
    if reg_hist.is_empty():
        return (
            base_pairs.join(reg_req.select("req_idx", "anchor_location_id"), on="req_idx", how="left")
            .join(active_reg.select("item_id", "location_id"), on="item_id", how="left")
            .with_columns(
                pl.lit(0, dtype=pl.Int8).alias("is_new_u2u"),
                (pl.col("location_id") == pl.col("anchor_location_id")).fill_null(False).cast(pl.Int8).alias(
                    "same_loc"),
                *[pl.lit(0.0, dtype=pl.Float32).alias(c) for c in U2U_SCORE_COLS + U2U_USER_COLS],
            )
            .drop(["anchor_location_id", "location_id"])
        )

    active_ids_df = active_reg.select("item_id")
    reg_users_df = reg_req.select("user_id").unique()

    decay_7d = -0.69314718 / (7.0 * 24.0)
    decay_1d = -0.69314718 / 24.0
    t_rec = cutoff_us - 4 * 24 * US_IN_HOUR

    age_h = (cutoff_us - pl.col("event_time_offset_us")).cast(pl.Float32) / US_IN_HOUR
    w_base_ev = pl.when(pl.col("event_code") == 2).then(5.0).when(pl.col("event_code") == 1).then(3.0).otherwise(1.0)
    w_int_ev = pl.when(pl.col("event_code") == 2).then(20.0).when(pl.col("event_code") == 1).then(6.0).otherwise(1.0)
    dec7 = (age_h * decay_7d).exp()

    ui_df = (
        reg_hist.with_columns(
            (w_base_ev * dec7).cast(pl.Float32).alias("ew_base"),
            (w_int_ev * dec7).cast(pl.Float32).alias("ew_int"),
            pl.when(pl.col("event_time_offset_us") > t_rec)
            .then((w_base_ev * (age_h * decay_1d).exp()).cast(pl.Float32))
            .otherwise(pl.lit(0.0, dtype=pl.Float32))
            .alias("ew_rec"),
            pl.when(pl.col("event_time_offset_us") > t_rec)
            .then((w_int_ev * (age_h * decay_1d).exp()).cast(pl.Float32))
            .otherwise(pl.lit(0.0, dtype=pl.Float32))
            .alias("ew_rec_int"),
        )
        .group_by(["user_id", "item_id"])
        .agg(
            pl.col("ew_base").sum().log1p().cast(pl.Float32).alias("w_base"),
            pl.col("ew_int").sum().log1p().cast(pl.Float32).alias("w_int"),
            pl.col("ew_rec").sum().log1p().cast(pl.Float32).alias("w_rec"),
            pl.col("ew_rec_int").sum().log1p().cast(pl.Float32).alias("w_rec_int"),
            (pl.col("event_code") == 1).any().cast(pl.Float32).alias("has_fav"),
            (pl.col("event_code") == 2).any().cast(pl.Float32).alias("has_msg"),
        )
    )
    tgt_ui = ui_df.join(reg_users_df, on="user_id", how="semi")

    # Строим 4 ортогональных self-loop-free графа покупателей
    g_base = _build_u2u_graph(ui_df, tgt_ui, "w_base", top_m=300)
    ui_rec = ui_df.filter(pl.col("w_rec") > 0.0)
    g_rec = _build_u2u_graph(ui_rec, tgt_ui.filter(pl.col("w_rec") > 0.0), "w_rec", top_m=250, max_nbr_items=300)
    g_msg = _build_u2u_graph(ui_df, tgt_ui.filter(pl.col("has_msg") > 0.0), "w_base", top_m=200)
    g_fav = _build_u2u_graph(ui_df, tgt_ui.filter(pl.col("has_fav") > 0.0), "w_base", top_m=200)

    proposals: list[pl.DataFrame] = []
    bundle_base = None
    if g_base is not None:
        c_ids_b, c_mats_b = _build_cand_mats(
            ui_df,
            active_ids_df,
            g_base["n_ids"],
            g_base["item_df"],
            [("base", "w_base", 0.30), ("int", "w_int", 0.20), ("msg", "has_msg", 0.0), ("fav", "has_fav", 0.0),
             ("any", "_ones", 0.0)],
        )
        bundle_base = (c_ids_b, c_mats_b)
        proposals.append(
            _extract_proposals(g_base["t_ids"], c_ids_b, g_base["s_mat"], c_mats_b["base"], power=2.0, top_k=50,
                               weight=3.0))
        proposals.append(
            _extract_proposals(g_base["t_ids"], c_ids_b, g_base["s_mat"], c_mats_b["int"], power=2.0, top_k=50,
                               weight=2.8))

    bundle_rec = None
    if g_rec is not None:
        c_ids_r, c_mats_r = _build_cand_mats(
            ui_rec,
            active_ids_df,
            g_rec["n_ids"],
            g_rec["item_df"],
            [("rec", "w_rec", 0.20), ("rec_int", "w_rec_int", 0.15)],
        )
        bundle_rec = (c_ids_r, c_mats_r)
        proposals.append(
            _extract_proposals(g_rec["t_ids"], c_ids_r, g_rec["s_mat"], c_mats_r["rec"], power=2.0, top_k=45,
                               weight=2.6))

    bundle_msg = None
    if g_msg is not None:
        c_ids_m, c_mats_m = _build_cand_mats(
            ui_df, active_ids_df, g_msg["n_ids"], g_msg["item_df"], [("base", "w_base", 0.25)]
        )
        bundle_msg = (c_ids_m, c_mats_m)
        proposals.append(
            _extract_proposals(g_msg["t_ids"], c_ids_m, g_msg["s_mat"], c_mats_m["base"], power=1.5, top_k=30,
                               weight=2.2))

    bundle_fav = None
    if g_fav is not None:
        c_ids_f, c_mats_f = _build_cand_mats(
            ui_df, active_ids_df, g_fav["n_ids"], g_fav["item_df"], [("base", "w_base", 0.25)]
        )
        bundle_fav = (c_ids_f, c_mats_f)
        proposals.append(
            _extract_proposals(g_fav["t_ids"], c_ids_f, g_fav["s_mat"], c_mats_f["base"], power=1.5, top_k=30,
                               weight=2.0))

    # Отбираем до max_new_per_req новых кандидатов, которых не было в пуле v2
    new_req_pairs = pl.DataFrame(schema={"req_idx": pl.UInt32, "item_id": pl.Int32})
    non_empty_props = [p for p in proposals if not p.is_empty()]
    if max_new_per_req > 0 and non_empty_props:
        prop_agg = (
            pl.concat(non_empty_props)
            .group_by(["user_id", "item_id"])
            .agg(pl.col("p_rrf").sum().alias("p_rrf"))
            .join(blocked_reg, on=["user_id", "item_id"], how="anti")
        )
        if not prop_agg.is_empty():
            expanded = (
                reg_req.select("req_idx", "user_id", "anchor_item_id", "anchor_location_id")
                .join(prop_agg, on="user_id", how="inner")
                .filter(pl.col("item_id") != pl.col("anchor_item_id"))
                .join(base_pairs, on=["req_idx", "item_id"], how="anti")
                .join(active_reg.select("item_id", "location_id"), on="item_id", how="left")
                .with_columns(
                    (
                            pl.col("p_rrf")
                            * (1.0 + 0.35 * (pl.col("location_id") == pl.col("anchor_location_id")).fill_null(
                        False).cast(pl.Float32))
                    )
                    .cast(pl.Float32)
                    .alias("prop_score")
                )
            )
            if not expanded.is_empty():
                new_req_pairs = _top_k_with_rank(expanded, ["req_idx"], "prop_score", "_pr", max_new_per_req).select(
                    pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)
                )

    all_req_pairs = pl.concat(
        [
            base_pairs.with_columns(pl.lit(0, dtype=pl.Int8).alias("is_new_u2u")),
            new_req_pairs.with_columns(pl.lit(1, dtype=pl.Int8).alias("is_new_u2u")),
        ]
    )

    uniq_ui = (
        all_req_pairs.join(reg_req.select("req_idx", "user_id"), on="req_idx", how="left")
        .select("user_id", "item_id")
        .unique()
    )
    pair_u = uniq_ui["user_id"].to_numpy()
    pair_i = uniq_ui["item_id"].to_numpy()

    score_cols_data: dict[str, np.ndarray] = {c: np.zeros(len(uniq_ui), dtype=np.float32) for c in U2U_SCORE_COLS}
    if g_base is not None and bundle_base is not None:
        score_cols_data.update(
            _score_pairs_for_graph(
                pair_u,
                pair_i,
                g_base,
                bundle_base[0],
                bundle_base[1],
                [
                    ("u2u_g1", 1.0, "base"),
                    ("u2u_g2", 2.0, "base"),
                    ("u2u_g3", 3.0, "base"),
                    ("u2u_int", 2.0, "int"),
                    ("u2u_msg_w", 2.0, "msg"),
                    ("u2u_fav_w", 2.0, "fav"),
                    ("u2u_any_w", 2.0, "any"),
                    ("u2u_msg_cnt", 0.0, "msg"),
                    ("u2u_any_cnt", 0.0, "any"),
                ],
            )
        )
    if g_rec is not None and bundle_rec is not None:
        score_cols_data.update(
            _score_pairs_for_graph(
                pair_u,
                pair_i,
                g_rec,
                bundle_rec[0],
                bundle_rec[1],
                [("u2u_rec_g2", 2.0, "rec"), ("u2u_rec_int", 2.0, "rec_int")],
            )
        )
    if g_msg is not None and bundle_msg is not None:
        score_cols_data.update(
            _score_pairs_for_graph(
                pair_u, pair_i, g_msg, bundle_msg[0], bundle_msg[1], [("u2u_from_msg", 1.5, "base")]
            )
        )
    if g_fav is not None and bundle_fav is not None:
        score_cols_data.update(
            _score_pairs_for_graph(
                pair_u, pair_i, g_fav, bundle_fav[0], bundle_fav[1], [("u2u_from_fav", 1.5, "base")]
            )
        )

    ui_scores_df = uniq_ui.with_columns([pl.Series(c, score_cols_data[c], dtype=pl.Float32) for c in U2U_SCORE_COLS])

    u_meta = reg_users_df
    if g_base is not None:
        u_meta = u_meta.join(pl.DataFrame({"user_id": g_base["t_ids"], "u_max_twin_sim": g_base["max_sim"]}),
                             on="user_id", how="left")
    else:
        u_meta = u_meta.with_columns(pl.lit(0.0, dtype=pl.Float32).alias("u_max_twin_sim"))
    if g_rec is not None:
        u_meta = u_meta.join(pl.DataFrame({"user_id": g_rec["t_ids"], "u_rec_max_twin_sim": g_rec["max_sim"]}),
                             on="user_id", how="left")
    else:
        u_meta = u_meta.with_columns(pl.lit(0.0, dtype=pl.Float32).alias("u_rec_max_twin_sim"))
    u_meta = u_meta.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32) for c in U2U_USER_COLS])

    return (
        all_req_pairs.join(reg_req.select("req_idx", "user_id", "anchor_location_id"), on="req_idx", how="left")
        .join(active_reg.select("item_id", "location_id"), on="item_id", how="left")
        .join(ui_scores_df, on=["user_id", "item_id"], how="left")
        .join(u_meta, on="user_id", how="left")
        .with_columns(
            (pl.col("location_id") == pl.col("anchor_location_id")).fill_null(False).cast(pl.Int8).alias("same_loc")
        )
        .select(["req_idx", "item_id", "is_new_u2u", "same_loc"] + U2U_SCORE_COLS + U2U_USER_COLS)
    )


def build_u2u_for_split(tag: str, requests_df: pl.DataFrame, cutoff_us: int, max_new_per_req: int = 30,
                        force: bool = False) -> pl.DataFrame:
    out_path = ARTIFACTS_DIR / f"{tag}_u2u_{U2U_VERSION}.parquet"
    if out_path.exists() and not force:
        print(f"Using cached {out_path.name}")
        return pl.read_parquet(out_path)

    base_path = ARTIFACTS_DIR / f"{tag}_cands_{CAND_VERSION}.parquet"
    assert base_path.exists(), f"Missing base candidates: {base_path}"

    t0 = time.time()
    active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)
    base_cands = pl.read_parquet(base_path, columns=["req_idx", "item_id"])

    req_meta = (
        requests_df.select(pl.col("req_idx").cast(pl.UInt32), "user_id", "anchor_item_id")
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

    base_with_key = base_cands.join(req_meta.select("req_idx", "microcat_id", "region_id"), on="req_idx", how="left")
    base_by_mc = base_with_key.partition_by(["microcat_id"], as_dict=True)
    req_by_mc = req_meta.partition_by(["microcat_id"], as_dict=True)
    cat_by_mc = active_cat.partition_by(["microcat_id"], as_dict=True)
    mc_list = sorted(k[0] for k in req_by_mc.keys())

    parts: list[pl.DataFrame] = []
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
        base_by_reg = base_by_mc[(mc_id,)].partition_by(["region_id"], as_dict=True)

        for (reg_id,), reg_req in sorted(req_by_reg.items(), key=lambda x: x[0][0]):
            reg_hist = hist_by_reg.get((reg_id,), pl.DataFrame(schema=EMPTY_REG_SCHEMA))
            active_reg = cat_by_reg[(reg_id,)]
            blocked_reg = blocked_all.join(reg_req.select("user_id").unique(), on="user_id", how="semi")
            base_reg = base_by_reg[(reg_id,)]
            parts.append(
                _process_region_u2u(reg_req, reg_hist, active_reg, blocked_reg, base_reg, cutoff_us, max_new_per_req))

        if idx % 9 == 0 or idx == len(mc_list):
            print(f"  [u2u {tag}] microcats {idx}/{len(mc_list)} done ({time.time() - t0:.1f}s)")

    out = pl.concat(parts).sort(["req_idx", "item_id"])
    out.write_parquet(out_path)
    n_new = int(out["is_new_u2u"].sum())
    print(
        f"Saved {out_path.name}: {len(out):,} rows ({len(out) / len(requests_df):.1f}/req, "
        f"+{n_new / len(requests_df):.1f} new u2u/req) in {time.time() - t0:.1f}s"
    )
    return out


def _evaluate_val_u2u(val_u2u: pl.DataFrame, val_req: pl.DataFrame, val_tgt: pl.DataFrame) -> None:
    warm_items = (
        pl.scan_parquet(HISTORY_PATH)
        .filter(pl.col("event_time_offset_us") <= VAL_CUTOFF_US)
        .select("item_id")
        .unique()
        .collect()
    )
    base_only = val_u2u.filter(pl.col("is_new_u2u") == 0).select("req_idx", "item_id").with_columns(
        pl.lit(1, dtype=pl.UInt16).alias("rank")
    )
    with_new = val_u2u.select("req_idx", "item_id").with_columns(pl.lit(1, dtype=pl.UInt16).alias("rank"))

    m_base = evaluate_predictions(base_only, val_tgt, val_req, k_ndcg=10, k_recalls=(250,), warm_items=warm_items)
    m_new = evaluate_predictions(with_new, val_tgt, val_req, k_ndcg=10, k_recalls=(250,), warm_items=warm_items)
    print("\n=== POOL RECALL GAIN (v2 vs v2 + self-loop-free U2U) ===")
    print(f"  v2 pool      | Recall={m_base['Recall@250']:.5f} | warm_only={m_base['Recall@250_warm_only']:.5f}")
    print(f"  v2 + U2U     | Recall={m_new['Recall@250']:.5f} | warm_only={m_new['Recall@250_warm_only']:.5f}")
    print(
        f"  delta        | +{m_new['Recall@250'] - m_base['Recall@250']:.5f} | "
        f"warm +{m_new['Recall@250_warm_only'] - m_base['Recall@250_warm_only']:.5f}"
    )

    print("\n=== SOLO SELF-LOOP-FREE U2U SIGNALS (on val pool) ===")
    for col in ("u2u_g1", "u2u_g2", "u2u_g3", "u2u_int", "u2u_msg_w", "u2u_rec_g2", "u2u_rec_int", "u2u_from_msg",
                "u2u_from_fav"):
        sub = val_u2u.filter(pl.col(col) > 0.0).select("req_idx", "item_id", col)
        ranked = _top_k_with_rank(sub, ["req_idx"], col, "rank", 100)
        m = evaluate_predictions(ranked.select("req_idx", "item_id", "rank"), val_tgt, val_req, k_ndcg=10,
                                 k_recalls=(10, 100))
        print(
            f"  {col:<14} | NDCG@10={m['NDCG@10']:.5f} | user_macro={m['NDCG@10_user_macro']:.5f} | "
            f"Recall@10={m['Recall@10']:.5f} | Recall@100={m['Recall@100']:.5f}"
        )


def _v12_segment_diagnostics(val_req: pl.DataFrame, val_tgt: pl.DataFrame) -> None:
    p_bin = ARTIFACTS_DIR / "val_preds_lgb_bin_v2_4d_unif30.parquet"
    p_rank = ARTIFACTS_DIR / "val_preds_lgb_rank_v2_4d_unif30.parquet"
    p_xe = ARTIFACTS_DIR / "val_preds_lgb_xendcg_v2_4d_unif30.parquet"
    if not (p_bin.exists() and p_rank.exists() and p_xe.exists()):
        return

    def _z(path, alias):
        return pl.read_parquet(path).select(
            "req_idx",
            "item_id",
            ((pl.col("score") - pl.col("score").mean().over("req_idx")) / (
                    pl.col("score").std().over("req_idx").fill_null(0.0) + 1e-6)).alias(alias),
        )

    blend = (
        _z(p_bin, "z0")
        .join(_z(p_rank, "z1"), on=["req_idx", "item_id"], how="inner")
        .join(_z(p_xe, "z2"), on=["req_idx", "item_id"], how="inner")
        .select("req_idx", "item_id", (0.6 * pl.col("z0") + 0.2 * pl.col("z1") + 0.2 * pl.col("z2")).alias("score"))
    )
    ranked = _top_k_with_rank(blend, ["req_idx"], "score", "rank", 100)

    req_cnt = val_req.with_columns(pl.len().over("user_id").alias("u_reqs"))
    print("\n=== v1.2 DIAGNOSTICS BY REQUESTS PER USER ===")
    for label, cond in [("1 req", pl.col("u_reqs") == 1), ("2-3 reqs", pl.col("u_reqs").is_between(2, 3)),
                        ("4-10 reqs", pl.col("u_reqs").is_between(4, 10)), ("11+ reqs", pl.col("u_reqs") >= 11)]:
        sub_req = req_cnt.filter(cond)
        sub_tgt = val_tgt.join(sub_req.select("req_idx"), on="req_idx", how="semi")
        sub_pred = ranked.join(sub_req.select("req_idx"), on="req_idx", how="semi")
        m = evaluate_predictions(sub_pred.select("req_idx", "item_id", "rank"), sub_tgt, sub_req, k_ndcg=10,
                                 k_recalls=(10, 100))
        print(
            f"  {label:<10} (n={len(sub_req):5,}) | NDCG@10={m['NDCG@10']:.5f} | "
            f"Recall@10={m['Recall@10']:.5f} | Recall@100={m['Recall@100']:.5f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Build U2U cache for train, val, and test splits")
    parser.add_argument("--force", action="store_true", help="Rebuild existing cached files")
    args = parser.parse_args()

    prepare_data()
    val_req, val_tgt = load_or_create_val_split()
    val_u2u = build_u2u_for_split("val", val_req, VAL_CUTOFF_US, force=args.force)
    _evaluate_val_u2u(val_u2u, val_req, val_tgt)
    _v12_segment_diagnostics(val_req, val_tgt)

    if args.all:
        for h in TRAIN_CUTOFF_HOURS:
            tag = f"train_m{abs(h)}"
            req_df = pl.read_parquet(ARTIFACTS_DIR / f"{tag}_requests.parquet")
            build_u2u_for_split(tag, req_df, h * US_IN_HOUR, force=args.force)
        test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
        build_u2u_for_split("test", test_req, TEST_CUTOFF_US, force=args.force)


if __name__ == "__main__":
    main()
