import numpy as np
import polars as pl


def _idcg_lookup(k: int) -> np.ndarray:
    """Предрасчёт IDCG@k для |R_q| = 0..k."""
    discounts = 1.0 / np.log2(np.arange(1, k + 1) + 1.0)
    return np.concatenate([[1.0], np.cumsum(discounts)])


def evaluate_predictions(
        preds_df: pl.DataFrame,
        targets_df: pl.DataFrame,
        requests_df: pl.DataFrame,
        k_ndcg: int = 10,
        k_recalls: tuple[int, ...] = (10, 100),
        warm_items: pl.DataFrame | None = None,
) -> dict[str, float]:
    """
    preds_df:    [req_idx, item_id, rank] (rank начинается с 1)
    targets_df:  [req_idx, item_id] (уникальные валидные пары для оценки)
    requests_df: [req_idx] (+ опционально user_id для user-macro NDCG)
    """
    if len(requests_df) == 0:
        raise ValueError("requests_df is empty")

    has_user = "user_id" in requests_df.columns
    req_cols = ["req_idx", "user_id"] if has_user else ["req_idx"]

    rq_sizes = targets_df.group_by("req_idx").agg(pl.len().alias("n_rel"))
    base = requests_df.select(req_cols).join(rq_sizes, on="req_idx", how="left").with_columns(
        pl.col("n_rel").fill_null(0)
    )

    hits = preds_df.join(targets_df, on=["req_idx", "item_id"], how="inner")

    dcg_per_q = (
        hits.filter(pl.col("rank") <= k_ndcg)
        .with_columns((1.0 / (pl.col("rank") + 1).log(base=2)).alias("dcg_term"))
        .group_by("req_idx")
        .agg(pl.col("dcg_term").sum().alias("dcg"))
    )

    eval_df = base.join(dcg_per_q, on="req_idx", how="left").with_columns(
        pl.col("dcg").fill_null(0.0)
    )

    idcg_table = _idcg_lookup(k_ndcg)
    n_rel_clipped = np.minimum(eval_df["n_rel"].to_numpy(), k_ndcg)
    ndcg_arr = eval_df["dcg"].to_numpy() / idcg_table[n_rel_clipped]

    results: dict[str, float] = {f"NDCG@{k_ndcg}": float(np.mean(ndcg_arr))}

    if has_user:
        user_macro = (
            eval_df.select("user_id")
            .with_columns(pl.Series("ndcg", ndcg_arr))
            .group_by("user_id")
            .agg(pl.col("ndcg").mean())
            .select(pl.col("ndcg").mean())
            .item()
        )
        results[f"NDCG@{k_ndcg}_user_macro"] = float(user_macro)

    for k in k_recalls:
        hits_k = (
            hits.filter(pl.col("rank") <= k)
            .group_by("req_idx")
            .agg(pl.len().alias("n_hits"))
        )
        r_df = base.join(hits_k, on="req_idx", how="left").with_columns(
            (pl.col("n_hits").fill_null(0) / pl.col("n_rel")).alias("recall")
        )
        results[f"Recall@{k}"] = float(r_df["recall"].mean())

    if warm_items is not None:
        warm_targets = targets_df.join(warm_items.select("item_id"), on="item_id", how="semi")
        warm_rq = warm_targets.group_by("req_idx").agg(pl.len().alias("n_rel_warm"))
        for k in k_recalls:
            if k < 100:
                continue
            warm_hits = (
                preds_df.filter(pl.col("rank") <= k)
                .join(warm_targets, on=["req_idx", "item_id"], how="inner")
                .group_by("req_idx")
                .agg(pl.len().alias("n_hits_warm"))
            )
            w_df = warm_rq.join(warm_hits, on="req_idx", how="left").with_columns(
                (pl.col("n_hits_warm").fill_null(0) / pl.col("n_rel_warm")).alias("recall_warm")
            )
            results[f"Recall@{k}_warm_only"] = float(w_df["recall_warm"].mean())

    return results


def evaluate_generator_ablation(
        cands_df: pl.DataFrame,
        targets_df: pl.DataFrame,
        requests_df: pl.DataFrame,
        source_names: list[str],
        k: int = 100,
) -> list[tuple[str, float, float]]:
    """Считает индивидуальный Recall@k и среднее число кандидатов на запрос по каждому источнику."""
    n_req = len(requests_df)
    rq_sizes = targets_df.group_by("req_idx").agg(pl.len().alias("n_rel"))
    base = requests_df.select("req_idx").join(rq_sizes, on="req_idx", how="left")

    rows: list[tuple[str, float, float]] = []
    for name in source_names:
        r_col = f"r_{name}"
        if r_col not in cands_df.columns:
            continue
        sub = cands_df.filter(pl.col(r_col) <= k).select("req_idx", "item_id")
        avg_cnt = len(sub) / n_req
        hits = (
            sub.join(targets_df, on=["req_idx", "item_id"], how="inner")
            .group_by("req_idx")
            .agg(pl.len().alias("n_hits"))
        )
        rec = (
            base.join(hits, on="req_idx", how="left")
            .select((pl.col("n_hits").fill_null(0) / pl.col("n_rel")).mean())
            .item()
        )
        rows.append((name, float(rec), float(avg_cnt)))
    return rows
