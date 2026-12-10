import numpy as np
import polars as pl


def _idcg_lookup(k: int) -> np.ndarray:
    """Предрасчёт IDCG@k для |R_q| = 0..k."""
    discounts = 1.0 / np.log2(np.arange(1, k + 1) + 1.0)
    cumsum = np.cumsum(discounts)
    return np.concatenate([[1.0], cumsum])  # индекс 0 не используется (делим только при |R_q|>=1)


def evaluate_predictions(
        preds_df: pl.DataFrame,
        targets_df: pl.DataFrame,
        requests_df: pl.DataFrame,
        k_ndcg: int = 10,
        k_recalls: tuple[int, ...] = (10, 100),
        warm_items: pl.DataFrame | None = None,
) -> dict[str, float]:
    """
    preds_df:   [req_idx, item_id, rank] (rank начинается с 1)
    targets_df: [req_idx, item_id] (уникальные валидные пары для оценки)
    requests_df:[req_idx] (все запросы с |R_q| >= 1)
    """
    n_queries = len(requests_df)
    if n_queries == 0:
        raise ValueError("requests_df is empty")

    # |R_q| для каждого запроса
    rq_sizes = (
        targets_df.group_by("req_idx")
        .agg(pl.len().alias("n_rel"))
    )
    base = requests_df.select("req_idx").join(rq_sizes, on="req_idx", how="left").with_columns(
        pl.col("n_rel").fill_null(0)
    )

    # Пересечение предсказаний и таргетов
    hits = preds_df.join(targets_df, on=["req_idx", "item_id"], how="inner")

    #  NDCG@k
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
    idcg_arr = idcg_table[n_rel_clipped]
    dcg_arr = eval_df["dcg"].to_numpy()

    ndcg_at_k = float(np.mean(dcg_arr / idcg_arr))
    results: dict[str, float] = {f"NDCG@{k_ndcg}": ndcg_at_k}

    #  Recall@K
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

    #  Диагностика: Recall@100 только по warm-таргетам (которые уже встречались в истории)
    if warm_items is not None:
        warm_targets = targets_df.join(warm_items.select("item_id"), on="item_id", how="semi")
        warm_rq = warm_targets.group_by("req_idx").agg(pl.len().alias("n_rel_warm"))
        k_max = max(k_recalls)
        warm_hits = (
            preds_df.filter(pl.col("rank") <= k_max)
            .join(warm_targets, on=["req_idx", "item_id"], how="inner")
            .group_by("req_idx")
            .agg(pl.len().alias("n_hits_warm"))
        )
        w_df = warm_rq.join(warm_hits, on="req_idx", how="left").with_columns(
            (pl.col("n_hits_warm").fill_null(0) / pl.col("n_rel_warm")).alias("recall_warm")
        )
        results[f"Recall@{k_max}_warm_only"] = float(w_df["recall_warm"].mean())

    return results
