import time
import polars as pl
from src.config import (
    CATALOG_PATH,
    HISTORY_PATH,
    OUTPUTS_DIR,
    REQUESTS_PATH,
    TEST_CUTOFF_US,
    US_IN_HOUR,
    VAL_CUTOFF_US,
)
from src.metrics import evaluate_predictions
from src.validation import load_or_create_val_split


def predict_baseline(
        requests_df: pl.DataFrame,
        catalog_lf: pl.LazyFrame,
        history_lf: pl.LazyFrame,
        cutoff_us: int,
        top_k: int = 100,
        pop_window_hours: int = 72,
        half_life_hours: float = 18.0,
) -> pl.DataFrame:
    """
    Возвращает DataFrame [req_idx, item_id, score, rank] (до top_k кандидатов на запрос).
    Строго использует только события с event_time_offset_us <= cutoff_us.
    """
    active_cat = catalog_lf.filter(pl.col("region_id").is_not_null())
    hist_past = history_lf.filter(pl.col("event_time_offset_us") <= cutoff_us)

    # Присоединяем метаданные опорного объявления
    req_meta = (
        requests_df.select("req_idx", "user_id", "anchor_item_id", "anchor_view_offset_us")
        .join(
            active_cat.select(
                pl.col("item_id").alias("anchor_item_id"),
                "microcat_id",
                "region_id",
                pl.col("location_id").alias("anchor_location_id"),
            ).collect(),
            on="anchor_item_id",
            how="left",
        )
    )
    req_users_lf = req_meta.select("user_id").unique().lazy()

    # История только по пользователям из requests (сильно экономит RAM и время)
    user_hist = (
        hist_past.join(req_users_lf, on="user_id", how="semi")
        .select("user_id", "item_id", "event_type", "event_time_offset_us")
        .collect()
    )

    # Пары (user_id, item_id), по которым юзер уже писал продавцу -> запрещены к рекомендации
    blocked_pairs = (
        user_hist.filter(pl.col("event_type") == "first_text_message")
        .select("user_id", "item_id")
        .unique()
    )

    #  TIER 3: User Personal Funnel (просмотренные и избранные объявления юзера) 
    user_items_agg = (
        user_hist.filter(pl.col("event_type") != "first_text_message")
        .group_by(["user_id", "item_id"])
        .agg(
            (pl.col("event_type") == "favorite").any().cast(pl.Float32).alias("has_fav"),
            (pl.col("event_type") == "view").sum().cast(pl.Float32).alias("n_views"),
            pl.col("event_time_offset_us").max().alias("last_ts"),
        )
    )

    # Оставляем только активные объявления из каталога
    user_active_items = (
        user_items_agg.lazy()
        .join(active_cat.select("item_id", "microcat_id", "region_id", "location_id"), on="item_id", how="inner")
        .collect()
    )

    cand_funnel = (
        req_meta.join(user_active_items, on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(blocked_pairs, on=["user_id", "item_id"], how="anti")
        .with_columns(
            (pl.col("location_id") == pl.col("anchor_location_id")).cast(pl.Float32).alias("same_loc"),
            ((cutoff_us - pl.col("last_ts")).clip(lower_bound=0) / US_IN_HOUR).cast(pl.Float32).alias("hours_ago"),
        )
        .with_columns(
            (
                    1000.0
                    + pl.col("has_fav") * 250.0
                    + pl.col("same_loc") * 120.0
                    + (1.0 / (1.0 + pl.col("hours_ago") / 6.0)) * 80.0
                    + pl.col("n_views").log1p() * 15.0
            ).cast(pl.Float32).alias("score")
        )
        .select("req_idx", "item_id", "score")
        .sort(["req_idx", "score", "item_id"], descending=[False, True, False])
        .group_by("req_idx", maintain_order=True)
        .head(top_k)
    )

    #  TIER 2 & 1: Свежая взвешенная популярность за последние pop_window_hours 
    pop_start_us = cutoff_us - pop_window_hours * US_IN_HOUR
    decay_coeff = -0.69314718 / half_life_hours  # ln(0.5) / half_life

    recent_pop = (
        hist_past.filter(pl.col("event_time_offset_us") > pop_start_us)
        .with_columns(
            pl.when(pl.col("event_type") == "first_text_message")
            .then(5.0)
            .when(pl.col("event_type") == "favorite")
            .then(3.0)
            .otherwise(1.0)
            .alias("ev_w"),
            (((cutoff_us - pl.col("event_time_offset_us")) / US_IN_HOUR) * decay_coeff).exp().alias("time_w"),
        )
        .group_by("item_id")
        .agg((pl.col("ev_w") * pl.col("time_w")).sum().cast(pl.Float32).alias("pop_score"))
        .join(active_cat.select("item_id", "microcat_id", "region_id", "location_id"), on="item_id", how="inner")
        .collect()
    )

    # Берём только нужные бакеты (чтобы не хранить лишнего)
    needed_loc = req_meta.select("microcat_id", "region_id", pl.col("anchor_location_id").alias("location_id")).unique()
    needed_reg = req_meta.select("microcat_id", "region_id").unique()

    top_loc = (
        recent_pop.join(needed_loc, on=["microcat_id", "region_id", "location_id"], how="semi")
        .sort(["microcat_id", "region_id", "location_id", "pop_score", "item_id"],
              descending=[False, False, False, True, False])
        .group_by(["microcat_id", "region_id", "location_id"], maintain_order=True)
        .head(top_k)
        .with_columns(
            (pl.int_range(pl.len()).over(["microcat_id", "region_id", "location_id"])).alias("pop_rank")
        )
        .with_columns((500.0 - pl.col("pop_rank")).cast(pl.Float32).alias("score"))
        .select("microcat_id", "region_id", "location_id", "item_id", "score")
    )

    cand_loc = (
        req_meta.select("req_idx", "user_id", "anchor_item_id", "microcat_id", "region_id",
                        pl.col("anchor_location_id").alias("location_id"))
        .join(top_loc, on=["microcat_id", "region_id", "location_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(blocked_pairs, on=["user_id", "item_id"], how="anti")
        .select("req_idx", "item_id", "score")
    )

    top_reg = (
        recent_pop.join(needed_reg, on=["microcat_id", "region_id"], how="semi")
        .sort(["microcat_id", "region_id", "pop_score", "item_id"], descending=[False, False, True, False])
        .group_by(["microcat_id", "region_id"], maintain_order=True)
        .head(top_k)
        .with_columns(
            (pl.int_range(pl.len()).over(["microcat_id", "region_id"])).alias("pop_rank")
        )
        .with_columns((250.0 - pl.col("pop_rank")).cast(pl.Float32).alias("score"))
        .select("microcat_id", "region_id", "item_id", "score")
    )

    cand_reg = (
        req_meta.select("req_idx", "user_id", "anchor_item_id", "microcat_id", "region_id")
        .join(top_reg, on=["microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(blocked_pairs, on=["user_id", "item_id"], how="anti")
        .select("req_idx", "item_id", "score")
    )

    #  TIER 0: Catalog Fallback (для редких бакетов без недавних событий) 
    cat_fallback_reg = (
        active_cat.select("microcat_id", "region_id", "item_id")
        .join(needed_reg.lazy(), on=["microcat_id", "region_id"], how="semi")
        .sort(["microcat_id", "region_id", "item_id"])
        .group_by(["microcat_id", "region_id"], maintain_order=True)
        .head(20)
        .collect()
        .with_columns(
            (20.0 - pl.int_range(pl.len()).over(["microcat_id", "region_id"])).cast(pl.Float32).alias("score")
        )
    )

    cand_fallback = (
        req_meta.select("req_idx", "user_id", "anchor_item_id", "microcat_id", "region_id")
        .join(cat_fallback_reg, on=["microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(blocked_pairs, on=["user_id", "item_id"], how="anti")
        .select("req_idx", "item_id", "score")
    )

    #  Объединение, дедупликация и финальная сортировка 
    # Если айтем пришёл из нескольких источников (например, User Funnel + Top Location),
    # max сохраняет приоритет тира, а + 1e-3 * sum даёт мягкий бонус за пересечение.
    merged = (
        pl.concat([cand_funnel, cand_loc, cand_reg, cand_fallback])
        .group_by(["req_idx", "item_id"])
        .agg((pl.col("score").max() + pl.col("score").sum() * 1e-3).cast(pl.Float32).alias("score"))
        .sort(["req_idx", "score", "item_id"], descending=[False, True, False])
        .group_by("req_idx", maintain_order=True)
        .head(top_k)
        .with_columns((pl.int_range(pl.len()).over("req_idx") + 1).cast(pl.UInt16).alias("rank"))
    )
    return merged


def save_submission(preds_df: pl.DataFrame, test_requests_df: pl.DataFrame, out_path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    top10 = (
        preds_df.filter(pl.col("rank") <= 10)
        .sort(["req_idx", "rank"])
        .group_by("req_idx", maintain_order=True)
        .agg(pl.col("item_id").cast(pl.String).str.join(" ").alias("item_ids"))
    )
    sub = (
        test_requests_df.select("req_idx", "request_id")
        .join(top10, on="req_idx", how="left")
        .with_columns(pl.col("item_ids").fill_null(""))
        .select("request_id", "item_ids")
    )
    sub.write_csv(out_path)
    print(f"Saved submission to {out_path} ({len(sub):,} rows)")


def main() -> None:
    cat_lf = pl.scan_parquet(CATALOG_PATH)
    hist_lf = pl.scan_parquet(HISTORY_PATH)

    # 1. Валидация
    t0 = time.time()
    val_req, val_tgt = load_or_create_val_split()
    val_preds = predict_baseline(val_req, cat_lf, hist_lf, cutoff_us=VAL_CUTOFF_US, top_k=100)

    warm_items = (
        hist_lf.filter(pl.col("event_time_offset_us") <= VAL_CUTOFF_US)
        .select("item_id")
        .unique()
        .collect()
    )
    metrics = evaluate_predictions(val_preds, val_tgt, val_req, warm_items=warm_items)
    print(f"\n=== BASELINE v0 VAL METRICS ({time.time() - t0:.1f}s) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.5f}")

    # 2. Предикт для теста
    t1 = time.time()
    test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
    test_preds = predict_baseline(test_req, cat_lf, hist_lf, cutoff_us=TEST_CUTOFF_US, top_k=10)
    save_submission(test_preds, test_req, OUTPUTS_DIR / "answer.csv")
    print(f"Test inference finished in {time.time() - t1:.1f}s")


if __name__ == "__main__":
    main()
