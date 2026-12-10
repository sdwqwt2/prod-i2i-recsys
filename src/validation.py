from pathlib import Path
import polars as pl
from src.config import (
    ANCHOR_WINDOW_HOURS,
    ARTIFACTS_DIR,
    CATALOG_PATH,
    HISTORY_PATH,
    REQUESTS_PATH,
    TARGET_WINDOW_HOURS,
    US_IN_HOUR,
    VAL_CUTOFF_US,
)


def build_time_split(
        cutoff_us: int,
        catalog_lf: pl.LazyFrame,
        history_lf: pl.LazyFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Строит зеркальный к тесту сплит для заданной временной отсечки cutoff_us:
      - История (фичи): event_time_offset_us <= cutoff_us
      - Якоря (запросы): view в [cutoff_us - 6h, cutoff_us] по активным айтемам
      - Таргет R_q: first_text_message в (cutoff_us, cutoff_us + 24h] по активным айтемам
        той же (microcat_id, region_id), != anchor_item_id, и без first_text_message <= cutoff_us.
    Возвращает (val_requests_df, val_targets_df).
    """
    anchor_start_us = cutoff_us - ANCHOR_WINDOW_HOURS * US_IN_HOUR
    target_end_us = cutoff_us + TARGET_WINDOW_HOURS * US_IN_HOUR

    active_cat = catalog_lf.filter(pl.col("region_id").is_not_null())

    # 1. Будущие первые контакты в (cutoff_us, cutoff_us + 24h]
    future_msgs = (
        history_lf.filter(
            (pl.col("event_time_offset_us") > cutoff_us)
            & (pl.col("event_time_offset_us") <= target_end_us)
            & (pl.col("event_type") == "first_text_message")
        )
        .select("user_id", "item_id")
        .unique()
        .join(active_cat.select("item_id", "microcat_id", "region_id"), on="item_id", how="inner")
    )

    # Исключаем пары, по которым покупатель уже писал ДО отсечки
    past_msgs = (
        history_lf.filter(
            (pl.col("event_time_offset_us") <= cutoff_us)
            & (pl.col("event_type") == "first_text_message")
        )
        .select("user_id", "item_id")
        .unique()
    )
    valid_targets = future_msgs.join(past_msgs, on=["user_id", "item_id"], how="anti").collect()

    # 2. Кандидаты на опорные просмотры (якоря) в [cutoff_us - 6h, cutoff_us]
    target_users = valid_targets.select("user_id").unique().lazy()
    anchor_views = (
        history_lf.filter(
            (pl.col("event_time_offset_us") >= anchor_start_us)
            & (pl.col("event_time_offset_us") <= cutoff_us)
            & (pl.col("event_type") == "view")
        )
        .join(target_users, on="user_id", how="semi")
        .select(
            "user_id",
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("event_time_offset_us").alias("anchor_view_offset_us"),
        )
        .join(
            active_cat.select(
                pl.col("item_id").alias("anchor_item_id"),
                "microcat_id",
                "region_id",
            ),
            on="anchor_item_id",
            how="inner",
        )
        .sort("anchor_view_offset_us")
        .group_by(["user_id", "anchor_item_id", "microcat_id", "region_id"])
        .agg(pl.col("anchor_view_offset_us").last())
        .collect()
    )

    # 3. Связываем якоря и таргеты той же (microcat_id, region_id), исключая сам якорь
    pairs = anchor_views.join(
        valid_targets,
        on=["user_id", "microcat_id", "region_id"],
        how="inner",
    ).filter(pl.col("item_id") != pl.col("anchor_item_id"))

    requests_df = (
        pairs.select("user_id", "anchor_item_id", "anchor_view_offset_us")
        .unique()
        .sort(["user_id", "anchor_item_id"])
        .with_row_index("req_idx")
        .with_columns(
            pl.format("r_{}_{}", pl.col("user_id"), pl.col("anchor_item_id")).alias("request_id")
        )
        .select("req_idx", "request_id", "user_id", "anchor_item_id", "anchor_view_offset_us")
    )

    targets_df = (
        pairs.select("user_id", "anchor_item_id", "item_id")
        .unique()
        .join(requests_df.select("req_idx", "user_id", "anchor_item_id"), on=["user_id", "anchor_item_id"], how="inner")
        .select("req_idx", "item_id")
        .sort(["req_idx", "item_id"])
    )

    return requests_df, targets_df


def load_or_create_val_split(cache_dir: Path = ARTIFACTS_DIR) -> tuple[pl.DataFrame, pl.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    req_path = cache_dir / "val_requests.parquet"
    tgt_path = cache_dir / "val_targets.parquet"

    if req_path.exists() and tgt_path.exists():
        return pl.read_parquet(req_path), pl.read_parquet(tgt_path)

    cat_lf = pl.scan_parquet(CATALOG_PATH)
    hist_lf = pl.scan_parquet(HISTORY_PATH)
    val_req, val_tgt = build_time_split(VAL_CUTOFF_US, cat_lf, hist_lf)
    val_req.write_parquet(req_path)
    val_tgt.write_parquet(tgt_path)
    return val_req, val_tgt


if __name__ == "__main__":
    val_req, val_tgt = load_or_create_val_split()
    test_req = pl.read_parquet(REQUESTS_PATH)

    print(f"Val requests: {len(val_req):,} | Val targets: {len(val_tgt):,}")
    for name, df in [("TEST requests/user", test_req), ("VAL requests/user", val_req)]:
        per_u = df.group_by("user_id").len()
        stats = per_u.select(
            pl.col("len").min().alias("min"),
            pl.col("len").median().alias("p50"),
            pl.col("len").quantile(0.9).alias("p90"),
            pl.col("len").quantile(0.99).alias("p99"),
            pl.col("len").max().alias("max"),
        ).to_dicts()[0]
        print(f"{name}: {stats}")
