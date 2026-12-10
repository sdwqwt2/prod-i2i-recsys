from pathlib import Path
import polars as pl

DATA_DIR = Path("data/")

US_IN_HOUR = 1_000_000 * 3600
US_IN_DAY = US_IN_HOUR * 24


def file_info(path: Path) -> None:
    size_mb = path.stat().st_size / (1024 * 1024)
    lf = pl.scan_parquet(path)
    schema = lf.collect_schema()
    n_rows = lf.select(pl.len()).collect().item()
    print(f"\n=== {path.name} ({size_mb:.1f} MB | {n_rows:,} rows) ===")
    print("Schema:", dict(schema))
    nulls = lf.null_count().collect().to_dicts()[0]
    print("Nulls:", {k: v for k, v in nulls.items() if v > 0} or "None")


def main() -> None:
    cat_path = DATA_DIR / "catalog.parquet"
    hist_path = DATA_DIR / "history.parquet"
    req_path = DATA_DIR / "requests.parquet"

    for p in (cat_path, hist_path, req_path):
        file_info(p)

    cat = pl.scan_parquet(cat_path)
    hist = pl.scan_parquet(hist_path)
    req = pl.scan_parquet(req_path)

    print("\n=== UNIQUES ===")
    print("Catalog:", cat.select(
        pl.col("item_id").n_unique().alias("items"),
        pl.col("microcat_id").n_unique().alias("microcats"),
        pl.col("region_id").n_unique().alias("regions"),
        pl.col("location_id").n_unique().alias("locations"),
    ).collect().to_dicts()[0])

    print("History:", hist.select(
        pl.col("user_id").n_unique().alias("users"),
        pl.col("item_id").n_unique().alias("items"),
        pl.col("microcat_id").n_unique().alias("microcats"),
        pl.col("region_id").n_unique().alias("regions"),
    ).collect().to_dicts()[0])

    print("Requests:", req.select(
        pl.col("request_id").n_unique().alias("requests"),
        pl.col("user_id").n_unique().alias("users"),
        pl.col("anchor_item_id").n_unique().alias("anchors"),
    ).collect().to_dicts()[0])

    print("\n=== EVENT TYPES IN HISTORY ===")
    print(hist.group_by("event_type").len().sort("len", descending=True).collect())

    print("\n=== TIME RANGES (in hours relative to 0) ===")
    for name, lf, col in [
        ("history.event_time_offset_us", hist, "event_time_offset_us"),
        ("requests.anchor_view_offset_us", req, "anchor_view_offset_us"),
    ]:
        stats = lf.select(
            (pl.col(col).min() / US_IN_HOUR).alias("min_h"),
            (pl.col(col).quantile(0.01) / US_IN_HOUR).alias("p01_h"),
            (pl.col(col).median() / US_IN_HOUR).alias("p50_h"),
            (pl.col(col).quantile(0.99) / US_IN_HOUR).alias("p99_h"),
            (pl.col(col).max() / US_IN_HOUR).alias("max_h"),
        ).collect().to_dicts()[0]
        span_days = (stats["max_h"] - stats["min_h"]) / 24.0
        print(f"{name}: { {k: round(v, 2) for k, v in stats.items()} } | span={span_days:.2f} days")

    print("\n=== OVERLAPS & COLD START ===")
    n_req = req.select(pl.len()).collect().item()
    req_users_in_hist = req.join(hist.select("user_id").unique(), on="user_id", how="semi").select(
        pl.len()).collect().item()
    req_anchors_in_cat = req.join(cat.select("item_id").unique(), left_on="anchor_item_id", right_on="item_id",
                                  how="semi").select(pl.len()).collect().item()
    req_anchors_in_hist = req.join(hist.select("item_id").unique(), left_on="anchor_item_id", right_on="item_id",
                                   how="semi").select(pl.len()).collect().item()

    # Есть ли ровно событие (user_id, anchor_item_id, anchor_view_offset_us) внутри history?
    exact_anchor_in_hist = req.join(
        hist.select("user_id", "item_id", "event_time_offset_us"),
        left_on=["user_id", "anchor_item_id", "anchor_view_offset_us"],
        right_on=["user_id", "item_id", "event_time_offset_us"],
        how="semi",
    ).select(pl.len()).collect().item()

    # Сколько уникальных айтемов истории активны (есть в каталоге)
    hist_items = hist.select("item_id").unique()
    n_hist_items = hist_items.select(pl.len()).collect().item()
    active_hist_items = hist_items.join(cat.select("item_id").unique(), on="item_id", how="semi").select(
        pl.len()).collect().item()

    print(f"req users in history:          {req_users_in_hist:,} / {n_req:,} ({req_users_in_hist / n_req:.1%})")
    print(f"req anchors in catalog:        {req_anchors_in_cat:,} / {n_req:,} ({req_anchors_in_cat / n_req:.1%})")
    print(f"req anchors in history:        {req_anchors_in_hist:,} / {n_req:,} ({req_anchors_in_hist / n_req:.1%})")
    print(f"exact anchor event in history: {exact_anchor_in_hist:,} / {n_req:,} ({exact_anchor_in_hist / n_req:.1%})")
    print(
        f"history items in catalog:      {active_hist_items:,} / {n_hist_items:,} ({active_hist_items / n_hist_items:.1%})")

    print("\n=== CANDIDATE POOL SIZE PER (microcat_id, region_id) FOR REQUESTS ===")
    bucket_sizes = cat.group_by(["microcat_id", "region_id"]).agg(pl.len().alias("pool_size"))
    req_with_meta = req.join(
        cat.select(["item_id", "microcat_id", "region_id"]),
        left_on="anchor_item_id",
        right_on="item_id",
        how="left",
    ).join(bucket_sizes, on=["microcat_id", "region_id"], how="left")

    print(req_with_meta.select(
        pl.col("pool_size").min().alias("min"),
        pl.col("pool_size").quantile(0.1).alias("p10"),
        pl.col("pool_size").median().alias("p50"),
        pl.col("pool_size").quantile(0.9).alias("p90"),
        pl.col("pool_size").max().alias("max"),
        (pl.col("pool_size").is_null()).sum().alias("null_meta"),
        (pl.col("pool_size") <= 1).sum().alias("only_anchor_or_empty"),
    ).collect())

    print("\n=== SAMPLE ROWS (requests) ===")
    print(req.head(5).collect())


if __name__ == "__main__":
    main()
