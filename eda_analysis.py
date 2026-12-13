from pathlib import Path
import polars as pl

DATA_DIR = Path("data/")
US_IN_HOUR = 1_000_000 * 3600


def main() -> None:
    cat = pl.scan_parquet(DATA_DIR / "catalog.parquet")
    hist = pl.scan_parquet(DATA_DIR / "history.parquet")
    req = pl.scan_parquet(DATA_DIR / "requests.parquet")

    # 1. Проверка уникальности item_id в catalog и совпадения типов событий якорей
    cat_rows = cat.select(pl.len()).collect().item()
    cat_uniq = cat.select(pl.col("item_id").n_unique()).collect().item()
    print(f"Catalog rows={cat_rows:,}, unique item_id={cat_uniq:,}, duplicates={cat_rows - cat_uniq:,}")

    anchor_events = req.join(
        hist.select("user_id", "item_id", "event_time_offset_us", "event_type"),
        left_on=["user_id", "anchor_item_id", "anchor_view_offset_us"],
        right_on=["user_id", "item_id", "event_time_offset_us"],
        how="left",
    )
    print("\n=== REQUEST ANCHOR EVENT TYPES ===")
    print(anchor_events.group_by("event_type").len().collect())

    print("\n=== REQUESTS PER USER / DUPLICATE (user, anchor) ===")
    print(req.select(
        pl.len().alias("total_req"),
        pl.struct(["user_id", "anchor_item_id"]).n_unique().alias("uniq_user_anchor"),
        pl.col("user_id").n_unique().alias("uniq_users"),
    ).collect())

    # Сколько в среднем событий у request-юзера в последние 6 часов и после anchor_view_offset_us?
    req_users = req.select("user_id").unique()
    hist_req_u = hist.join(req_users, on="user_id", how="semi").filter(
        pl.col("event_time_offset_us") >= -6 * US_IN_HOUR
    )
    print("\n=== REQUEST USERS ACTIVITY IN LAST 6 HOURS ===")
    print(hist_req_u.group_by("event_type").len().collect())

    # 2. Симулируем валидационный срез: T_val = -24h
    # История до -24h, таргет-окно (-24h, 0h], кандидаты на якоря в [-30h, -24h]
    t_val = -24 * US_IN_HOUR
    t_anchor_start = -30 * US_IN_HOUR

    active_cat = cat.filter(pl.col("region_id").is_not_null())

    # Целевые first_text_message в (-24h, 0h], активные в каталоге
    future_msgs = (
        hist.filter(
            (pl.col("event_time_offset_us") > t_val)
            & (pl.col("event_type") == "first_text_message")
        )
        .select("user_id", "item_id")
        .unique()
        .join(active_cat, on="item_id", how="inner")
    )

    # Убираем те, по которым юзер уже писал ДО t_val
    past_msgs = (
        hist.filter(
            (pl.col("event_time_offset_us") <= t_val)
            & (pl.col("event_type") == "first_text_message")
        )
        .select("user_id", "item_id")
        .unique()
    )
    valid_targets = future_msgs.join(past_msgs, on=["user_id", "item_id"], how="anti").collect()
    print(f"\n=== SIMULATED VAL SPLIT (T_val = -24h) ===")
    print(
        f"Valid target (user, item) pairs in (-24h, 0h]: {len(valid_targets):,} | unique users: {valid_targets['user_id'].n_unique():,}")

    # Потенциальные якоря: view в [-30h, -24h] по активным айтемам
    anchor_views = (
        hist.filter(
            (pl.col("event_time_offset_us") >= t_anchor_start)
            & (pl.col("event_time_offset_us") <= t_val)
            & (pl.col("event_type") == "view")
        )
        .select("user_id", pl.col("item_id").alias("anchor_item_id"),
                pl.col("event_time_offset_us").alias("anchor_view_offset_us"))
        .join(
            active_cat.select(
                pl.col("item_id").alias("anchor_item_id"),
                "microcat_id",
                "region_id",
                pl.col("location_id").alias("anchor_location_id"),
            ),
            on="anchor_item_id",
            how="inner",
        )
        # Если юзер смотрел один якорь несколько раз за 6ч, берём последний просмотр
        .sort("anchor_view_offset_us")
        .group_by(["user_id", "anchor_item_id", "microcat_id", "region_id", "anchor_location_id"])
        .agg(pl.col("anchor_view_offset_us").last())
        .collect()
    )

    # Матчим якоря с валидными таргетами той же (microcat_id, region_id) и item_id != anchor_item_id
    val_pairs = anchor_views.join(
        valid_targets,
        on=["user_id", "microcat_id", "region_id"],
        how="inner",
    ).filter(pl.col("item_id") != pl.col("anchor_item_id"))

    val_reqs = val_pairs.select("user_id", "anchor_item_id").unique()
    print(f"Val requests with >=1 valid target: {len(val_reqs):,} | unique users: {val_reqs['user_id'].n_unique():,}")
    print(f"Val (request, target) pairs: {len(val_pairs):,} | avg |R_q| = {len(val_pairs) / max(len(val_reqs), 1):.2f}")

    # 3. Разбор воронки для этих валидационных таргетов: видел ли юзер их ДО t_val?
    val_users = val_reqs.select("user_id").unique().lazy()
    past_user_items = (
        hist.filter(pl.col("event_time_offset_us") <= t_val)
        .join(val_users, on="user_id", how="semi")
        .group_by(["user_id", "item_id"])
        .agg(
            (pl.col("event_type") == "favorite").any().alias("was_fav"),
            (pl.col("event_type") == "view").any().alias("was_view"),
            (pl.col("event_time_offset_us") >= t_anchor_start).any().alias("seen_in_last_6h"),
        )
        .collect()
    )

    # Был ли таргет-айтем вообще в истории (у любых юзеров) до t_val?
    past_items = (
        hist.filter(pl.col("event_time_offset_us") <= t_val)
        .select("item_id")
        .unique()
        .with_columns(pl.lit(True).alias("item_in_past_hist"))
        .collect()
    )

    breakdown = (
        val_pairs
        .join(past_user_items, on=["user_id", "item_id"], how="left")
        .join(past_items, on="item_id", how="left")
        .with_columns(
            pl.col("was_fav").fill_null(False),
            pl.col("was_view").fill_null(False),
            pl.col("seen_in_last_6h").fill_null(False),
            pl.col("item_in_past_hist").fill_null(False),
            (pl.col("location_id") == pl.col("anchor_location_id")).alias("same_location"),
        )
    )

    print("\n=== TARGET FUNNEL BREAKDOWN (fraction of all (request, target) pairs) ===")
    print(breakdown.select(
        pl.col("was_fav").mean().alias("user_fav_before"),
        pl.col("was_view").mean().alias("user_view_before"),
        (pl.col("was_fav") | pl.col("was_view")).mean().alias("user_seen_before"),
        pl.col("seen_in_last_6h").mean().alias("user_seen_last_6h"),
        pl.col("item_in_past_hist").mean().alias("item_exists_in_past_hist"),
        pl.col("same_location").mean().alias("same_location_as_anchor"),
    ))


if __name__ == "__main__":
    main()
