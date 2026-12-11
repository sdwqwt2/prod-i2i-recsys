import time
import polars as pl

from src.config import (
    ACTIVE_CATALOG_PATH,
    HISTORY_BY_MC_DIR,
    US_IN_HOUR,
)
from src.generators import SOURCE_NAMES

STAT_SOURCES = [s for s in SOURCE_NAMES if s != "fallback"]
META_COLS = {"req_idx", "item_id", "rank", "group_id", "label"}


def get_feature_cols(df_or_schema: pl.DataFrame | pl.Schema) -> list[str]:
    names = df_or_schema.columns if isinstance(df_or_schema, pl.DataFrame) else list(df_or_schema.keys())
    return [c for c in names if c not in META_COLS]


def build_microcat_mapping(active_cat: pl.DataFrame) -> pl.DataFrame:
    """Детерминированное отображение хешированных microcat_id в индексы 0..K-1 для бустингов."""
    mc_ids = sorted(active_cat["microcat_id"].unique().to_list())
    return pl.DataFrame(
        {
            "microcat_id": pl.Series(mc_ids, dtype=pl.Int32),
            "microcat_idx": pl.Series(range(len(mc_ids)), dtype=pl.Int16),
        }
    )


def build_features(
        cands_df: pl.DataFrame,
        requests_df: pl.DataFrame,
        cutoff_us: int,
        active_cat: pl.DataFrame | None = None,
        verbose: bool = True,
) -> pl.DataFrame:
    """
    Рассчитывает point-in-time фичи для пар (req_idx, item_id) строго по событиям <= cutoff_us.
    Относительные фичи по запросу считаются по всему переданному пулу кандидатов.
    """
    t0 = time.time()
    if active_cat is None:
        active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)

    mc_map = build_microcat_mapping(active_cat)
    req_meta = (
        requests_df.select(
            pl.col("req_idx").cast(pl.UInt32),
            "user_id",
            "anchor_item_id",
            "anchor_view_offset_us",
        )
        .join(
            active_cat.select(
                pl.col("item_id").alias("anchor_item_id"),
                "microcat_id",
                "region_id",
            ),
            on="anchor_item_id",
            how="left",
        )
        .join(mc_map, on="microcat_id", how="left")
    )

    cand_items = cands_df.select("item_id").unique()
    anchor_items = req_meta.select(pl.col("anchor_item_id").alias("item_id")).unique()
    needed_items = (
        pl.concat([cand_items, anchor_items])
        .unique()
        .join(active_cat.select("item_id", "microcat_id"), on="item_id", how="inner")
    )

    items_by_mc = needed_items.partition_by(["microcat_id"], as_dict=True)
    req_by_mc = req_meta.partition_by(["microcat_id"], as_dict=True)
    mc_list = sorted(k[0] for k in req_by_mc.keys())

    t6 = cutoff_us - 6 * US_IN_HOUR
    t24 = cutoff_us - 24 * US_IN_HOUR

    ui_parts: list[pl.DataFrame] = []
    ul_parts: list[pl.DataFrame] = []
    ub_parts: list[pl.DataFrame] = []
    item_parts: list[pl.DataFrame] = []

    for mc_id in mc_list:
        shard_path = HISTORY_BY_MC_DIR / f"mc_{mc_id}.parquet"
        if not shard_path.exists():
            continue

        req_mc = req_by_mc[(mc_id,)]
        mc_users = req_mc.select("user_id").unique().lazy()
        mc_regs = req_mc.select("region_id").unique().lazy()
        mc_items_df = items_by_mc.get((mc_id,))

        base_lf = pl.scan_parquet(shard_path).filter(pl.col("event_time_offset_us") <= cutoff_us)

        # История целевых пользователей в данной микрокатегории и регионах
        u_hist = (
            base_lf.join(mc_regs, on="region_id", how="semi")
            .join(mc_users, on="user_id", how="semi")
            .collect()
        )
        if not u_hist.is_empty():
            ui_p = (
                u_hist.sort(["event_time_offset_us", "event_code"])
                .group_by(["region_id", "user_id", "item_id"])
                .agg(
                    (pl.col("event_code") == 0).sum().cast(pl.Float32).alias("ui_views_all"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t6))
                    .sum()
                    .cast(pl.Float32)
                    .alias("ui_views_6h"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t24))
                    .sum()
                    .cast(pl.Float32)
                    .alias("ui_views_24h"),
                    (pl.col("event_code") == 1).any().cast(pl.Float32).alias("ui_has_fav"),
                    pl.col("event_code").last().cast(pl.Float32).alias("ui_last_ev_code"),
                    pl.col("event_time_offset_us").min().alias("ui_first_ts"),
                    pl.col("event_time_offset_us").max().alias("ui_last_ts"),
                    pl.col("event_time_offset_us")
                    .filter(pl.col("event_code") == 1)
                    .max()
                    .alias("ui_last_fav_ts"),
                )
                .with_columns(
                    pl.lit(mc_id, dtype=pl.Int32).alias("microcat_id"),
                    pl.lit(1.0, dtype=pl.Float32).alias("ui_seen"),
                    pl.col("ui_last_ts")
                    .rank(method="min", descending=True)
                    .over(["region_id", "user_id"])
                    .cast(pl.Float32)
                    .alias("ui_bucket_rec_rank"),
                )
            )
            ui_parts.append(ui_p)

            ul_p = (
                u_hist.group_by(["region_id", "user_id", "location_id"])
                .agg(
                    (pl.col("event_code") == 0).sum().cast(pl.Float32).alias("ul_views_all"),
                    (pl.col("event_code") == 1).sum().cast(pl.Float32).alias("ul_favs_all"),
                    (pl.col("event_code") == 2).sum().cast(pl.Float32).alias("ul_msgs_all"),
                )
                .with_columns(pl.lit(mc_id, dtype=pl.Int32).alias("microcat_id"))
                .rename({"location_id": "cand_location_id"})
            )
            ul_parts.append(ul_p)

            ub_p = (
                u_hist.group_by(["region_id", "user_id"])
                .agg(
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t6))
                    .sum()
                    .cast(pl.Float32)
                    .alias("ub_views_6h"),
                    (pl.col("event_code") == 0).sum().cast(pl.Float32).alias("ub_views_all"),
                    (pl.col("event_code") == 1).sum().cast(pl.Float32).alias("ub_favs_all"),
                    (pl.col("event_code") == 2).sum().cast(pl.Float32).alias("ub_msgs_all"),
                )
                .with_columns(pl.lit(mc_id, dtype=pl.Int32).alias("microcat_id"))
            )
            ub_parts.append(ub_p)

        # Глобальные статистики кандидатов и якорей по всем пользователям до отсечки
        if mc_items_df is not None and not mc_items_df.is_empty():
            it_p = (
                base_lf.join(mc_items_df.select("item_id").lazy(), on="item_id", how="semi")
                .group_by("item_id")
                .agg(
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t6))
                    .sum()
                    .cast(pl.Float32)
                    .alias("i_views_6h"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t24))
                    .sum()
                    .cast(pl.Float32)
                    .alias("i_views_24h"),
                    (pl.col("event_code") == 0).sum().cast(pl.Float32).alias("i_views_all"),
                    (pl.col("event_code") == 1).sum().cast(pl.Float32).alias("i_favs_all"),
                    ((pl.col("event_code") == 2) & (pl.col("event_time_offset_us") > t24))
                    .sum()
                    .cast(pl.Float32)
                    .alias("i_msgs_24h"),
                    (pl.col("event_code") == 2).sum().cast(pl.Float32).alias("i_msgs_all"),
                    pl.col("event_time_offset_us").min().alias("i_min_ts"),
                    pl.col("event_time_offset_us").max().alias("i_max_ts"),
                )
                .collect()
            )
            item_parts.append(it_p)

    ui_stats = (
        pl.concat(ui_parts)
        if ui_parts
        else pl.DataFrame(
            schema={
                "region_id": pl.Int32,
                "user_id": pl.Int32,
                "item_id": pl.Int32,
                "ui_views_all": pl.Float32,
                "ui_views_6h": pl.Float32,
                "ui_views_24h": pl.Float32,
                "ui_has_fav": pl.Float32,
                "ui_last_ev_code": pl.Float32,
                "ui_first_ts": pl.Int64,
                "ui_last_ts": pl.Int64,
                "ui_last_fav_ts": pl.Int64,
                "microcat_id": pl.Int32,
                "ui_seen": pl.Float32,
                "ui_bucket_rec_rank": pl.Float32,
            }
        )
    )
    ul_stats = (
        pl.concat(ul_parts)
        if ul_parts
        else pl.DataFrame(
            schema={
                "region_id": pl.Int32,
                "user_id": pl.Int32,
                "cand_location_id": pl.Int32,
                "ul_views_all": pl.Float32,
                "ul_favs_all": pl.Float32,
                "ul_msgs_all": pl.Float32,
                "microcat_id": pl.Int32,
            }
        )
    )
    ub_stats = (
        pl.concat(ub_parts)
        if ub_parts
        else pl.DataFrame(
            schema={
                "region_id": pl.Int32,
                "user_id": pl.Int32,
                "ub_views_6h": pl.Float32,
                "ub_views_all": pl.Float32,
                "ub_favs_all": pl.Float32,
                "ub_msgs_all": pl.Float32,
                "microcat_id": pl.Int32,
            }
        )
    )
    item_stats = (
        pl.concat(item_parts)
        if item_parts
        else pl.DataFrame(
            schema={
                "item_id": pl.Int32,
                "i_views_6h": pl.Float32,
                "i_views_24h": pl.Float32,
                "i_views_all": pl.Float32,
                "i_favs_all": pl.Float32,
                "i_msgs_24h": pl.Float32,
                "i_msgs_all": pl.Float32,
                "i_min_ts": pl.Int64,
                "i_max_ts": pl.Int64,
            }
        )
    )

    # Взаимодействие пользователя с опорным объявлением
    ua_stats = ui_stats.select(
        "microcat_id",
        "region_id",
        "user_id",
        pl.col("item_id").alias("anchor_item_id"),
        pl.col("ui_views_all").alias("ua_views_all"),
        pl.col("ui_has_fav").alias("ua_has_fav"),
    )

    # Производные статистики и конверсии айтемов
    item_stats = item_stats.with_columns(
        ((cutoff_us - pl.col("i_min_ts")).clip(lower_bound=0) / US_IN_HOUR).cast(pl.Float32).alias("i_age_hours"),
        ((cutoff_us - pl.col("i_max_ts")).clip(lower_bound=0) / US_IN_HOUR).cast(pl.Float32).alias("i_recency_hours"),
        ((pl.col("i_favs_all") + 0.5) / (pl.col("i_views_all") + 10.0)).cast(pl.Float32).alias("i_ctr_fav"),
        ((pl.col("i_msgs_all") + 0.2) / (pl.col("i_views_all") + 15.0)).cast(pl.Float32).alias("i_ctr_msg"),
        ((pl.col("i_msgs_all") + 0.2) / (pl.col("i_favs_all") + 3.0)).cast(pl.Float32).alias("i_msg_per_fav"),
    ).drop(["i_min_ts", "i_max_ts"])

    anchor_stats = item_stats.select(
        pl.col("item_id").alias("anchor_item_id"),
        pl.col("i_views_24h").alias("a_views_24h"),
        pl.col("i_views_all").alias("a_views_all"),
        pl.col("i_age_hours").alias("a_age_hours"),
        pl.col("i_ctr_msg").alias("a_ctr_msg"),
    )

    keep_cand_cols = (
            ["req_idx", "item_id", "rank", "same_loc", "n_sources", "rrf_raw"]
            + [f"s_{s}" for s in STAT_SOURCES]
            + [f"r_{s}" for s in STAT_SOURCES]
    )

    df = (
        cands_df.select(keep_cand_cols)
        .join(req_meta, on="req_idx", how="left")
        .join(
            active_cat.select("item_id", pl.col("location_id").alias("cand_location_id")),
            on="item_id",
            how="left",
        )
        .join(ui_stats, on=["microcat_id", "region_id", "user_id", "item_id"], how="left")
        .join(ua_stats, on=["microcat_id", "region_id", "user_id", "anchor_item_id"], how="left")
        .join(ul_stats, on=["microcat_id", "region_id", "user_id", "cand_location_id"], how="left")
        .join(ub_stats, on=["microcat_id", "region_id", "user_id"], how="left")
        .join(item_stats, on="item_id", how="left")
        .join(anchor_stats, on="anchor_item_id", how="left")
    )

    zero_fill_cols = [
        "ui_seen",
        "ui_views_all",
        "ui_views_6h",
        "ui_views_24h",
        "ui_has_fav",
        "ua_views_all",
        "ua_has_fav",
        "ul_views_all",
        "ul_favs_all",
        "ul_msgs_all",
        "ub_views_6h",
        "ub_views_all",
        "ub_favs_all",
        "ub_msgs_all",
        "i_views_6h",
        "i_views_24h",
        "i_views_all",
        "i_favs_all",
        "i_msgs_24h",
        "i_msgs_all",
        "a_views_24h",
        "a_views_all",
    ]
    df = df.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32) for c in zero_fill_cols]
        + [
            pl.col("ui_last_ev_code").fill_null(-1.0).cast(pl.Float32),
            pl.col("ui_bucket_rec_rank").fill_null(999.0).cast(pl.Float32),
            pl.col("i_ctr_fav").fill_null(0.05).cast(pl.Float32),
            pl.col("i_ctr_msg").fill_null(0.2 / 15.0).cast(pl.Float32),
            pl.col("i_msg_per_fav").fill_null(0.2 / 3.0).cast(pl.Float32),
            pl.col("a_ctr_msg").fill_null(0.2 / 15.0).cast(pl.Float32),
        ]
    )

    # Временные разницы вычисляем в Float64 перед приведением к Float32, чтобы не терять точность
    df = df.with_columns(
        (pl.col("r_funnel") < 999).cast(pl.Float32).alias("in_funnel"),
        (
                (pl.col("r_i2i_knn") < 999).cast(pl.Float32)
                + (pl.col("r_i2i_covis") < 999).cast(pl.Float32)
                + (pl.col("r_i2i_act") < 999).cast(pl.Float32)
        ).alias("n_i2i_sources"),
        (
                (pl.col("r_u2i_knn") < 999).cast(pl.Float32)
                + (pl.col("r_u2i_covis") < 999).cast(pl.Float32)
                + (pl.col("r_u2i_act") < 999).cast(pl.Float32)
        ).alias("n_u2i_sources"),
        pl.min_horizontal("r_i2i_knn", "r_i2i_covis", "r_i2i_act").cast(pl.Float32).alias("best_i2i_rank"),
        pl.min_horizontal("r_u2i_knn", "r_u2i_covis", "r_u2i_act").cast(pl.Float32).alias("best_u2i_rank"),
        (pl.col("s_i2i_act") / (pl.col("s_i2i_covis") + 1e-4)).cast(pl.Float32).alias("i2i_act_to_covis"),
        (pl.col("s_u2i_act") / (pl.col("s_u2i_covis") + 1e-4)).cast(pl.Float32).alias("u2i_act_to_covis"),
        pl.when(pl.col("ui_seen") == 1.0)
        .then(((cutoff_us - pl.col("ui_last_ts")).clip(lower_bound=0) / US_IN_HOUR))
        .otherwise(None)
        .cast(pl.Float32)
        .alias("ui_hours_since_last"),
        pl.when(pl.col("ui_last_fav_ts").is_not_null())
        .then(((cutoff_us - pl.col("ui_last_fav_ts")).clip(lower_bound=0) / US_IN_HOUR))
        .otherwise(None)
        .cast(pl.Float32)
        .alias("ui_hours_since_fav"),
        pl.when(pl.col("ui_seen") == 1.0)
        .then(((pl.col("ui_last_ts") - pl.col("ui_first_ts")).clip(lower_bound=0) / US_IN_HOUR))
        .otherwise(None)
        .cast(pl.Float32)
        .alias("ui_span_hours"),
        pl.when(pl.col("ui_seen") == 1.0)
        .then(((pl.col("anchor_view_offset_us") - pl.col("ui_last_ts")) / US_IN_HOUR))
        .otherwise(None)
        .cast(pl.Float32)
        .alias("ui_dt_anchor_h"),
        pl.when(pl.col("ui_seen") == 1.0)
        .then(((pl.col("anchor_view_offset_us") - pl.col("ui_last_ts")).abs() / US_IN_HOUR))
        .otherwise(None)
        .cast(pl.Float32)
        .alias("ui_abs_dt_anchor_h"),
        (pl.col("ui_views_all") / (pl.col("ub_views_all") + 1.0)).cast(pl.Float32).alias("ui_view_share_in_bucket"),
        (pl.col("ul_views_all") / (pl.col("ub_views_all") + 1.0)).cast(pl.Float32).alias("ul_view_share"),
        ((pl.col("ub_msgs_all") + 0.1) / (pl.col("ub_views_all") + 5.0)).cast(pl.Float32).alias("ub_msg_rate"),
        (pl.col("i_views_6h") / (pl.col("i_views_24h") + 1.0)).cast(pl.Float32).alias("i_vel_6_24"),
        (pl.col("i_views_24h") / (pl.col("i_views_all") + 1.0)).cast(pl.Float32).alias("i_vel_24_all"),
        ((pl.col("i_views_24h") + 1.0) / (pl.col("a_views_24h") + 1.0)).cast(pl.Float32).alias("ratio_views_24h"),
        ((pl.col("i_views_all") + 1.0) / (pl.col("a_views_all") + 1.0)).cast(pl.Float32).alias("ratio_views_all"),
        (pl.col("i_age_hours") - pl.col("a_age_hours")).cast(pl.Float32).alias("diff_age_hours"),
        (pl.col("i_ctr_msg") - pl.col("a_ctr_msg")).cast(pl.Float32).alias("diff_ctr_msg"),
        ((cutoff_us - pl.col("anchor_view_offset_us")).clip(lower_bound=0) / US_IN_HOUR)
        .cast(pl.Float32)
        .alias("anchor_hours_ago"),
    )

    # Относительные фичи по всему пулу кандидатов каждого запроса
    rel_cols = ["s_i2i_knn", "s_u2i_knn", "s_i2i_act", "s_u2i_act", "rrf_raw", "i_views_24h"]
    df = df.with_columns(
        [
            (pl.col(c) / (pl.col(c).max().over("req_idx") + 1e-5)).cast(pl.Float32).alias(f"{c}_rel_max")
            for c in rel_cols
        ]
        + [
            pl.when(pl.col("ui_seen") == 1.0)
        .then(pl.col("ui_hours_since_last").rank(method="min").over(["req_idx", "ui_seen"]))
        .otherwise(999.0)
        .cast(pl.Float32)
        .alias("ui_recency_rank_in_req"),
            pl.col("in_funnel").sum().over("req_idx").cast(pl.Float32).alias("req_n_funnel"),
            pl.col("s_i2i_knn").max().over("req_idx").cast(pl.Float32).alias("req_max_i2i_knn"),
            pl.col("same_loc").cast(pl.Float32).mean().over("req_idx").cast(pl.Float32).alias("req_same_loc_share"),
            (pl.col("i_age_hours") - pl.col("i_age_hours").min().over("req_idx"))
        .cast(pl.Float32)
        .alias("i_age_hours_diff_min"),
        ]
    )

    drop_cols = [
        "user_id",
        "anchor_item_id",
        "anchor_view_offset_us",
        "microcat_id",
        "region_id",
        "cand_location_id",
        "ui_seen",
        "ui_first_ts",
        "ui_last_ts",
        "ui_last_fav_ts",
        "a_views_24h",
        "a_views_all",
        "a_age_hours",
        "a_ctr_msg",
    ]
    df = df.drop(drop_cols)

    if verbose:
        n_feats = len(get_feature_cols(df))
        print(
            f"  Built {n_feats} features for {len(df):,} rows "
            f"(cutoff={cutoff_us // US_IN_HOUR}h) in {time.time() - t0:.1f}s"
        )
    return df
