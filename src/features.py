import time
from collections.abc import Callable
from pathlib import Path
import polars as pl

from src.config import ACTIVE_CATALOG_PATH, HISTORY_BY_MC_DIR, US_IN_HOUR
from src.generators import AUX_COLS, SOURCE_NAMES

STAT_SOURCES = [s for s in SOURCE_NAMES if s != "fallback"]
META_COLS = {"req_idx", "item_id", "rank", "group_id", "label"}


def get_feature_cols(df_or_schema: pl.DataFrame | pl.Schema) -> list[str]:
    names = df_or_schema.columns if isinstance(df_or_schema, pl.DataFrame) else list(df_or_schema.keys())
    return [c for c in names if c not in META_COLS]


def build_microcat_mapping(active_cat: pl.DataFrame) -> pl.DataFrame:
    mc_ids = sorted(active_cat["microcat_id"].unique().to_list())
    return pl.DataFrame(
        {
            "microcat_id": pl.Series(mc_ids, dtype=pl.Int32),
            "microcat_idx": pl.Series(range(len(mc_ids)), dtype=pl.Int16),
        }
    )


def _collect_point_in_time_stats(
        cands_df: pl.DataFrame,
        req_meta: pl.DataFrame,
        active_cat: pl.DataFrame,
        cutoff_us: int,
) -> dict[str, pl.DataFrame]:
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

    t1 = cutoff_us - 1 * US_IN_HOUR
    t3 = cutoff_us - 3 * US_IN_HOUR
    t6 = cutoff_us - 6 * US_IN_HOUR
    t24 = cutoff_us - 24 * US_IN_HOUR
    t72 = cutoff_us - 72 * US_IN_HOUR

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
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t1)).sum().cast(pl.Float32).alias(
                        "ui_views_1h"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t3)).sum().cast(pl.Float32).alias(
                        "ui_views_3h"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t6)).sum().cast(pl.Float32).alias(
                        "ui_views_6h"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t24)).sum().cast(pl.Float32).alias(
                        "ui_views_24h"),
                    (pl.col("event_code") == 0).sum().cast(pl.Float32).alias("ui_views_all"),
                    (pl.col("event_code") == 1).any().cast(pl.Float32).alias("ui_has_fav"),
                    (
                            (pl.col("event_code") == 0)
                            & (pl.col("event_time_offset_us") > pl.col("event_time_offset_us").filter(
                        pl.col("event_code") == 1).min())
                    )
                    .sum()
                    .fill_null(0)
                    .cast(pl.Float32)
                    .alias("ui_views_after_fav"),
                    pl.col("event_code").last().cast(pl.Float32).alias("ui_last_ev_code"),
                    pl.col("event_time_offset_us").min().alias("ui_first_ts"),
                    pl.col("event_time_offset_us").max().alias("ui_last_ts"),
                    pl.col("event_time_offset_us").filter(pl.col("event_code") == 1).max().alias("ui_last_fav_ts"),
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
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t6)).sum().cast(pl.Float32).alias(
                        "ul_views_6h"),
                    (pl.col("event_code") == 0).sum().cast(pl.Float32).alias("ul_views_all"),
                    (pl.col("event_code") == 1).sum().cast(pl.Float32).alias("ul_favs_all"),
                    (pl.col("event_code") == 2).sum().cast(pl.Float32).alias("ul_msgs_all"),
                    pl.col("event_time_offset_us").max().alias("ul_last_ts"),
                )
                .with_columns(
                    pl.lit(mc_id, dtype=pl.Int32).alias("microcat_id"),
                    (pl.col("ul_views_all") == pl.col("ul_views_all").max().over(["region_id", "user_id"]))
                    .cast(pl.Float32)
                    .alias("ul_is_top_loc"),
                    ((cutoff_us - pl.col("ul_last_ts")).clip(lower_bound=0) / US_IN_HOUR)
                    .cast(pl.Float32)
                    .alias("ul_hours_since_last"),
                )
                .drop("ul_last_ts")
                .rename({"location_id": "cand_location_id"})
            )
            ul_parts.append(ul_p)

            ub_p = (
                u_hist.group_by(["region_id", "user_id"])
                .agg(
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t6)).sum().cast(pl.Float32).alias(
                        "ub_views_6h"),
                    (pl.col("event_code") == 0).sum().cast(pl.Float32).alias("ub_views_all"),
                    pl.col("item_id").filter(pl.col("event_time_offset_us") > t6).n_unique().cast(pl.Float32).alias(
                        "ub_uniq_items_6h"),
                    pl.col("item_id").n_unique().cast(pl.Float32).alias("ub_uniq_items_all"),
                    (pl.col("event_code") == 1).sum().cast(pl.Float32).alias("ub_favs_all"),
                    ((pl.col("event_code") == 2) & (pl.col("event_time_offset_us") > t6)).sum().cast(pl.Float32).alias(
                        "ub_msgs_6h"),
                    ((pl.col("event_code") == 2) & (pl.col("event_time_offset_us") > t24)).sum().cast(pl.Float32).alias(
                        "ub_msgs_24h"),
                    (pl.col("event_code") == 2).sum().cast(pl.Float32).alias("ub_msgs_all"),
                    pl.col("event_time_offset_us").filter(pl.col("event_code") == 2).max().alias("ub_last_msg_ts"),
                )
                .with_columns(
                    pl.lit(mc_id, dtype=pl.Int32).alias("microcat_id"),
                    pl.when(pl.col("ub_last_msg_ts").is_not_null())
                    .then(((cutoff_us - pl.col("ub_last_msg_ts")).clip(lower_bound=0) / US_IN_HOUR))
                    .otherwise(None)
                    .cast(pl.Float32)
                    .alias("ub_hours_since_last_msg"),
                )
                .drop("ub_last_msg_ts")
            )
            ub_parts.append(ub_p)

        if mc_items_df is not None and not mc_items_df.is_empty():
            it_p = (
                base_lf.join(mc_items_df.select("item_id").lazy(), on="item_id", how="semi")
                .group_by("item_id")
                .agg(
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t1)).sum().cast(pl.Float32).alias(
                        "i_views_1h"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t3)).sum().cast(pl.Float32).alias(
                        "i_views_3h"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t6)).sum().cast(pl.Float32).alias(
                        "i_views_6h"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t24)).sum().cast(pl.Float32).alias(
                        "i_views_24h"),
                    ((pl.col("event_code") == 0) & (pl.col("event_time_offset_us") > t72)).sum().cast(pl.Float32).alias(
                        "i_views_72h"),
                    (pl.col("event_code") == 0).sum().cast(pl.Float32).alias("i_views_all"),
                    pl.col("user_id").filter(pl.col("event_time_offset_us") > t24).n_unique().cast(pl.Float32).alias(
                        "i_uniq_users_24h"),
                    pl.col("user_id").n_unique().cast(pl.Float32).alias("i_uniq_users_all"),
                    ((pl.col("event_code") == 1) & (pl.col("event_time_offset_us") > t24)).sum().cast(pl.Float32).alias(
                        "i_favs_24h"),
                    (pl.col("event_code") == 1).sum().cast(pl.Float32).alias("i_favs_all"),
                    ((pl.col("event_code") == 2) & (pl.col("event_time_offset_us") > t6)).sum().cast(pl.Float32).alias(
                        "i_msgs_6h"),
                    ((pl.col("event_code") == 2) & (pl.col("event_time_offset_us") > t24)).sum().cast(pl.Float32).alias(
                        "i_msgs_24h"),
                    (pl.col("event_code") == 2).sum().cast(pl.Float32).alias("i_msgs_all"),
                    pl.col("event_time_offset_us").min().alias("i_min_ts"),
                    pl.col("event_time_offset_us").max().alias("i_max_ts"),
                )
                .collect()
            )
            item_parts.append(it_p)

    ui_stats = pl.concat(ui_parts)
    ul_stats = pl.concat(ul_parts)
    ub_stats = pl.concat(ub_parts)
    item_stats = pl.concat(item_parts)

    ua_stats = ui_stats.select(
        "microcat_id",
        "region_id",
        "user_id",
        pl.col("item_id").alias("anchor_item_id"),
        pl.col("ui_views_all").alias("ua_views_all"),
        pl.col("ui_has_fav").alias("ua_has_fav"),
    )

    item_stats = (
        item_stats.with_columns(
            ((cutoff_us - pl.col("i_min_ts")).clip(lower_bound=0) / US_IN_HOUR).cast(pl.Float32).alias("i_age_hours"),
            ((cutoff_us - pl.col("i_max_ts")).clip(lower_bound=0) / US_IN_HOUR).cast(pl.Float32).alias(
                "i_recency_hours"),
            (pl.col("i_views_all") / (pl.col("i_uniq_users_all") + 1.0)).cast(pl.Float32).alias("i_views_per_user"),
            ((pl.col("i_favs_all") + 0.5) / (pl.col("i_views_all") + 10.0)).cast(pl.Float32).alias("i_ctr_fav"),
            ((pl.col("i_msgs_all") + 0.2) / (pl.col("i_views_all") + 15.0)).cast(pl.Float32).alias("i_ctr_msg"),
            ((pl.col("i_msgs_24h") + 0.15) / (pl.col("i_views_24h") + 10.0)).cast(pl.Float32).alias("i_ctr_msg_24h"),
            ((pl.col("i_msgs_all") + 0.2) / (pl.col("i_favs_all") + 3.0)).cast(pl.Float32).alias("i_msg_per_fav"),
        )
        .with_columns(
            (pl.col("i_views_24h") / pl.col("i_age_hours").clip(lower_bound=0.5, upper_bound=24.0))
            .cast(pl.Float32)
            .alias("i_views_per_hour_24h")
        )
        .drop(["i_min_ts", "i_max_ts"])
    )

    anchor_stats = item_stats.select(
        pl.col("item_id").alias("anchor_item_id"),
        pl.col("i_views_24h").alias("a_views_24h"),
        pl.col("i_views_all").alias("a_views_all"),
        pl.col("i_age_hours").alias("a_age_hours"),
        pl.col("i_ctr_msg").alias("a_ctr_msg"),
        pl.col("i_views_per_hour_24h").alias("a_views_per_hour_24h"),
    )

    cand_loc = active_cat.select("item_id", pl.col("location_id").alias("cand_location_id")).join(
        cand_items, on="item_id", how="semi"
    )

    return {
        "ui": ui_stats,
        "ua": ua_stats,
        "ul": ul_stats,
        "ub": ub_stats,
        "item": item_stats,
        "anchor": anchor_stats,
        "cand_loc": cand_loc,
    }


def _assemble_chunk(
        cands_chunk: pl.DataFrame,
        req_meta_chunk: pl.DataFrame,
        stats: dict[str, pl.DataFrame],
        cutoff_us: int,
) -> pl.DataFrame:
    keep_cand_cols = (
            ["req_idx", "item_id", "rank", "same_loc", "n_sources", "rrf_raw"]
            + AUX_COLS
            + [f"s_{s}" for s in STAT_SOURCES]
            + [f"r_{s}" for s in STAT_SOURCES]
    )

    df = (
        cands_chunk.select(keep_cand_cols)
        .join(req_meta_chunk, on="req_idx", how="left")
        .join(stats["cand_loc"], on="item_id", how="left")
        .join(stats["ui"], on=["microcat_id", "region_id", "user_id", "item_id"], how="left")
        .join(stats["ua"], on=["microcat_id", "region_id", "user_id", "anchor_item_id"], how="left")
        .join(stats["ul"], on=["microcat_id", "region_id", "user_id", "cand_location_id"], how="left")
        .join(stats["ub"], on=["microcat_id", "region_id", "user_id"], how="left")
        .join(stats["item"], on="item_id", how="left")
        .join(stats["anchor"], on="anchor_item_id", how="left")
    )

    zero_fill_cols = [
        "ui_seen",
        "ui_views_1h",
        "ui_views_3h",
        "ui_views_6h",
        "ui_views_24h",
        "ui_views_all",
        "ui_has_fav",
        "ui_views_after_fav",
        "ua_views_all",
        "ua_has_fav",
        "ul_views_6h",
        "ul_views_all",
        "ul_favs_all",
        "ul_msgs_all",
        "ul_is_top_loc",
        "ub_views_6h",
        "ub_views_all",
        "ub_uniq_items_6h",
        "ub_uniq_items_all",
        "ub_favs_all",
        "ub_msgs_6h",
        "ub_msgs_24h",
        "ub_msgs_all",
        "i_views_1h",
        "i_views_3h",
        "i_views_6h",
        "i_views_24h",
        "i_views_72h",
        "i_views_all",
        "i_uniq_users_24h",
        "i_uniq_users_all",
        "i_views_per_user",
        "i_views_per_hour_24h",
        "i_favs_24h",
        "i_favs_all",
        "i_msgs_6h",
        "i_msgs_24h",
        "i_msgs_all",
        "a_views_24h",
        "a_views_all",
        "a_views_per_hour_24h",
    ]
    df = df.with_columns(
        [pl.col(c).fill_null(0.0).cast(pl.Float32) for c in zero_fill_cols]
        + [
            pl.col("same_loc").cast(pl.Int8),
            pl.col("n_sources").cast(pl.UInt8),
            pl.col("microcat_idx").cast(pl.Int16),
            pl.col("ui_last_ev_code").fill_null(-1.0).cast(pl.Float32),
            pl.col("ui_bucket_rec_rank").fill_null(999.0).cast(pl.Float32),
            pl.col("i_ctr_fav").fill_null(0.05).cast(pl.Float32),
            pl.col("i_ctr_msg").fill_null(0.2 / 15.0).cast(pl.Float32),
            pl.col("i_ctr_msg_24h").fill_null(0.15 / 10.0).cast(pl.Float32),
            pl.col("i_msg_per_fav").fill_null(0.2 / 3.0).cast(pl.Float32),
            pl.col("a_ctr_msg").fill_null(0.2 / 15.0).cast(pl.Float32),
        ]
    )

    df = df.with_columns(
        (pl.col("r_funnel") < 999).cast(pl.Float32).alias("in_funnel"),
        pl.sum_horizontal(
            [(pl.col(f"r_{s}") < 999).cast(pl.Float32) for s in
             ("i2i_knn", "i2i_knn_rec", "i2i_knn_int", "i2i_covis", "i2i_act")]
        ).alias("n_i2i_sources"),
        pl.sum_horizontal(
            [(pl.col(f"r_{s}") < 999).cast(pl.Float32) for s in
             ("u2i_knn", "u2i_knn_short", "u2i_knn_high", "u2i_knn_rec", "u2i_knn_int", "u2i_covis", "u2i_act")]
        ).alias("n_u2i_sources"),
        pl.min_horizontal("r_i2i_knn", "r_i2i_knn_rec", "r_i2i_knn_int", "r_i2i_covis", "r_i2i_act").cast(
            pl.Float32).alias("best_i2i_rank"),
        pl.min_horizontal("r_u2i_knn", "r_u2i_knn_short", "r_u2i_knn_high", "r_u2i_knn_rec", "r_u2i_knn_int").cast(
            pl.Float32).alias("best_u2i_knn_rank"),
        (pl.col("s_u2i_knn_rec") / (pl.col("s_u2i_knn") + 1e-4)).cast(pl.Float32).alias("u2i_rec_to_all"),
        (pl.col("s_u2i_knn_int") / (pl.col("s_u2i_knn") + 1e-4)).cast(pl.Float32).alias("u2i_int_to_all"),
        (pl.col("s_u2i_knn_short") / (pl.col("s_u2i_knn") + 1e-4)).cast(pl.Float32).alias("u2i_short_to_all"),
        (pl.col("s_u2i_knn") / (pl.col("u2i_knn_n_seeds") + 1.0)).cast(pl.Float32).alias("u2i_knn_per_seed"),
        (pl.col("s_u2i_act") / (pl.col("s_u2i_covis") + 1e-4)).cast(pl.Float32).alias("u2i_act_to_covis"),
        # Вычитаем вклад самого пользователя, чтобы отделить собственный клик от других покупателей
        (pl.col("i2i_co_users") - pl.col("ui_seen")).clip(lower_bound=0.0).cast(pl.Float32).alias("i2i_other_users"),
        (pl.col("u2i_co_users_max") - pl.col("ui_seen")).clip(lower_bound=0.0).cast(pl.Float32).alias(
            "u2i_other_users_max"),
        pl.when(pl.col("ui_seen") == 1.0)
        .then((cutoff_us - pl.col("ui_last_ts")).clip(lower_bound=0) / US_IN_HOUR)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .cast(pl.Float32)
        .alias("ui_hours_since_last"),
        pl.when(pl.col("ui_seen") == 1.0)
        .then((cutoff_us - pl.col("ui_first_ts")).clip(lower_bound=0) / US_IN_HOUR)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .cast(pl.Float32)
        .alias("ui_hours_since_first"),
        pl.when(pl.col("ui_last_fav_ts").is_not_null())
        .then((cutoff_us - pl.col("ui_last_fav_ts")).clip(lower_bound=0) / US_IN_HOUR)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .cast(pl.Float32)
        .alias("ui_hours_since_fav"),
        pl.when(pl.col("ui_seen") == 1.0)
        .then((pl.col("ui_last_ts") - pl.col("ui_first_ts")).clip(lower_bound=0) / US_IN_HOUR)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .cast(pl.Float32)
        .alias("ui_span_hours"),
        pl.when((pl.col("ui_seen") == 1.0) & ((pl.col("ui_last_ts") - pl.col("ui_first_ts")) >= int(0.5 * US_IN_HOUR)))
        .then(1.0)
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("ui_revisited_30m"),
        pl.when((pl.col("ui_seen") == 1.0) & (pl.col("ui_last_ts") > pl.col("anchor_view_offset_us")))
        .then(1.0)
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("ui_viewed_after_anchor"),
        pl.when(pl.col("ui_seen") == 1.0)
        .then((pl.col("anchor_view_offset_us") - pl.col("ui_last_ts")) / US_IN_HOUR)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .cast(pl.Float32)
        .alias("ui_dt_anchor_h"),
        pl.when(pl.col("ui_seen") == 1.0)
        .then((pl.col("anchor_view_offset_us") - pl.col("ui_last_ts")).abs() / US_IN_HOUR)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .cast(pl.Float32)
        .alias("ui_abs_dt_anchor_h"),
        (pl.col("ui_views_all") / (pl.col("ub_views_all") + 1.0)).cast(pl.Float32).alias("ui_view_share_in_bucket"),
        (pl.col("ui_views_6h") / (pl.col("ub_views_6h") + 1.0)).cast(pl.Float32).alias("ui_view_share_6h"),
        (pl.col("ul_views_all") / (pl.col("ub_views_all") + 1.0)).cast(pl.Float32).alias("ul_view_share"),
        (pl.col("ul_views_6h") / (pl.col("ub_views_6h") + 1.0)).cast(pl.Float32).alias("ul_view_share_6h"),
        ((pl.col("ub_msgs_all") + 0.1) / (pl.col("ub_views_all") + 5.0)).cast(pl.Float32).alias("ub_msg_rate"),
        (pl.col("i_views_1h") / (pl.col("i_views_6h") + 1.0)).cast(pl.Float32).alias("i_vel_1_6"),
        (pl.col("i_views_3h") / (pl.col("i_views_24h") + 1.0)).cast(pl.Float32).alias("i_vel_3_24"),
        (pl.col("i_views_6h") / (pl.col("i_views_24h") + 1.0)).cast(pl.Float32).alias("i_vel_6_24"),
        (pl.col("i_views_24h") / (pl.col("i_views_72h") + 1.0)).cast(pl.Float32).alias("i_vel_24_72"),
        (pl.col("i_views_24h") / (pl.col("i_views_all") + 1.0)).cast(pl.Float32).alias("i_vel_24_all"),
        ((pl.col("i_views_24h") + 1.0) / (pl.col("a_views_24h") + 1.0)).cast(pl.Float32).alias("ratio_views_24h"),
        ((pl.col("i_views_all") + 1.0) / (pl.col("a_views_all") + 1.0)).cast(pl.Float32).alias("ratio_views_all"),
        (pl.col("i_age_hours") - pl.col("a_age_hours")).cast(pl.Float32).alias("diff_age_hours"),
        (pl.col("i_ctr_msg") - pl.col("a_ctr_msg")).cast(pl.Float32).alias("diff_ctr_msg"),
        ((pl.col("i_views_per_hour_24h") + 0.1) / (pl.col("a_views_per_hour_24h") + 0.1)).cast(pl.Float32).alias(
            "ratio_vph_24h"),
        ((cutoff_us - pl.col("anchor_view_offset_us")).clip(lower_bound=0) / US_IN_HOUR).cast(pl.Float32).alias(
            "anchor_hours_ago"),
    )

    rel_cols = [
        "s_u2i_knn",
        "s_u2i_knn_rec",
        "s_u2i_knn_int",
        "s_u2i_knn_short",
        "s_u2i_knn_high",
        "s_i2i_knn",
        "s_u2i_act",
        "rrf_raw",
        "i_views_per_hour_24h",
    ]
    z_cols = ["s_u2i_knn", "s_u2i_knn_int", "s_u2i_knn_rec", "rrf_raw"]

    df = df.with_columns(
        [
            (pl.col(c) / (pl.col(c).max().over("req_idx") + 1e-5)).cast(pl.Float32).alias(f"{c}_rel_max")
            for c in rel_cols
        ]
        + [
            ((pl.col(c) - pl.col(c).mean().over("req_idx")) / (pl.col(c).std().over("req_idx").fill_null(0.0) + 1e-6))
        .cast(pl.Float32)
        .alias(f"{c}_z")
            for c in z_cols
        ]
        + [
            (pl.col("s_u2i_knn") - pl.col("s_u2i_knn").max().over("req_idx")).cast(pl.Float32).alias(
                "s_u2i_knn_diff_max"),
            (pl.col("rrf_raw") - pl.col("rrf_raw").max().over("req_idx")).cast(pl.Float32).alias("rrf_raw_diff_max"),
            pl.when(pl.col("ui_seen") == 1.0)
        .then(pl.col("ui_span_hours") / (pl.col("ui_hours_since_first") + 0.1))
        .otherwise(pl.lit(None, dtype=pl.Float32))
        .cast(pl.Float32)
        .alias("ui_span_ratio"),
            pl.when(pl.col("ui_seen") == 1.0)
        .then(pl.col("ui_hours_since_last").rank(method="min").over(["req_idx", "ui_seen"]))
        .otherwise(999.0)
        .cast(pl.Float32)
        .alias("ui_recency_rank_in_req"),
            pl.when(pl.col("ui_has_fav") == 1.0)
        .then(pl.col("ui_hours_since_fav").rank(method="min").over(["req_idx", "ui_has_fav"]))
        .otherwise(999.0)
        .cast(pl.Float32)
        .alias("ui_fav_recency_rank_in_req"),
            pl.col("in_funnel").sum().over("req_idx").cast(pl.Float32).alias("req_n_funnel"),
            pl.col("s_u2i_knn").max().over("req_idx").cast(pl.Float32).alias("req_max_u2i_knn"),
            pl.col("same_loc").cast(pl.Float32).mean().over("req_idx").cast(pl.Float32).alias("req_same_loc_share"),
            (pl.col("i_age_hours") - pl.col("i_age_hours").min().over("req_idx")).cast(pl.Float32).alias(
                "i_age_hours_diff_min"),
            (pl.col("i_ctr_msg") / (pl.col("i_ctr_msg").mean().over("req_idx") + 1e-5)).cast(pl.Float32).alias(
                "i_ctr_msg_rel_mean"),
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
        "a_views_per_hour_24h",
    ]
    return df.drop(drop_cols)


def build_features_batched(
        cands_df: pl.DataFrame,
        requests_df: pl.DataFrame,
        cutoff_us: int,
        active_cat: pl.DataFrame | None = None,
        req_batch_size: int = 18_000,
        out_path: Path | None = None,
        batch_transform: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
        verbose: bool = True,
) -> pl.DataFrame | None:
    """
    Собирает фичи чанками по req_idx, сохраняя точность всех .over('req_idx') выражений
    и удерживая низкий пик оперативной памяти.
    """
    t0 = time.time()
    if active_cat is None:
        active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)

    mc_map = build_microcat_mapping(active_cat)
    req_meta = (
        requests_df.select(pl.col("req_idx").cast(pl.UInt32), "user_id", "anchor_item_id", "anchor_view_offset_us")
        .join(
            active_cat.select(pl.col("item_id").alias("anchor_item_id"), "microcat_id", "region_id"),
            on="anchor_item_id",
            how="left",
        )
        .join(mc_map, on="microcat_id", how="left")
    )

    stats = _collect_point_in_time_stats(cands_df, req_meta, active_cat, cutoff_us)
    uniq_reqs = cands_df.select(pl.col("req_idx").cast(pl.UInt32)).unique().sort("req_idx")

    part_paths: list[Path] = []
    mem_parts: list[pl.DataFrame] = []
    total_rows = 0
    n_feats = 0

    for b_idx, offset in enumerate(range(0, len(uniq_reqs), req_batch_size)):
        req_slice = uniq_reqs.slice(offset, req_batch_size)
        c_chunk = cands_df.join(req_slice, on="req_idx", how="semi")
        r_chunk = req_meta.join(req_slice, on="req_idx", how="semi")
        f_chunk = _assemble_chunk(c_chunk, r_chunk, stats, cutoff_us)
        if batch_transform is not None:
            f_chunk = batch_transform(f_chunk)
        n_feats = len(get_feature_cols(f_chunk))
        total_rows += len(f_chunk)
        if out_path is not None:
            part_p = out_path.parent / f".tmp_{out_path.stem}_part{b_idx}.parquet"
            f_chunk.write_parquet(part_p)
            part_paths.append(part_p)
        else:
            mem_parts.append(f_chunk)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pl.scan_parquet(part_paths).sink_parquet(out_path)
        for p in part_paths:
            p.unlink(missing_ok=True)
        if verbose:
            print(
                f"  Wrote {n_feats} features for {total_rows:,} rows "
                f"-> {out_path.name} ({time.time() - t0:.1f}s)"
            )
        return None

    res = pl.concat(mem_parts)
    if verbose:
        print(
            f"  Built {n_feats} features for {total_rows:,} rows "
            f"(cutoff={cutoff_us // US_IN_HOUR}h) in {time.time() - t0:.1f}s"
        )
    return res
