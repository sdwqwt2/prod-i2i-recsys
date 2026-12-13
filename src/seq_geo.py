from __future__ import annotations

import argparse
import time
import polars as pl

from src.config import (
    ACTIVE_CATALOG_PATH,
    ARTIFACTS_DIR,
    HISTORY_BY_MC_DIR,
    REQUESTS_PATH,
    TEST_CUTOFF_US,
    US_IN_HOUR,
    VAL_CUTOFF_US,
)
from src.generators import EMPTY_REG_SCHEMA, _top_k_with_rank
from src.metrics import evaluate_predictions
from src.u2u import U2U_VERSION
from src.validation import load_or_create_val_split

SEQ_GEO_VERSION = "v1"
TRAIN_CUTOFF_HOURS_7D = (-48, -72, -96, -120, -144, -168, -192)
TRAIN_CUTOFF_HOURS_11D = (-48, -72, -96, -120, -144, -168, -192, -216, -240, -264, -288)

SEQ_GEO_COLS = [
    # Anchor -> candidate directed Markov transitions
    "seq_anc_fwd_w",
    "seq_anc_fwd_prob",
    "seq_anc_fwd_lift",
    "seq_anc_fwd_lag1_prob",
    "seq_anc_bwd_prob",
    "seq_anc_asym",
    "seq_anc_to_msg_prob",
    "seq_anc_to_fav_prob",
    "seq_anc_rec_fwd_prob",
    # Last-5 distinct user items -> candidate directed transitions
    "seq_u5_fwd_prob_sum",
    "seq_u5_fwd_prob_max",
    "seq_u5_to_msg_sum",
    "seq_u5_rec_fwd_sum",
    "seq_u5_bwd_prob_sum",
    "seq_u5_asym",
    "seq_u5_hit_cnt",
    # Cross-location Markov geo affinity & user location history
    "geo_loc_trans_prob",
    "geo_loc_self_prob",
    "geo_loc_to_msg_prob",
    "geo_loc_pmi",
    "geo_u_loc_share",
    "geo_u_loc_rec_share",
    "geo_u_loc_hi_cnt",
    # Within-request relative max (computed on full pool, sampling-safe)
    "seq_anc_fwd_prob_rel",
    "seq_u5_fwd_prob_sum_rel",
    "seq_anc_to_msg_prob_rel",
    "seq_u5_to_msg_sum_rel",
]


def _empty_out(base_pairs: pl.DataFrame) -> pl.DataFrame:
    return base_pairs.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        *[pl.lit(0.0, dtype=pl.Float32).alias(c) for c in SEQ_GEO_COLS],
    )


def _extract_lag_edges(
        runs: pl.DataFrame,
        lag: int,
        lag_w: float,
        max_gap_us: int,
        cutoff_us: int,
        decay_7d: float,
        decay_1d: float,
) -> pl.DataFrame:
    is_lag1 = lag == 1
    df = (
        runs.select(
            pl.col("user_id").alias("u_src"),
            pl.col("user_id").shift(-lag).alias("u_dst"),
            pl.col("item_id").alias("src_item"),
            pl.col("item_id").shift(-lag).alias("dst_item"),
            pl.col("t_end").alias("t_src"),
            pl.col("t_start").shift(-lag).alias("t_dst"),
            pl.col("max_ev").shift(-lag).alias("dst_ev"),
        )
        .filter(
            (pl.col("u_src") == pl.col("u_dst"))
            & (pl.col("src_item") != pl.col("dst_item"))
            & ((pl.col("t_dst") - pl.col("t_src")) >= 0)
            & ((pl.col("t_dst") - pl.col("t_src")) <= max_gap_us)
        )
        .with_columns(
            ((pl.lit(cutoff_us, dtype=pl.Int64) - pl.col("t_dst")).cast(pl.Float64) / float(US_IN_HOUR)).alias("age_h"),
            ((pl.col("t_dst") - pl.col("t_src")).cast(pl.Float64) / float(US_IN_HOUR)).alias("dt_h"),
        )
        .with_columns(
            (pl.lit(lag_w, dtype=pl.Float64) * (pl.col("age_h") * decay_7d).exp() / (1.0 + pl.col("dt_h") / 0.5)).alias(
                "w"),
            pl.when(pl.col("age_h") <= 96.0)
            .then(pl.lit(lag_w, dtype=pl.Float64) * (pl.col("age_h") * decay_1d).exp() / (1.0 + pl.col("dt_h") / 0.5))
            .otherwise(0.0)
            .alias("w_rec"),
        )
    )
    return df.select(
        "src_item",
        "dst_item",
        "w",
        (pl.col("w") if is_lag1 else pl.lit(0.0, dtype=pl.Float64)).alias("w1"),
        "w_rec",
        pl.when(pl.col("dst_ev") == 2).then(pl.col("w")).otherwise(0.0).alias("w_msg"),
        pl.when(pl.col("dst_ev") == 1).then(pl.col("w")).otherwise(0.0).alias("w_fav"),
    )


def _process_region_seq_geo(
        reg_req: pl.DataFrame,
        reg_hist: pl.DataFrame,
        active_reg: pl.DataFrame,
        base_reg: pl.DataFrame,
        cutoff_us: int,
        max_u5_edges_per_src: int = 150,
) -> pl.DataFrame:
    base_pairs = base_reg.select(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
    if reg_hist.is_empty() or base_pairs.is_empty():
        return _empty_out(base_pairs)

    decay_7d = -0.69314718 / (7.0 * 24.0)
    decay_1d = -0.69314718 / 24.0
    t_24h = cutoff_us - 24 * US_IN_HOUR

    item_loc = active_reg.select("item_id", "location_id")
    reg_users = reg_req.select("user_id").unique()

    # Collapse consecutive events on the same item per user into single runs
    runs = (
        reg_hist.sort(["user_id", "event_time_offset_us", "item_id"])
        .with_columns(
            (
                    (pl.col("user_id") != pl.col("user_id").shift(1))
                    | (pl.col("item_id") != pl.col("item_id").shift(1))
            )
            .fill_null(True)
            .cum_sum()
            .alias("run_id")
        )
        .group_by("run_id", maintain_order=True)
        .agg(
            pl.col("user_id").first(),
            pl.col("item_id").first(),
            pl.col("event_time_offset_us").min().alias("t_start"),
            pl.col("event_time_offset_us").max().alias("t_end"),
            pl.col("event_code").max().alias("max_ev"),
        )
    )

    e1 = _extract_lag_edges(runs, lag=1, lag_w=1.0, max_gap_us=6 * US_IN_HOUR, cutoff_us=cutoff_us, decay_7d=decay_7d,
                            decay_1d=decay_1d)
    e2 = _extract_lag_edges(runs, lag=2, lag_w=0.5, max_gap_us=2 * US_IN_HOUR, cutoff_us=cutoff_us, decay_7d=decay_7d,
                            decay_1d=decay_1d)
    edges_raw = pl.concat([e1, e2], how="vertical")

    pairs = (
        base_pairs.join(reg_req.select("req_idx", "user_id", "anchor_item_id", "anchor_location_id"), on="req_idx",
                        how="left")
        .join(item_loc, on="item_id", how="left")
    )

    # --- 1 & 2. Directed item transitions (anchor & user's last 5 distinct items) ---
    if not edges_raw.is_empty():
        trans = edges_raw.group_by(["src_item", "dst_item"]).agg(
            pl.col("w").sum(),
            pl.col("w1").sum(),
            pl.col("w_rec").sum(),
            pl.col("w_msg").sum(),
            pl.col("w_fav").sum(),
        )
        total_w = float(trans["w"].sum())
        out_deg = trans.group_by("src_item").agg(
            pl.col("w").sum().alias("out_w"),
            pl.col("w1").sum().alias("out_w1"),
            pl.col("w_rec").sum().alias("out_w_rec"),
        )
        in_deg = trans.group_by("dst_item").agg(pl.col("w").sum().alias("in_w"))

        # Exact lookup for (anchor_item_id -> item_id) and reverse (item_id -> anchor_item_id)
        uniq_ac = pairs.select("anchor_item_id", "item_id").unique()
        anc_fwd = (
            uniq_ac.join(trans, left_on=["anchor_item_id", "item_id"], right_on=["src_item", "dst_item"], how="inner")
            .join(out_deg, left_on="anchor_item_id", right_on="src_item", how="left")
            .join(in_deg, left_on="item_id", right_on="dst_item", how="left")
            .select(
                "anchor_item_id",
                "item_id",
                pl.col("w").log1p().alias("seq_anc_fwd_w"),
                (pl.col("w") / (pl.col("out_w") + 3.0)).alias("seq_anc_fwd_prob"),
                (pl.col("w") * total_w / ((pl.col("out_w") + 3.0) * (pl.col("in_w") + 5.0))).log1p().alias(
                    "seq_anc_fwd_lift"),
                (pl.col("w1") / (pl.col("out_w1") + 2.0)).alias("seq_anc_fwd_lag1_prob"),
                (pl.col("w_msg") / (pl.col("out_w") + 5.0)).alias("seq_anc_to_msg_prob"),
                (pl.col("w_fav") / (pl.col("out_w") + 5.0)).alias("seq_anc_to_fav_prob"),
                (pl.col("w_rec") / (pl.col("out_w_rec") + 2.0)).alias("seq_anc_rec_fwd_prob"),
            )
        )
        anc_bwd = (
            uniq_ac.join(
                trans.select("src_item", "dst_item", "w"),
                left_on=["item_id", "anchor_item_id"],
                right_on=["src_item", "dst_item"],
                how="inner",
            )
            .join(out_deg.select("src_item", "out_w"), left_on="item_id", right_on="src_item", how="left")
            .select(
                "anchor_item_id",
                "item_id",
                (pl.col("w") / (pl.col("out_w") + 3.0)).alias("seq_anc_bwd_prob"),
            )
        )
        pairs = pairs.join(anc_fwd, on=["anchor_item_id", "item_id"], how="left").join(
            anc_bwd, on=["anchor_item_id", "item_id"], how="left"
        )

        # Last 5 distinct items per target user -> candidate
        u5 = (
            runs.join(reg_users, on="user_id", how="semi")
            .group_by("user_id", maintain_order=True)
            .tail(5)
            .with_columns(
                (1.0 / (pl.len().over("user_id") - pl.int_range(pl.len()).over("user_id")).cast(pl.Float64)).alias(
                    "pos_w")
            )
            .select("user_id", pl.col("item_id").alias("u_item"), "pos_w")
        )
        uniq_ui = pairs.select("user_id", "item_id").unique()
        needed_u_items = u5.select(pl.col("u_item").alias("item_id")).unique()
        needed_cands = uniq_ui.select("item_id").unique()

        fwd_u5_tbl = (
            trans.join(needed_u_items, left_on="src_item", right_on="item_id", how="semi")
            .join(needed_cands, left_on="dst_item", right_on="item_id", how="semi")
            .sort(["src_item", "w"], descending=[False, True])
            .group_by("src_item", maintain_order=True)
            .head(max_u5_edges_per_src)
            .join(out_deg, on="src_item", how="left")
            .select(
                "src_item",
                "dst_item",
                (pl.col("w") / (pl.col("out_w") + 3.0)).alias("p_fwd"),
                (pl.col("w_msg") / (pl.col("out_w") + 5.0)).alias("p_msg"),
                (pl.col("w_rec") / (pl.col("out_w_rec") + 2.0)).alias("p_rec"),
            )
        )
        u5_fwd = (
            u5.join(fwd_u5_tbl, left_on="u_item", right_on="src_item", how="inner")
            .join(uniq_ui, left_on=["user_id", "dst_item"], right_on=["user_id", "item_id"], how="semi")
            .group_by(["user_id", "dst_item"])
            .agg(
                (pl.col("pos_w") * pl.col("p_fwd")).sum().alias("seq_u5_fwd_prob_sum"),
                pl.col("p_fwd").max().alias("seq_u5_fwd_prob_max"),
                (pl.col("pos_w") * pl.col("p_msg")).sum().alias("seq_u5_to_msg_sum"),
                (pl.col("pos_w") * pl.col("p_rec")).sum().alias("seq_u5_rec_fwd_sum"),
                pl.len().cast(pl.Float64).alias("seq_u5_hit_cnt"),
            )
            .rename({"dst_item": "item_id"})
        )

        bwd_u5_tbl = (
            trans.select("src_item", "dst_item", "w")
            .join(needed_u_items, left_on="dst_item", right_on="item_id", how="semi")
            .join(needed_cands, left_on="src_item", right_on="item_id", how="semi")
            .sort(["dst_item", "w"], descending=[False, True])
            .group_by("dst_item", maintain_order=True)
            .head(max_u5_edges_per_src)
            .join(out_deg.select("src_item", "out_w"), on="src_item", how="left")
            .select("src_item", "dst_item", (pl.col("w") / (pl.col("out_w") + 3.0)).alias("p_bwd"))
        )
        u5_bwd = (
            u5.join(bwd_u5_tbl, left_on="u_item", right_on="dst_item", how="inner")
            .join(uniq_ui, left_on=["user_id", "src_item"], right_on=["user_id", "item_id"], how="semi")
            .group_by(["user_id", "src_item"])
            .agg((pl.col("pos_w") * pl.col("p_bwd")).sum().alias("seq_u5_bwd_prob_sum"))
            .rename({"src_item": "item_id"})
        )
        pairs = pairs.join(u5_fwd, on=["user_id", "item_id"], how="left").join(
            u5_bwd, on=["user_id", "item_id"], how="left"
        )
    else:
        for col in (
                "seq_anc_fwd_w",
                "seq_anc_fwd_prob",
                "seq_anc_fwd_lift",
                "seq_anc_fwd_lag1_prob",
                "seq_anc_bwd_prob",
                "seq_anc_to_msg_prob",
                "seq_anc_to_fav_prob",
                "seq_anc_rec_fwd_prob",
                "seq_u5_fwd_prob_sum",
                "seq_u5_fwd_prob_max",
                "seq_u5_to_msg_sum",
                "seq_u5_rec_fwd_sum",
                "seq_u5_bwd_prob_sum",
                "seq_u5_hit_cnt",
        ):
            pairs = pairs.with_columns(pl.lit(0.0, dtype=pl.Float64).alias(col))

    # --- 3. Cross-location Markov geo affinity ---
    runs_loc = runs.join(item_loc, on="item_id", how="inner")
    loc_edges = (
        runs_loc.select(
            pl.col("user_id").alias("u_src"),
            pl.col("user_id").shift(-1).alias("u_dst"),
            pl.col("item_id").alias("i_src"),
            pl.col("item_id").shift(-1).alias("i_dst"),
            pl.col("location_id").alias("src_loc"),
            pl.col("location_id").shift(-1).alias("dst_loc"),
            pl.col("t_end").alias("t_src"),
            pl.col("t_start").shift(-1).alias("t_dst"),
            pl.col("max_ev").shift(-1).alias("dst_ev"),
        )
        .filter(
            (pl.col("u_src") == pl.col("u_dst"))
            & (pl.col("i_src") != pl.col("i_dst"))
            & ((pl.col("t_dst") - pl.col("t_src")) >= 0)
            & ((pl.col("t_dst") - pl.col("t_src")) <= 6 * US_IN_HOUR)
        )
        .group_by(["src_loc", "dst_loc"])
        .agg(
            pl.len().cast(pl.Float64).alias("lw"),
            (pl.col("dst_ev") == 2).sum().cast(pl.Float64).alias("lw_msg"),
        )
    )
    if not loc_edges.is_empty():
        loc_total = float(loc_edges["lw"].sum())
        loc_out = loc_edges.group_by("src_loc").agg(pl.col("lw").sum().alias("l_out"))
        loc_in = loc_edges.group_by("dst_loc").agg(pl.col("lw").sum().alias("l_in"))
        loc_stats = (
            loc_edges.join(loc_out, on="src_loc", how="left")
            .join(loc_in, on="dst_loc", how="left")
            .select(
                pl.col("src_loc").alias("anchor_location_id"),
                pl.col("dst_loc").alias("location_id"),
                (pl.col("lw") / (pl.col("l_out") + 5.0)).alias("geo_loc_trans_prob"),
                (pl.col("lw_msg") / (pl.col("l_out") + 5.0)).alias("geo_loc_to_msg_prob"),
                (pl.col("lw") * loc_total / ((pl.col("l_out") + 5.0) * (pl.col("l_in") + 5.0))).log1p().alias(
                    "geo_loc_pmi"),
            )
        )
        loc_self = loc_stats.filter(pl.col("anchor_location_id") == pl.col("location_id")).select(
            "anchor_location_id", pl.col("geo_loc_trans_prob").alias("geo_loc_self_prob")
        )
        pairs = pairs.join(loc_stats, on=["anchor_location_id", "location_id"], how="left").join(
            loc_self, on="anchor_location_id", how="left"
        )
    else:
        for col in ("geo_loc_trans_prob", "geo_loc_self_prob", "geo_loc_to_msg_prob", "geo_loc_pmi"):
            pairs = pairs.with_columns(pl.lit(0.0, dtype=pl.Float64).alias(col))

    # User historical location distribution in this (microcat, region)
    u_hist_loc = reg_hist.join(reg_users, on="user_id", how="semi").join(item_loc, on="item_id", how="inner")
    if not u_hist_loc.is_empty():
        ul_agg = u_hist_loc.group_by(["user_id", "location_id"]).agg(
            pl.len().cast(pl.Float64).alias("ul_cnt"),
            (pl.col("event_time_offset_us") > t_24h).sum().cast(pl.Float64).alias("ul_rec_cnt"),
            (pl.col("event_code") >= 1).sum().cast(pl.Float64).alias("ul_hi_cnt"),
        )
        u_tot = ul_agg.group_by("user_id").agg(
            pl.col("ul_cnt").sum().alias("u_cnt_all"),
            pl.col("ul_rec_cnt").sum().alias("u_rec_all"),
        )
        ul_feats = ul_agg.join(u_tot, on="user_id", how="left").select(
            "user_id",
            "location_id",
            (pl.col("ul_cnt") / (pl.col("u_cnt_all") + 1e-6)).alias("geo_u_loc_share"),
            (pl.col("ul_rec_cnt") / (pl.col("u_rec_all") + 1.0)).alias("geo_u_loc_rec_share"),
            pl.col("ul_hi_cnt").log1p().alias("geo_u_loc_hi_cnt"),
        )
        pairs = pairs.join(ul_feats, on=["user_id", "location_id"], how="left")
    else:
        for col in ("geo_u_loc_share", "geo_u_loc_rec_share", "geo_u_loc_hi_cnt"):
            pairs = pairs.with_columns(pl.lit(0.0, dtype=pl.Float64).alias(col))

    raw_cols = [
        "seq_anc_fwd_w",
        "seq_anc_fwd_prob",
        "seq_anc_fwd_lift",
        "seq_anc_fwd_lag1_prob",
        "seq_anc_bwd_prob",
        "seq_anc_to_msg_prob",
        "seq_anc_to_fav_prob",
        "seq_anc_rec_fwd_prob",
        "seq_u5_fwd_prob_sum",
        "seq_u5_fwd_prob_max",
        "seq_u5_to_msg_sum",
        "seq_u5_rec_fwd_sum",
        "seq_u5_bwd_prob_sum",
        "seq_u5_hit_cnt",
        "geo_loc_trans_prob",
        "geo_loc_self_prob",
        "geo_loc_to_msg_prob",
        "geo_loc_pmi",
        "geo_u_loc_share",
        "geo_u_loc_rec_share",
        "geo_u_loc_hi_cnt",
    ]
    pairs = pairs.with_columns([pl.col(c).cast(pl.Float64).fill_null(0.0) for c in raw_cols]).with_columns(
        (pl.col("seq_anc_fwd_prob") - pl.col("seq_anc_bwd_prob")).alias("seq_anc_asym"),
        (pl.col("seq_u5_fwd_prob_sum") - pl.col("seq_u5_bwd_prob_sum")).alias("seq_u5_asym"),
        (pl.col("seq_anc_fwd_prob") / (pl.col("seq_anc_fwd_prob").max().over("req_idx") + 1e-6)).alias(
            "seq_anc_fwd_prob_rel"),
        (pl.col("seq_u5_fwd_prob_sum") / (pl.col("seq_u5_fwd_prob_sum").max().over("req_idx") + 1e-6)).alias(
            "seq_u5_fwd_prob_sum_rel"),
        (pl.col("seq_anc_to_msg_prob") / (pl.col("seq_anc_to_msg_prob").max().over("req_idx") + 1e-6)).alias(
            "seq_anc_to_msg_prob_rel"),
        (pl.col("seq_u5_to_msg_sum") / (pl.col("seq_u5_to_msg_sum").max().over("req_idx") + 1e-6)).alias(
            "seq_u5_to_msg_sum_rel"),
    )
    return pairs.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        *[pl.col(c).cast(pl.Float32) for c in SEQ_GEO_COLS],
    )


def build_seq_geo_for_split(
        tag: str,
        requests_df: pl.DataFrame,
        cutoff_us: int,
        force: bool = False,
        max_mcs: int | None = None,
    pool_version: str = U2U_VERSION,
    out_version: str = SEQ_GEO_VERSION,
) -> pl.DataFrame:
    out_path = ARTIFACTS_DIR / f"{tag}_seq_geo_{out_version}.parquet"
    if max_mcs is None and out_path.exists() and not force:
        print(f"Using cached {out_path.name}")
        return pl.read_parquet(out_path)

    pool_path = ARTIFACTS_DIR / f"{tag}_u2u_{pool_version}.parquet"
    assert pool_path.exists(), f"Missing candidate pool: {pool_path}"

    t0 = time.time()
    active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)
    pool_df = pl.read_parquet(pool_path, columns=["req_idx", "item_id"])

    req_meta = requests_df.select(pl.col("req_idx").cast(pl.UInt32), "user_id", "anchor_item_id").join(
        active_cat.select(
            pl.col("item_id").alias("anchor_item_id"),
            "microcat_id",
            "region_id",
            pl.col("location_id").alias("anchor_location_id"),
        ),
        on="anchor_item_id",
        how="left",
    )

    pool_by_mc = pool_df.join(req_meta.select("req_idx", "microcat_id", "region_id"), on="req_idx",
                              how="left").partition_by(
        ["microcat_id"], as_dict=True
    )
    req_by_mc = req_meta.partition_by(["microcat_id"], as_dict=True)
    cat_by_mc = active_cat.partition_by(["microcat_id"], as_dict=True)
    mc_list = sorted(k[0] for k in req_by_mc.keys())
    if max_mcs is not None:
        mc_list = mc_list[:max_mcs]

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
        base_by_reg = pool_by_mc[(mc_id,)].partition_by(["region_id"], as_dict=True)

        for (reg_id,), reg_req in sorted(req_by_reg.items(), key=lambda x: x[0][0]):
            reg_hist = hist_by_reg.get((reg_id,), pl.DataFrame(schema=EMPTY_REG_SCHEMA))
            parts.append(
                _process_region_seq_geo(reg_req, reg_hist, cat_by_reg[(reg_id,)], base_by_reg[(reg_id,)], cutoff_us))

        if idx % 9 == 0 or idx == len(mc_list):
            print(f"  [seq_geo {tag}] microcats {idx}/{len(mc_list)} done ({time.time() - t0:.1f}s)")

    out = pl.concat(parts, how="vertical").sort(["req_idx", "item_id"])
    if max_mcs is None:
        assert len(out) == len(pool_df), f"Row mismatch for {tag}: {len(out)} vs {len(pool_df)}"
        out.write_parquet(out_path)
        size_mb = out_path.stat().st_size / 1e6
        print(
            f"Saved {out_path.name}: {len(out):,} rows, {len(SEQ_GEO_COLS)} feats ({size_mb:.1f} MB) in {time.time() - t0:.1f}s")
    else:
        print(f"[SMOKE] {tag}: {len(out):,} rows across {len(mc_list)} microcats in {time.time() - t0:.1f}s")
    return out


def _check_smoke(df: pl.DataFrame) -> None:
    for c in SEQ_GEO_COLS:
        s = df[c]
        assert s.null_count() == 0, f"Nulls in {c}"
        assert not s.is_nan().any(), f"NaNs in {c}"
        assert not s.is_infinite().any(), f"Infs in {c}"
    print("Smoke checks passed (0 nulls/NaNs/infs). Non-zero rates:")
    for c in ("seq_anc_fwd_prob", "seq_anc_to_msg_prob", "seq_u5_fwd_prob_sum", "seq_u5_to_msg_sum",
              "geo_loc_trans_prob", "geo_u_loc_share"):
        nz = float((df[c] != 0.0).mean()) * 100.0
        print(f"  {c:<24} | non-zero={nz:5.1f}% | mean={float(df[c].mean()):.5f}")


def _eval_val(val_sg: pl.DataFrame, val_req: pl.DataFrame, val_tgt: pl.DataFrame) -> None:
    print("\n=== SOLO SEQ_GEO SIGNALS (on val pool) ===")
    for col in (
            "seq_anc_fwd_prob",
            "seq_anc_fwd_lift",
            "seq_anc_to_msg_prob",
            "seq_anc_rec_fwd_prob",
            "seq_u5_fwd_prob_sum",
            "seq_u5_to_msg_sum",
            "geo_loc_trans_prob",
    ):
        sub = val_sg.filter(pl.col(col) > 0.0).select("req_idx", "item_id", col)
        ranked = _top_k_with_rank(sub, ["req_idx"], col, "rank", 100)
        m = evaluate_predictions(ranked.select("req_idx", "item_id", "rank"), val_tgt, val_req, k_ndcg=10,
                                 k_recalls=(10, 100))
        print(
            f"  {col:<22} | NDCG@10={m['NDCG@10']:.5f} | user_macro={m['NDCG@10_user_macro']:.5f} | "
            f"R@10={m['Recall@10']:.5f} | R@100={m['Recall@100']:.5f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="val", help="Comma-separated tags (val,test,train_m48,...) or 'all'")
    parser.add_argument("--smoke", action="store_true", help="Run on first 2 microcategories of val without saving")
    parser.add_argument("--eval", action="store_true", help="Evaluate solo signal strength on val")
    parser.add_argument("--force", action="store_true", help="Overwrite cached parquet files")
    parser.add_argument("--pool-version", default=U2U_VERSION)
    parser.add_argument("--out-version", default=SEQ_GEO_VERSION)
    args = parser.parse_args()

    val_req, val_tgt = load_or_create_val_split()
    if args.smoke:
        df = build_seq_geo_for_split("val", val_req, VAL_CUTOFF_US, force=True, max_mcs=2)
        _check_smoke(df)
        return

    if args.splits == "all":
        tags = ["val", "test"] + [f"train_m{abs(h)}" for h in TRAIN_CUTOFF_HOURS_7D]
    elif args.splits == "all11":
        tags = ["val", "test"] + [f"train_m{abs(h)}" for h in TRAIN_CUTOFF_HOURS_11D]
    else:
        tags = [t.strip() for t in args.splits.split(",") if t.strip()]

    for tag in tags:
        if tag == "val":
            val_sg = build_seq_geo_for_split("val", val_req, VAL_CUTOFF_US, force=args.force, pool_version=args.pool_version, out_version=args.out_version)
            if args.eval:
                _eval_val(val_sg, val_req, val_tgt)
        elif tag == "test":
            test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
            build_seq_geo_for_split("test", test_req, TEST_CUTOFF_US, force=args.force, pool_version=args.pool_version, out_version=args.out_version)
        elif tag.startswith("train_m"):
            hours = -int(tag.replace("train_m", ""))
            req_df = pl.read_parquet(ARTIFACTS_DIR / f"{tag}_requests.parquet")
            build_seq_geo_for_split(tag, req_df, hours * US_IN_HOUR, force=args.force, pool_version=args.pool_version, out_version=args.out_version)
        else:
            raise ValueError(f"Unknown split tag: {tag}")


if __name__ == "__main__":
    main()
