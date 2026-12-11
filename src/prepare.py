import time
import polars as pl
from src.config import (
    ACTIVE_CATALOG_PATH,
    ARTIFACTS_DIR,
    CATALOG_PATH,
    HISTORY_BY_MC_DIR,
    HISTORY_PATH,
)

BATCH_SIZE = 5


def prepare_data(force: bool = False) -> None:
    """
    Конвертирует history.parquet в компактные шарды по microcat_id:
    event_type -> event_code (Int8: 0=view, 1=favorite, 2=first_text_message).
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_BY_MC_DIR.mkdir(parents=True, exist_ok=True)

    done_flag = HISTORY_BY_MC_DIR / "_SUCCESS"
    if done_flag.exists() and ACTIVE_CATALOG_PATH.exists() and not force:
        print("Prepared artifacts already exist. Skipping (pass force=True to rebuild).")
        return

    t0 = time.time()
    print("Building active_catalog.parquet ...")
    active_cat = (
        pl.scan_parquet(CATALOG_PATH)
        .filter(pl.col("region_id").is_not_null())
        .sort(["microcat_id", "region_id", "item_id"])
        .collect()
    )
    active_cat.write_parquet(ACTIVE_CATALOG_PATH)
    mc_ids = sorted(active_cat["microcat_id"].unique().to_list())
    print(f"Active catalog: {len(active_cat):,} rows | {len(mc_ids)} microcats ({time.time() - t0:.1f}s)")

    hist_lf = pl.scan_parquet(HISTORY_PATH).filter(pl.col("region_id").is_not_null())
    ev_code_expr = (
        pl.when(pl.col("event_type") == "first_text_message")
        .then(pl.lit(2, dtype=pl.Int8))
        .when(pl.col("event_type") == "favorite")
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("event_code")
    )

    written_rows = 0
    n_batches = (len(mc_ids) + BATCH_SIZE - 1) // BATCH_SIZE
    for start in range(0, len(mc_ids), BATCH_SIZE):
        batch = mc_ids[start: start + BATCH_SIZE]
        tb = time.time()
        batch_df = (
            hist_lf.filter(pl.col("microcat_id").is_in(batch))
            .select(
                "user_id",
                "item_id",
                ev_code_expr,
                "event_time_offset_us",
                "microcat_id",
                "region_id",
                "location_id",
            )
            .collect()
        )
        parts = batch_df.partition_by(["microcat_id"], as_dict=True)
        for (mc_id,), part_df in parts.items():
            out_path = HISTORY_BY_MC_DIR / f"mc_{mc_id}.parquet"
            (
                part_df.drop("microcat_id")
                .sort(["region_id", "user_id", "event_time_offset_us"])
                .write_parquet(out_path)
            )
            written_rows += len(part_df)
        print(
            f"  Batch {start // BATCH_SIZE + 1}/{n_batches}: "
            f"{len(batch)} microcats, {len(batch_df):,} rows ({time.time() - tb:.1f}s)"
        )

    done_flag.touch()
    print(f"Done! Total written history rows: {written_rows:,} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    prepare_data()
