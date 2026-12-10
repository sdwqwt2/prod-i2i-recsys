from pathlib import Path
import polars as pl
from src.config import CATALOG_PATH, HISTORY_PATH, OUTPUTS_DIR, REQUESTS_PATH


def check_submission(sub_path: Path = OUTPUTS_DIR / "answer.csv") -> None:
    print(f"Checking {sub_path} ...")
    with open(sub_path, "r", encoding="utf-8") as f:
        header = f.readline().strip()
    assert header == "request_id,item_ids", f"Wrong header: {header!r}"

    sub = pl.read_csv(sub_path, schema={"request_id": pl.String, "item_ids": pl.String})
    req = pl.read_parquet(REQUESTS_PATH)

    assert len(sub) == len(req), f"Row count mismatch: {len(sub)} vs {len(req)}"
    assert sub["request_id"].n_unique() == len(req), "Duplicate request_id found"
    assert (sub["request_id"] == req["request_id"]).all(), "request_id order/set mismatch"

    # Разбираем списки item_ids
    sub_clean = sub.with_columns(pl.col("item_ids").fill_null(""))
    lengths = sub_clean.select(
        pl.when(pl.col("item_ids") == "")
        .then(0)
        .otherwise(pl.col("item_ids").str.split(" ").list.len())
        .alias("n")
    )["n"]
    assert lengths.max() <= 10, f"Found >10 items in row: max={lengths.max()}"

    exploded = (
        sub_clean.filter(pl.col("item_ids") != "")
        .with_columns(pl.col("item_ids").str.split(" ").alias("items"))
        .explode("items")
        .with_columns(pl.col("items").cast(pl.Int32).alias("item_id"))
        .select("request_id", "item_id")
    )

    # Дубликаты внутри одного request_id
    dup_in_req = len(exploded) - len(exploded.unique())
    assert dup_in_req == 0, f"Duplicate items within requests: {dup_in_req}"

    cat = pl.read_parquet(CATALOG_PATH)
    req_full = req.join(
        cat.select(
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("microcat_id").alias("anchor_mc"),
            pl.col("region_id").alias("anchor_reg"),
        ),
        on="anchor_item_id",
        how="left",
    )

    joined = exploded.join(req_full, on="request_id", how="left").join(
        cat.select("item_id", "microcat_id", "region_id"), on="item_id", how="left"
    )

    n_self = joined.filter(pl.col("item_id") == pl.col("anchor_item_id")).height
    n_inactive = joined.filter(pl.col("microcat_id").is_null()).height
    n_wrong_mc = joined.filter(pl.col("microcat_id") != pl.col("anchor_mc")).height
    n_wrong_reg = joined.filter(pl.col("region_id") != pl.col("anchor_reg")).height

    # Проверка запрета на ранее написанные объявления
    req_users = req.select("user_id").unique().lazy()
    messaged = (
        pl.scan_parquet(HISTORY_PATH)
        .filter(pl.col("event_type") == "first_text_message")
        .join(req_users, on="user_id", how="semi")
        .select("user_id", "item_id")
        .unique()
        .collect()
    )
    n_messaged = joined.join(messaged, on=["user_id", "item_id"], how="semi").height

    assert n_self == 0, f"Anchor item recommended {n_self} times!"
    assert n_inactive == 0, f"Inactive items recommended {n_inactive} times!"
    assert n_wrong_mc == 0, f"Wrong microcat_id {n_wrong_mc} times!"
    assert n_wrong_reg == 0, f"Wrong region_id {n_wrong_reg} times!"
    assert n_messaged == 0, f"Already messaged items recommended {n_messaged} times!"

    print("ALL CHECKS PASSED!")
    print(
        f"  Avg items/req: {lengths.mean():.2f} | "
        f"<10 items: {(lengths < 10).sum():,} | "
        f"Empty: {(lengths == 0).sum():,} | "
        f"Unique items recommended: {exploded['item_id'].n_unique():,}"
    )


if __name__ == "__main__":
    check_submission()
