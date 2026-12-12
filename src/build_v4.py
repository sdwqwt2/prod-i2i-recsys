from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.als_features import ALS_VERSION
from src.config import ARTIFACTS_DIR
from src.seq_geo import SEQ_GEO_VERSION

CUTOFF_HOURS_7D = (-48, -72, -96, -120, -144, -168, -192)
TRAIN_V3_PATH = ARTIFACTS_DIR / "train_feats_v3_7d_unif18.parquet"
VAL_V3_PATH = ARTIFACTS_DIR / "val_feats_v3.parquet"
TEST_V3_PATH = ARTIFACTS_DIR / "test_feats_v3.parquet"

TRAIN_V4_PATH = ARTIFACTS_DIR / "train_feats_v4_7d_unif18.parquet"
VAL_V4_PATH = ARTIFACTS_DIR / "val_feats_v4.parquet"
TEST_V4_PATH = ARTIFACTS_DIR / "test_feats_v4.parquet"


def _add_rec_cos_norm(als_df: pl.DataFrame) -> pl.DataFrame:
    """Computes full-pool within-request z-score and diff-to-max for als_rec_u_cos."""
    c = pl.col("als_rec_u_cos").cast(pl.Float64)
    sd = c.std().over("req_idx").fill_null(0.0).fill_nan(0.0)
    return als_df.with_columns(
        ((c - c.mean().over("req_idx")) / (sd + 1e-6)).fill_null(0.0).fill_nan(0.0).cast(pl.Float32).alias(
            "als_rec_u_cos_z"),
        (c - c.max().over("req_idx")).fill_null(0.0).fill_nan(0.0).cast(pl.Float32).alias("als_rec_u_cos_diff_max"),
    )


def _iter_group_spans(sorted_ids: np.ndarray, target_rows: int) -> list[tuple[int, int]]:
    n = len(sorted_ids)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + target_rows, n)
        while end < n and sorted_ids[end] == sorted_ids[end - 1]:
            end += 1
        spans.append((start, end - start))
        start = end
    return spans


def _check_sidecars(tag: str, v3_path: Path) -> tuple[Path, Path]:
    sg_path = ARTIFACTS_DIR / f"{tag}_seq_geo_{SEQ_GEO_VERSION}.parquet"
    als_path = ARTIFACTS_DIR / f"{tag}_als_{ALS_VERSION}.parquet"
    assert sg_path.exists(), f"Missing {sg_path}"
    assert als_path.exists(), f"Missing {als_path}"
    v3_cols = set(pl.scan_parquet(v3_path).collect_schema().names()) - {"req_idx", "item_id"}
    sg_cols = set(pl.scan_parquet(sg_path).collect_schema().names()) - {"req_idx", "item_id"}
    als_cols = set(pl.scan_parquet(als_path).collect_schema().names()) - {"req_idx", "item_id"}
    als_cols |= {"als_rec_u_cos_z", "als_rec_u_cos_diff_max"}
    overlap = (v3_cols & sg_cols) | (v3_cols & als_cols) | (sg_cols & als_cols)
    assert not overlap, f"Column collision on {tag}: {sorted(overlap)}"
    return sg_path, als_path


def _merge_train_7d(force: bool = False) -> None:
    if TRAIN_V4_PATH.exists() and not force:
        print(f"Using cached {TRAIN_V4_PATH.name}")
        return
    assert TRAIN_V3_PATH.exists(), f"Missing {TRAIN_V3_PATH}"
    t0 = time.time()

    v3_lf = pl.scan_parquet(TRAIN_V3_PATH)
    meta = v3_lf.select("group_id", "req_idx").collect()
    g_np = meta["group_id"].to_numpy()
    r_np = meta["req_idx"].to_numpy()
    assert len(g_np) > 0 and np.all(g_np[:-1] <= g_np[1:]), "train_v3 is not sorted by group_id"

    slices = g_np // 10_000_000
    expected = set(range(1, len(CUTOFF_HOURS_7D) + 1))
    assert set(np.unique(slices).tolist()) == expected, f"Unexpected slice_idx set: {np.unique(slices)}"
    assert np.all((g_np % 10_000_000) == r_np), "group_id % 10_000_000 != req_idx"

    parts: list[Path] = []
    for slice_idx, hours in enumerate(CUTOFF_HOURS_7D, start=1):
        tag = f"train_m{abs(hours)}"
        sg_path, als_path = _check_sidecars(tag, TRAIN_V3_PATH)
        lo = int(np.searchsorted(slices, slice_idx, side="left"))
        hi = int(np.searchsorted(slices, slice_idx, side="right"))

        ch = (
            v3_lf.slice(lo, hi - lo)
            .collect()
            .with_columns(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
        )
        uniq_reqs = ch.select("req_idx").unique().lazy()
        als_full = pl.scan_parquet(als_path).join(uniq_reqs, on="req_idx", how="semi").collect()
        als_norm = _add_rec_cos_norm(als_full)
        del als_full

        keys_lazy = ch.select("req_idx", "item_id").lazy()
        sg_df = pl.scan_parquet(sg_path).join(keys_lazy, on=["req_idx", "item_id"], how="semi").collect()
        merged = (
            ch.join(sg_df, on=["req_idx", "item_id"], how="left", maintain_order="left")
            .join(als_norm, on=["req_idx", "item_id"], how="left", maintain_order="left")
        )
        assert len(merged) == len(ch), f"Row mismatch on {tag}: {len(merged)} vs {len(ch)}"
        assert merged["seq_anc_fwd_prob"].null_count() == 0, f"Null seq_geo join on {tag}"
        assert merged["als_u_dot"].null_count() == 0, f"Null als join on {tag}"

        part_path = ARTIFACTS_DIR / f".tmp_v4_train_s{slice_idx}.parquet"
        merged.write_parquet(part_path)
        parts.append(part_path)
        print(
            f"  [v4 train] slice {slice_idx}/7 ({tag}): {len(merged):,} rows, {merged.width} cols ({time.time() - t0:.1f}s)")
        del ch, sg_df, als_norm, merged
        gc.collect()

    pl.scan_parquet(parts).sink_parquet(TRAIN_V4_PATH)
    for p in parts:
        p.unlink(missing_ok=True)
    n_out = pl.scan_parquet(TRAIN_V4_PATH).select(pl.len()).collect().item()
    assert n_out == len(g_np), f"Final train row mismatch: {n_out} vs {len(g_np)}"
    print(
        f"Saved {TRAIN_V4_PATH.name}: {n_out:,} rows ({TRAIN_V4_PATH.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s")


def _merge_full_split(tag: str, v3_path: Path, out_path: Path, target_rows: int = 1_800_000,
                      force: bool = False) -> None:
    if out_path.exists() and not force:
        print(f"Using cached {out_path.name}")
        return
    assert v3_path.exists(), f"Missing {v3_path}"
    sg_path, als_path = _check_sidecars(tag, v3_path)
    t0 = time.time()

    all_req = pl.read_parquet(v3_path, columns=["req_idx"])["req_idx"].to_numpy()
    assert len(all_req) > 0 and np.all(all_req[:-1] <= all_req[1:]), f"{v3_path.name} is not sorted by req_idx"
    for sp in (sg_path, als_path):
        n_sp = pl.scan_parquet(sp).select(pl.len()).collect().item()
        assert n_sp == len(all_req), f"Row mismatch {sp.name}: {n_sp} vs {len(all_req)}"

    v3_lf = pl.scan_parquet(v3_path)
    sg_lf = pl.scan_parquet(sg_path)
    als_lf = pl.scan_parquet(als_path)
    spans = _iter_group_spans(all_req, target_rows=target_rows)

    parts: list[Path] = []
    for idx, (offset, length) in enumerate(spans, start=1):
        ch = (
            v3_lf.slice(offset, length)
            .collect()
            .with_columns(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
        )
        req_lo = int(ch["req_idx"][0])
        req_hi = int(ch["req_idx"][-1])
        sg_ch = sg_lf.filter(pl.col("req_idx").is_between(req_lo, req_hi)).collect()
        als_ch = _add_rec_cos_norm(als_lf.filter(pl.col("req_idx").is_between(req_lo, req_hi)).collect())

        merged = (
            ch.join(sg_ch, on=["req_idx", "item_id"], how="left", maintain_order="left")
            .join(als_ch, on=["req_idx", "item_id"], how="left", maintain_order="left")
        )
        assert len(merged) == len(ch), f"Row mismatch on {tag} chunk {idx}: {len(merged)} vs {len(ch)}"
        assert merged["seq_anc_fwd_prob"].null_count() == 0, f"Null seq_geo join on {tag} chunk {idx}"
        assert merged["als_u_dot"].null_count() == 0, f"Null als join on {tag} chunk {idx}"

        part_path = ARTIFACTS_DIR / f".tmp_v4_{tag}_{idx}.parquet"
        merged.write_parquet(part_path)
        parts.append(part_path)
        print(
            f"  [v4 {tag}] chunk {idx}/{len(spans)}: {len(merged):,} rows, {merged.width} cols ({time.time() - t0:.1f}s)")
        del ch, sg_ch, als_ch, merged
        gc.collect()

    pl.scan_parquet(parts).sink_parquet(out_path)
    for p in parts:
        p.unlink(missing_ok=True)
    n_out = pl.scan_parquet(out_path).select(pl.len()).collect().item()
    assert n_out == len(all_req), f"Final {tag} row mismatch: {n_out} vs {len(all_req)}"
    print(f"Saved {out_path.name}: {n_out:,} rows ({out_path.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    _merge_train_7d(force=args.force)
    _merge_full_split("val", VAL_V3_PATH, VAL_V4_PATH, force=args.force)
    _merge_full_split("test", TEST_V3_PATH, TEST_V4_PATH, force=args.force)


if __name__ == "__main__":
    main()
