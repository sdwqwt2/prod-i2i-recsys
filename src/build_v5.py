from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.als_s1 import ALS_V2_VERSION, CUTOFF_HOURS_11D, POOL_V2_VERSION
from src.config import (
    ACTIVE_CATALOG_PATH,
    ARTIFACTS_DIR,
    RANDOM_SEED,
    REQUESTS_PATH,
    TEST_CUTOFF_US,
    US_IN_HOUR,
    VAL_CUTOFF_US,
)
from src.features import build_features_batched
from src.generators import CAND_VERSION
from src.validation import load_or_create_val_split

SEQ_V2_VERSION = "v2als"
SCHEMA_PATH = Path(__file__).with_name("v5_schema.json")
_DTYPE_BY_NAME: dict[str, pl.DataType] = {
    "Int8": pl.Int8, "Int16": pl.Int16, "Int32": pl.Int32, "Int64": pl.Int64,
    "UInt8": pl.UInt8, "UInt16": pl.UInt16, "UInt32": pl.UInt32, "UInt64": pl.UInt64,
    "Float32": pl.Float32, "Float64": pl.Float64,
}
DEFAULT_NEG_RATE_V5 = 0.09
META_COLS = {"req_idx", "item_id", "group_id", "label"}


def _uniform_sample(
        feats_df: pl.DataFrame, targets_df: pl.DataFrame, slice_idx: int, neg_rate: float
) -> pl.DataFrame:
    tgt = targets_df.select(
        pl.col("req_idx").cast(pl.UInt32),
        pl.col("item_id").cast(pl.Int32),
        pl.lit(1, dtype=pl.Int8).alias("label"),
    )
    labeled = feats_df.join(tgt, on=["req_idx", "item_id"], how="left").with_columns(
        pl.col("label").fill_null(pl.lit(0, dtype=pl.Int8))
    )
    has_pos = labeled.filter(pl.col("label").max().over("req_idx") == 1)
    pos_df = has_pos.filter(pl.col("label") == 1)
    thresh = int(round(neg_rate * 10_000))
    neg_df = has_pos.filter(pl.col("label") == 0).filter(
        (pl.struct(["req_idx", "item_id"]).hash(seed=RANDOM_SEED + slice_idx) % 10_000) < thresh
    )
    return (
        pl.concat([pos_df, neg_df])
        .with_columns((pl.col("req_idx").cast(pl.Int64) + slice_idx * 10_000_000).alias("group_id"))
        .sort(["group_id", "item_id"])
    )


def _resolve_schema(
        cols_present: set[str], ref_schema: dict[str, pl.DataType], verbose: bool = False
) -> tuple[list[str], dict[str, pl.DataType]]:
    ref_cols = list(ref_schema.keys())
    ref_set = set(ref_cols)
    shared = [c for c in ref_cols if c not in META_COLS and c in cols_present]
    extra = sorted(c for c in cols_present if c not in META_COLS and c not in ref_set)
    missing = [c for c in ref_cols if c not in META_COLS and c not in cols_present]
    if verbose:
        print(f"  Schema check vs {SCHEMA_PATH.name}: shared={len(shared)}, extra={len(extra)}, missing={len(missing)}")
        if extra:
            print(f"    + extra ({len(extra)}): {extra}")
        if missing:
            print(f"    - missing ({len(missing)}): {missing}")
    dtype_map: dict[str, pl.DataType] = {
        "req_idx": pl.UInt32,
        "item_id": pl.Int32,
        "group_id": pl.Int64,
        "label": pl.Int8,
    }
    for c in shared:
        dtype_map[c] = ref_schema[c]
    for c in extra:
        dtype_map[c] = pl.Float32
    return shared + extra, dtype_map


def _check_v5_paths(tag: str) -> tuple[Path, Path, Path, Path]:
    base_p = ARTIFACTS_DIR / f"{tag}_cands_{CAND_VERSION}.parquet"
    u2u_p = ARTIFACTS_DIR / f"{tag}_u2u_{POOL_V2_VERSION}.parquet"
    sg_p = ARTIFACTS_DIR / f"{tag}_seq_geo_{SEQ_V2_VERSION}.parquet"
    als_p = ARTIFACTS_DIR / f"{tag}_als_{ALS_V2_VERSION}.parquet"
    for p in (base_p, u2u_p, sg_p, als_p):
        assert p.exists(), f"Missing required input: {p}"
    return base_p, u2u_p, sg_p, als_p


def _merge_full_split_chunked(
        tag: str,
        req_df: pl.DataFrame,
        cutoff_us: int,
        active_cat: pl.DataFrame,
        out_path: Path,
        ref_schema: dict[str, pl.DataType],
        feat_order: list[str] | None,
        dtype_map: dict[str, pl.DataType] | None,
        step: int = 5_000,
        sample_tgt: pl.DataFrame | None = None,
        sample_out: Path | None = None,
        neg_rate: float = DEFAULT_NEG_RATE_V5,
        force: bool = False,
) -> tuple[list[str], dict[str, pl.DataType]]:
    need_main = force or not out_path.exists()
    need_samp = sample_out is not None and (force or not sample_out.exists())
    if not need_main and not need_samp:
        n_r = pl.scan_parquet(out_path).select(pl.len()).collect().item()
        print(f"Using cached {out_path.name} ({n_r:,} rows)")
        if feat_order is None or dtype_map is None:
            sc = dict(pl.scan_parquet(out_path).collect_schema())
            feat_order, dtype_map = _resolve_schema(set(sc.keys()), ref_schema, verbose=True)
        return feat_order, dtype_map

    t0 = time.time()
    base_p, u2u_p, sg_p, als_p = _check_v5_paths(tag)
    tmp_v3 = ARTIFACTS_DIR / f".tmp_v5_v3_{tag}.parquet"

    if need_main:
        print(f"\nBuilding {out_path.name} (cutoff={cutoff_us // US_IN_HOUR}h) ...")
        build_features_batched(base_p, u2u_p, req_df, cutoff_us, out_path=tmp_v3, active_cat=active_cat)
        src_lf = pl.scan_parquet(tmp_v3)
        sg_lf = pl.scan_parquet(sg_p)
        als_lf = pl.scan_parquet(als_p)
    else:
        print(f"\nSampling {sample_out.name} from cached {out_path.name} ...")
        src_lf = pl.scan_parquet(out_path)
        sg_lf = als_lf = None

    max_req = int(src_lf.select(pl.col("req_idx").max()).collect().item())
    main_parts: list[Path] = []
    samp_parts: list[Path] = []
    total_rows = 0
    total_samp = 0

    for idx, lo in enumerate(range(0, max_req + 1, step)):
        hi = lo + step
        cond = (pl.col("req_idx") >= lo) & (pl.col("req_idx") < hi)
        ch = src_lf.filter(cond).collect().with_columns(
            pl.col("req_idx").cast(pl.UInt32),
            pl.col("item_id").cast(pl.Int32),
        )
        if ch.is_empty():
            continue
        if need_main:
            sg_ch = sg_lf.filter(cond).collect().with_columns(
                pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)
            )
            als_ch = als_lf.filter(cond).collect().with_columns(
                pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)
            )
            merged = (
                ch.join(sg_ch, on=["req_idx", "item_id"], how="left", maintain_order="left")
                .join(als_ch, on=["req_idx", "item_id"], how="left", maintain_order="left")
            )
            assert len(merged) == len(ch), f"Row mismatch on {tag} [{lo},{hi}): {len(merged)} vs {len(ch)}"
            assert merged["seq_anc_fwd_prob"].null_count() == 0, f"Null seq_geo join on {tag}"
            assert merged["als_u_dot"].null_count() == 0, f"Null als join on {tag}"
            assert merged["r_als_base_u2i_dot"].null_count() == 0, f"Null als rank join on {tag}"
            del ch, sg_ch, als_ch

            if feat_order is None or dtype_map is None:
                feat_order, dtype_map = _resolve_schema(set(merged.columns), ref_schema, verbose=True)
            cols_out = ["req_idx", "item_id"] + feat_order
            merged = merged.select([pl.col(c).cast(dtype_map[c]) for c in cols_out]).sort(["req_idx", "item_id"])
            mp = ARTIFACTS_DIR / f".tmp_v5_m_{tag}_{idx:03d}.parquet"
            merged.write_parquet(mp)
            main_parts.append(mp)
            total_rows += len(merged)
        else:
            merged = ch
            if feat_order is None or dtype_map is None:
                feat_order, dtype_map = _resolve_schema(set(merged.columns), ref_schema, verbose=True)

        if need_samp and sample_tgt is not None:
            sm = _uniform_sample(merged, sample_tgt, slice_idx=0, neg_rate=neg_rate)
            cols_s = ["req_idx", "item_id", "group_id", "label"] + feat_order
            sm = sm.select([pl.col(c).cast(dtype_map[c]) for c in cols_s]).sort(["group_id", "item_id"])
            sp = ARTIFACTS_DIR / f".tmp_v5_s_{tag}_{idx:03d}.parquet"
            sm.write_parquet(sp)
            samp_parts.append(sp)
            total_samp += len(sm)
            del sm

        del merged
        gc.collect()

    if need_main:
        pl.concat([pl.scan_parquet(p) for p in main_parts], how="vertical").sink_parquet(out_path)
        for p in main_parts:
            p.unlink(missing_ok=True)
        tmp_v3.unlink(missing_ok=True)
        print(
            f"Saved {out_path.name}: {total_rows:,} rows ({len(feat_order)} feats, "
            f"{out_path.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s"
        )

    if need_samp and sample_out is not None:
        pl.concat([pl.scan_parquet(p) for p in samp_parts], how="vertical").sink_parquet(sample_out)
        for p in samp_parts:
            p.unlink(missing_ok=True)
        print(
            f"Saved {sample_out.name}: {total_samp:,} rows (slice_idx=0 for 12d refit, "
            f"{sample_out.stat().st_size / 1e9:.2f} GB)"
        )

    assert feat_order is not None and dtype_map is not None
    return feat_order, dtype_map


def build_v5(neg_rate: float = DEFAULT_NEG_RATE_V5, force: bool = False) -> None:
    rate_tag = int(round(neg_rate * 100))
    train_out = ARTIFACTS_DIR / f"train_feats_v5_11d_unif{rate_tag:02d}.parquet"
    val_out = ARTIFACTS_DIR / "val_feats_v5.parquet"
    val_samp_out = ARTIFACTS_DIR / f"val_sampled_v5_unif{rate_tag:02d}.parquet"
    test_out = ARTIFACTS_DIR / "test_feats_v5.parquet"

    assert SCHEMA_PATH.exists(), f"Missing schema file: {SCHEMA_PATH}"
    ref_schema = {k: _DTYPE_BY_NAME[v] for k, v in json.loads(SCHEMA_PATH.read_text(encoding="utf-8")).items()}

    t_all = time.time()
    free_gb = shutil.disk_usage(ARTIFACTS_DIR).free / 1e9
    print(f"=== BUILDING V5 FEATURE CACHES (neg_rate={neg_rate:.2f}) | free={free_gb:.1f} GB ===")
    active_cat = pl.read_parquet(ACTIVE_CATALOG_PATH)

    val_req, val_tgt = load_or_create_val_split()
    feat_order, dtype_map = _merge_full_split_chunked(
        "val",
        val_req,
        VAL_CUTOFF_US,
        active_cat,
        val_out,
        ref_schema,
        feat_order=None,
        dtype_map=None,
        sample_tgt=val_tgt,
        sample_out=val_samp_out,
        neg_rate=neg_rate,
        force=force,
    )

    test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
    feat_order, dtype_map = _merge_full_split_chunked(
        "test",
        test_req,
        TEST_CUTOFF_US,
        active_cat,
        test_out,
        ref_schema,
        feat_order=feat_order,
        dtype_map=dtype_map,
        force=force,
    )

    if train_out.exists() and not force:
        n_tr = pl.scan_parquet(train_out).select(pl.len()).collect().item()
        print(f"\nUsing cached {train_out.name} ({n_tr:,} rows)")
    else:
        print(f"\nBuilding {train_out.name} ({len(CUTOFF_HOURS_11D)} slices, neg_rate={neg_rate:.2f}) ...")
        part_paths: list[Path] = []
        total_rows = 0
        total_q = 0
        cols_tr = ["req_idx", "item_id", "group_id", "label"] + feat_order

        for slice_idx, h in enumerate(CUTOFF_HOURS_11D, start=1):
            t_sl = time.time()
            tag = f"train_m{abs(h)}"
            cutoff_us = h * US_IN_HOUR
            req_df = pl.read_parquet(ARTIFACTS_DIR / f"{tag}_requests.parquet")
            tgt_df = pl.read_parquet(ARTIFACTS_DIR / f"{tag}_targets.parquet")
            base_p, u2u_p, sg_p, als_p = _check_v5_paths(tag)

            sl_v5 = ARTIFACTS_DIR / f".tmp_v5_11d_r{rate_tag:02d}_s{slice_idx:02d}.parquet"
            if force or not sl_v5.exists():
                sl_v3 = ARTIFACTS_DIR / f".tmp_v5_v3_r{rate_tag:02d}_s{slice_idx:02d}.parquet"
                build_features_batched(
                    base_p,
                    u2u_p,
                    req_df,
                    cutoff_us,
                    out_path=sl_v3,
                    active_cat=active_cat,
                    batch_transform=lambda df, t=tgt_df, s=slice_idx: _uniform_sample(df, t, s, neg_rate),
                )
                ch = pl.read_parquet(sl_v3).with_columns(
                    pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32)
                )
                keys = ch.select("req_idx", "item_id").lazy()
                sg_df = (
                    pl.scan_parquet(sg_p)
                    .with_columns(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
                    .join(keys, on=["req_idx", "item_id"], how="semi")
                    .collect()
                )
                als_df = (
                    pl.scan_parquet(als_p)
                    .with_columns(pl.col("req_idx").cast(pl.UInt32), pl.col("item_id").cast(pl.Int32))
                    .join(keys, on=["req_idx", "item_id"], how="semi")
                    .collect()
                )
                merged = (
                    ch.join(sg_df, on=["req_idx", "item_id"], how="left", maintain_order="left")
                    .join(als_df, on=["req_idx", "item_id"], how="left", maintain_order="left")
                )
                assert len(merged) == len(ch), f"Row mismatch on {tag}: {len(merged)} vs {len(ch)}"
                assert merged["seq_anc_fwd_prob"].null_count() == 0, f"Null seq_geo join on {tag}"
                assert merged["als_u_dot"].null_count() == 0, f"Null als join on {tag}"
                assert merged["r_als_base_u2i_dot"].null_count() == 0, f"Null als rank join on {tag}"
                merged = merged.select([pl.col(c).cast(dtype_map[c]) for c in cols_tr]).sort(["group_id", "item_id"])
                merged.write_parquet(sl_v5)
                sl_v3.unlink(missing_ok=True)
                del ch, sg_df, als_df, merged
                gc.collect()

            st = (
                pl.scan_parquet(sl_v5)
                .select(pl.len().alias("n"), pl.col("group_id").n_unique().alias("nq"),
                        pl.col("label").mean().alias("pr"))
                .collect()
                .to_dicts()[0]
            )
            total_rows += int(st["n"])
            total_q += int(st["nq"])
            print(
                f"  Slice {slice_idx:2d}/{len(CUTOFF_HOURS_11D)} ({tag}, {h}h): "
                f"{st['nq']:,}/{len(req_df):,} q | {st['n']:,} rows | pos_rate={st['pr']:.4f} ({time.time() - t_sl:.1f}s)"
            )
            part_paths.append(sl_v5)

        pl.concat([pl.scan_parquet(p) for p in part_paths], how="vertical").sink_parquet(train_out)
        g_chk = pl.read_parquet(train_out, columns=["group_id"])["group_id"].to_numpy()
        assert len(g_chk) == total_rows and np.all(g_chk[:-1] <= g_chk[1:]), "group_id must be sorted ascending!"
        for p in part_paths:
            p.unlink(missing_ok=True)
        print(
            f"Saved {train_out.name}: {total_rows:,} rows ({total_q:,} q, {len(feat_order)} feats, "
            f"{train_out.stat().st_size / 1e9:.2f} GB) in {time.time() - t_all:.1f}s"
        )

    print(f"\nAll v5 feature caches ready in {time.time() - t_all:.1f}s.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neg-rate", type=float, default=DEFAULT_NEG_RATE_V5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_v5(neg_rate=args.neg_rate, force=args.force)


if __name__ == "__main__":
    main()
