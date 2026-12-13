"""End-to-end training, evaluation, and submission pipeline for the v5 ranker ensemble.

Design notes:
- Each model runs in a dedicated subprocess so OS memory is fully reclaimed on 16 GB RAM hosts.
- Training assigns weight `1 / ub_reqs` (one unit per (user_id, microcat_id, region_id) bucket)
  to match the deduplicated inference request structure while keeping all historical anchors
  for regularization.
- Early stopping and offline evaluation run on `TRUE_DEDUP_VAL` (each bucket's genuine last
  raw view in [-6h, cutoff]) to eliminate post-target deduplication leakage.
- Stage B optionally refits the exact same architectures on all 12 daily slices (adding -24h)
  for `round(best_iter * 1.07)` trees without early stopping.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import polars as pl

from src.config import ARTIFACTS_DIR, OUTPUTS_DIR
from src.train_v5 import (
    ENS_DIR,
    LOG_PATH,
    VAL_V5_PATH,
    _blend_zscore,
    _paired_vs_sub4,
    _score_dedup_vec,
    build_eval_ctx,
)

REPORT_PATH = ARTIFACTS_DIR / "v5_pipeline_report.txt"

# Ordered so that checkpoints after 6 and 7 models already include all three GBDT families.
# Tuple fields: (name, spec, drop_rrf, weight_mode, alpha, seed_offset, fallback_iter)
MODELS = [
    ("v5_11d_lgb_bin_nr_ub100", "lgb_bin", True, "bucket", 1.00, 0, 693),
    ("v5_11d_lgb_bin_full_ub100", "lgb_bin", False, "bucket", 1.00, 0, 566),
    ("v5_11d_lgb_bin_nr_ub85", "lgb_bin", True, "bucket", 0.85, 100, 585),
    ("v5_11d_lgb_rank_nr_ub100", "lgb_rank", True, "bucket", 1.00, 0, 590),
    ("v5_11d_cat_logloss_d7_ub100", "cat_logloss_d7", True, "bucket", 1.00, 0, 715),
    ("v5_11d_xgb_bin_nr_ub100", "xgb_bin", True, "bucket", 1.00, 0, 636),
    ("v5_11d_cat_qsoftmax_nr_ub100", "cat_qsoftmax", True, "bucket", 1.00, 0, 534),
    ("v5_11d_xgb_rank_nr_ub100", "xgb_rank", True, "bucket", 1.00, 0, 1146),
]

# Balanced fixed family weights (40% LightGBM / 35% XGBoost / 25% CatBoost) avoid overfitting
# ensemble weights to a single 24h validation slice.
BAL_WEIGHTS = {
    "v5_11d_lgb_bin_nr_ub100": 0.14,
    "v5_11d_lgb_bin_full_ub100": 0.10,
    "v5_11d_lgb_bin_nr_ub85": 0.10,
    "v5_11d_lgb_rank_nr_ub100": 0.06,
    "v5_11d_xgb_bin_nr_ub100": 0.14,
    "v5_11d_xgb_rank_nr_ub100": 0.21,
    "v5_11d_cat_logloss_d7_ub100": 0.10,
    "v5_11d_cat_qsoftmax_nr_ub100": 0.15,
}

# Pure-v5 ensemble presets (eligible for submission output so reproduction uses a single pool).
PRESETS = {
    "bal_40_35_25": BAL_WEIGHTS,
    "lgb50_xgb30_cb20": {
        "v5_11d_lgb_bin_nr_ub100": 0.18,
        "v5_11d_lgb_bin_full_ub100": 0.12,
        "v5_11d_lgb_bin_nr_ub85": 0.12,
        "v5_11d_lgb_rank_nr_ub100": 0.08,
        "v5_11d_xgb_bin_nr_ub100": 0.12,
        "v5_11d_xgb_rank_nr_ub100": 0.18,
        "v5_11d_cat_logloss_d7_ub100": 0.08,
        "v5_11d_cat_qsoftmax_nr_ub100": 0.12,
    },
    "no_cb_55_45": {
        "v5_11d_lgb_bin_nr_ub100": 0.20,
        "v5_11d_lgb_bin_full_ub100": 0.13,
        "v5_11d_lgb_bin_nr_ub85": 0.13,
        "v5_11d_lgb_rank_nr_ub100": 0.09,
        "v5_11d_xgb_bin_nr_ub100": 0.18,
        "v5_11d_xgb_rank_nr_ub100": 0.27,
    },
}

REF_CROSS_POOL = {
    **{k: v * 0.80 for k, v in BAL_WEIGHTS.items()},
    "v4_11d_lgb_bin_norrf_a85": 0.10,
    "v4_xgb_rank_norrf": 0.10,
}

# Scale tree count slightly (+7%) when expanding from 11 to 12 daily slices.
REFIT_ITER_SCALE = 1.07


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _run(cmd: list[str], label: str, required: bool = False) -> bool:
    print(f"\n[{_now()}] >>> START {label}", flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    dt = (time.time() - t0) / 60.0
    if rc == 0:
        print(f"[{_now()}] <<< OK {label} ({dt:.1f} min)", flush=True)
        return True
    print(f"[{_now()}] <<< FAILED {label} (rc={rc}, {dt:.1f} min)", flush=True)
    if required:
        sys.exit(rc)
    return False


def _fmt_weights(weights: dict[str, float]) -> str:
    total = sum(weights.values())
    return ",".join(f"{k}:{v / total:.6f}" for k, v in weights.items() if v > 0)


def _available(weights: dict[str, float], split: str) -> dict[str, float]:
    return {k: v for k, v in weights.items() if (ENS_DIR / f"{split}_preds_{k}.parquet").exists()}


def _build_and_verify(weights: dict[str, float], out_path: Path, label: str) -> bool:
    aw = _available(weights, "test")
    if not aw:
        print(f"[{_now()}] Skip {label}: no test predictions available", flush=True)
        return False
    ok = _run(
        [
            sys.executable, "-u", "-m", "src.train_v5",
            "--stage", "sub",
            "--weights", _fmt_weights(aw),
            "--fill-z", "-2.0",
            "--out", str(out_path),
        ],
        f"submission {label} ({len(aw)} models)",
    )
    if ok:
        shutil.copy2(out_path, OUTPUTS_DIR / "answer.csv")
        _run([sys.executable, "-u", "-m", "src.submit_check"], f"submit_check {out_path.name}")
    return ok


def _load_best_iters() -> dict[str, int]:
    """Read the latest recorded early-stopped iteration for each 11-day model."""
    out: dict[str, int] = {}
    if not LOG_PATH.exists():
        return out
    for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not rec.get("refit_12d", False) and rec.get("best_iter"):
            out[rec["name"]] = int(rec["best_iter"])
    return out


def rebuild_v5_features(force: bool = False) -> None:
    """Build all intermediate artifacts end-to-end from raw parquet files in data/.

    Stages: prepare_data -> time splits (val, test, 11 daily train slices) ->
    Stage-1 v2 candidates -> U2U pool -> BM25-ALS Stage-1 expansion -> seq_geo -> v5 features.
    Existing cached artifacts are reused unless ``force=True``.
    """
    import gc

    from src.als_s1 import CUTOFF_HOURS_11D
    from src.config import CATALOG_PATH, HISTORY_PATH, REQUESTS_PATH, TEST_CUTOFF_US, US_IN_HOUR, VAL_CUTOFF_US
    from src.generators import CAND_VERSION, DEFAULT_TOP_K_FINAL, generate_candidates
    from src.prepare import prepare_data
    from src.u2u import U2U_VERSION, build_u2u_for_split
    from src.validation import build_time_split, load_or_create_val_split

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    prepare_data(force=force)

    val_req, _ = load_or_create_val_split()
    test_req = pl.read_parquet(REQUESTS_PATH).with_row_index("req_idx")
    cat_lf = pl.scan_parquet(CATALOG_PATH)
    hist_lf = pl.scan_parquet(HISTORY_PATH)

    split_specs: list[tuple[str, pl.DataFrame | None, int]] = [
        ("val", val_req, VAL_CUTOFF_US),
        ("test", test_req, TEST_CUTOFF_US),
        *[(f"train_m{abs(h)}", None, h * US_IN_HOUR) for h in CUTOFF_HOURS_11D],
    ]
    for tag, req_df, cutoff_us in split_specs:
        if req_df is None:
            req_p = ARTIFACTS_DIR / f"{tag}_requests.parquet"
            tgt_p = ARTIFACTS_DIR / f"{tag}_targets.parquet"
            if force or not req_p.exists() or not tgt_p.exists():
                print(f"[{_now()}] >>> START time split {tag} ({cutoff_us // US_IN_HOUR}h)", flush=True)
                req_df, tgt_df = build_time_split(cutoff_us, cat_lf, hist_lf)
                req_df.write_parquet(req_p)
                tgt_df.write_parquet(tgt_p)
                del tgt_df
            else:
                req_df = pl.read_parquet(req_p)

        cands_p = ARTIFACTS_DIR / f"{tag}_cands_{CAND_VERSION}.parquet"
        if force or not cands_p.exists():
            print(f"[{_now()}] >>> START base candidates {cands_p.name}", flush=True)
            cands_df = generate_candidates(req_df, cutoff_us, top_k_final=DEFAULT_TOP_K_FINAL)
            cands_df.write_parquet(cands_p)
            del cands_df
            gc.collect()

        u2u_p = ARTIFACTS_DIR / f"{tag}_u2u_{U2U_VERSION}.parquet"
        if force or not u2u_p.exists():
            print(f"[{_now()}] >>> START U2U pool {u2u_p.name}", flush=True)
            u2u_df = build_u2u_for_split(tag, req_df, cutoff_us, force=force)
            del u2u_df
            gc.collect()

        del req_df
        gc.collect()

    py = sys.executable
    extra = ["--force"] if force else []
    _run([py, "-u", "-m", "src.als_s1", "--splits", "all11", *extra], "als_s1 all11", required=True)
    _run(
        [py, "-u", "-m", "src.seq_geo", "--splits", "all11", "--pool-version", "v2als", "--out-version", "v2als", *extra],
        "seq_geo v2als all11",
        required=True,
    )
    _run([py, "-u", "-m", "src.build_v5", "--neg-rate", "0.09", *extra], "build_v5 features", required=True)


def evaluate_stage_a() -> None:
    ctx = build_eval_ctx()
    d_ids = ctx.dedup_req.select("req_idx")
    best_iters = _load_best_iters()

    ref_hdr = (
        f" | ref SUB4={ctx.ref_sub4_mean:.5f}" if ctx.ref_sub4_nd is not None else ""
    )
    lines = [
        f"=== V5 PIPELINE REPORT ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===",
        f"TRUE_DEDUP_VAL: n={ctx.n_dedup:,} buckets ({ctx.n_users:,} users){ref_hdr}",
        "",
        "--- SOLO V5 11D MODELS ---",
        f"  {'model':<31} | {'iter':>4} | {'TRUE_DD':>7} {'diff':>8} {'SE_u':>7} {'z':>6} | {'umac':>7} {'dR@10':>6} {'dR@100':>6}",
    ]
    for name, *_ in MODELS:
        vp = ENS_DIR / f"val_preds_{name}.parquet"
        if not vp.exists():
            lines.append(f"  {name:<31} | MISSING")
            continue
        df = pl.read_parquet(vp).with_columns(pl.col("req_idx").cast(pl.UInt32)).join(d_ids, on="req_idx", how="semi")
        nd, umac, r10, r100 = _score_dedup_vec(df, ctx)
        diff, se_u, zv = _paired_vs_sub4(nd, ctx)
        it = best_iters.get(name, 0)
        lines.append(
            f"  {name:<31} | {it:4d} | {float(nd.mean()):7.5f} {diff:+8.5f} {se_u:7.5f} {zv:+6.2f} | {umac:7.5f} {r10:6.4f} {r100:6.4f}"
        )

    lines += [
        "",
        "--- PURE-V5 PRESET BLENDS (per-query z-score) ---",
        f"  {'preset':<20} | {'n_m':>3} | {'TRUE_DD':>7} {'diff':>8} {'SE_u':>7} {'z':>6} | {'umac':>7} {'dR@10':>6} {'dR@100':>6}",
    ]
    best_preset, best_dd, best_ws = None, -1.0, {}
    for pname, ws in PRESETS.items():
        aw = _available(ws, "val")
        if not aw:
            continue
        tot = sum(aw.values())
        awn = {k: v / tot for k, v in aw.items()}
        bl = _blend_zscore("val", awn, VAL_V5_PATH, fill_z=-2.0, req_filter=d_ids)
        nd, umac, r10, r100 = _score_dedup_vec(bl, ctx)
        diff, se_u, zv = _paired_vs_sub4(nd, ctx)
        m_dd = float(nd.mean())
        lines.append(
            f"  {pname:<20} | {len(awn):3d} | {m_dd:7.5f} {diff:+8.5f} {se_u:7.5f} {zv:+6.2f} | {umac:7.5f} {r10:6.4f} {r100:6.4f}"
        )
        if m_dd > best_dd:
            best_dd, best_preset, best_ws = m_dd, pname, awn

    # Diagnostic cross-pool reference (not written to submission artifacts)
    ref_aw = _available(REF_CROSS_POOL, "val")
    if len(ref_aw) == len(REF_CROSS_POOL):
        bl_ref = _blend_zscore("val", ref_aw, VAL_V5_PATH, fill_z=-2.0, req_filter=d_ids)
        nd, umac, r10, r100 = _score_dedup_vec(bl_ref, ctx)
        diff, se_u, zv = _paired_vs_sub4(nd, ctx)
        lines.append(
            f"  {'ref_v5_80_v4_20':<20} | {len(ref_aw):3d} | {float(nd.mean()):7.5f} {diff:+8.5f} {se_u:7.5f} {zv:+6.2f} | {umac:7.5f} {r10:6.4f} {r100:6.4f}  [diag]"
        )

    lines.append(f"\nBest pure-v5 preset on TRUE_DEDUP_VAL: {best_preset} ({best_dd:.5f})")
    report = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)

    _build_and_verify(BAL_WEIGHTS, OUTPUTS_DIR / "cand_sub6_v5_11d.csv", "cand_sub6_v5_11d")
    if best_preset and best_preset != "bal_40_35_25":
        _build_and_verify(best_ws, OUTPUTS_DIR / "cand_sub6_v5_best.csv", f"cand_sub6_v5_best_{best_preset}")


def save_stage_b(refit_done: list[tuple[str, int]], tag: str) -> None:
    w12 = {
        k.replace("v5_11d_", "v5_12d_", 1): v
        for k, v in BAL_WEIGHTS.items()
        if (ENS_DIR / f"test_preds_{k.replace('v5_11d_', 'v5_12d_', 1)}.parquet").exists()
    }
    w11 = _available(BAL_WEIGHTS, "test")
    if not w12:
        return
    _build_and_verify(w12, OUTPUTS_DIR / "cand_sub7_v5_12d_refit.csv", f"cand_sub7_refit_{tag}")
    if w11:
        s12, s11 = sum(w12.values()), sum(w11.values())
        w_mix = {
            **{k: 0.65 * v / s12 for k, v in w12.items()},
            **{k: 0.35 * v / s11 for k, v in w11.items()},
        }
        _build_and_verify(w_mix, OUTPUTS_DIR / "cand_sub7_v5_mix65_35.csv", f"cand_sub7_mix65_35_{tag}")
    with open(REPORT_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n--- REFIT 12D CHECKPOINT [{tag}, {_now()}] ({len(w12)} models) ---\n")
        for rn, it in refit_done:
            f.write(f"  {rn:<31} | iters={it}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reproducible v5 training and inference pipeline.")
    parser.add_argument("--rebuild-data", action="store_true", help="Rebuild all artifacts end-to-end from raw parquet files in data/")
    parser.add_argument("--skip-refit", action="store_true", help="Stop after 11-day CV training and evaluation")
    parser.add_argument("--force", action="store_true", help="Retrain models even if cached predictions exist")
    args = parser.parse_args()

    t_start = time.time()
    if args.rebuild_data:
        rebuild_v5_features(force=args.force)

    print(f"[{_now()}] === STAGE A: V5 11D MODELS (TRUE_DEDUP_VAL ES, bucket weights) ===", flush=True)
    for name, spec, drop_rrf, w_mode, alpha, seed_off, _ in MODELS:
        if not args.force and (ENS_DIR / f"val_preds_{name}.parquet").exists() and (ENS_DIR / f"test_preds_{name}.parquet").exists():
            print(f"[{_now()}] Skipping completed {name}", flush=True)
            continue
        cmd = [
            sys.executable, "-u", "-m", "src.train_v5",
            "--stage", "train",
            "--spec", spec,
            "--name", name,
            "--weight-mode", w_mode,
            "--alpha", f"{alpha:.2f}",
            "--seed-offset", str(seed_off),
        ]
        if drop_rrf:
            cmd.append("--drop-rrf")
        if args.force:
            cmd.append("--force")
        _run(cmd, name)

    evaluate_stage_a()
    if args.skip_refit:
        return

    print(f"\n[{_now()}] === STAGE B: V5 12D REFIT (incl. -24h, best_iter * {REFIT_ITER_SCALE:.2f}) ===", flush=True)
    best_iters = _load_best_iters()
    refit_done: list[tuple[str, int]] = []
    for i, (base_name, spec, drop_rrf, w_mode, alpha, seed_off, fb_iter) in enumerate(MODELS, start=1):
        r_name = base_name.replace("v5_11d_", "v5_12d_", 1)
        b_it = best_iters.get(base_name, fb_iter)
        r_it = max(200, min(1800, int(round(b_it * REFIT_ITER_SCALE))))
        if not args.force and (ENS_DIR / f"test_preds_{r_name}.parquet").exists():
            print(f"[{_now()}] Skipping completed {r_name}", flush=True)
            refit_done.append((r_name, r_it))
        else:
            cmd = [
                sys.executable, "-u", "-m", "src.train_v5",
                "--stage", "train",
                "--spec", spec,
                "--name", r_name,
                "--weight-mode", w_mode,
                "--alpha", f"{alpha:.2f}",
                "--seed-offset", str(seed_off),
                "--refit-12d",
                "--iters", str(r_it),
            ]
            if drop_rrf:
                cmd.append("--drop-rrf")
            if args.force:
                cmd.append("--force")
            if _run(cmd, f"{r_name} (iters={r_it})"):
                refit_done.append((r_name, r_it))
        if i in (6, 7):
            save_stage_b(refit_done, f"mid_{i}m")

    save_stage_b(refit_done, "final")
    print(f"\n[{_now()}] === V5 PIPELINE FINISHED in {(time.time() - t_start) / 3600.0:.2f} h ===", flush=True)


if __name__ == "__main__":
    main()
