"""
Run end-to-end historical model quality pipeline.

Pipeline steps:
1) Build tournament-year snapshots
2) Validate snapshots (leakage + coverage + imputation thresholds)
3) Run baseline backtests:
   - static cohesion
   - fold-safe cohesion
   - snapshot-based strict mode
4) Emit comparison artifacts (CSV, JSON, HTML)

This script is intended to provide a single reproducible command for quality checks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run historical model quality pipeline.")
    parser.add_argument("--mode", choices=["loto", "rolling"], default="loto")
    parser.add_argument("--years", nargs="*", type=int, default=None)
    parser.add_argument(
        "--team-features-file",
        default="data/silver/teams/team_features_historical_backfill_20260713_095547.parquet",
        help="Base team features file used for static/fold-safe backtests and snapshot builder seed.",
    )
    parser.add_argument(
        "--snapshot-dir",
        default="data/silver/teams/historical_snapshots",
        help="Directory to write/read year-specific snapshots.",
    )
    parser.add_argument(
        "--intl-matches-file",
        default=None,
        help="Optional intl matches parquet/csv for snapshot fallback priors.",
    )
    parser.add_argument(
        "--auto-fetch-intl-history",
        dest="auto_fetch_intl_history",
        action="store_true",
        help="Enable auto-fetch of full historical intl results when local intl data is too recent (default: enabled).",
    )
    parser.add_argument(
        "--no-auto-fetch-intl-history",
        dest="auto_fetch_intl_history",
        action="store_false",
        help="Disable auto-fetch of full historical intl results.",
    )
    parser.add_argument(
        "--fallback-intl-max-matches",
        type=int,
        default=40,
        help="Max pre-cutoff intl matches per team used for fallback priors.",
    )
    parser.add_argument("--snapshot-min-team-coverage", type=float, default=0.98)
    parser.add_argument("--snapshot-max-imputed-pct", type=float, default=0.30)
    parser.add_argument(
        "--output-dir",
        default="outputs/historical_quality_pipeline",
        help="Top-level output directory for this quality pipeline.",
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="If set, run only snapshot strict backtest (skip static/fold-safe variants).",
    )
    parser.set_defaults(auto_fetch_intl_history=True)
    return parser.parse_args()


def run_cmd(cmd: List[str], label: str) -> None:
    print("\n" + "=" * 90)
    print(label)
    print("=" * 90)
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def newest_run_dir(base_dir: Path) -> Path:
    runs = sorted([p for p in base_dir.glob("run_*") if p.is_dir()])
    if not runs:
        raise FileNotFoundError(f"No run directories found in {base_dir}")
    return runs[-1]


def build_comparison(variant_to_summary: Dict[str, Path], out_dir: Path) -> None:
    loaded = {}
    for name, path in variant_to_summary.items():
        df = pd.read_csv(path).copy()
        df = df[["year", "accuracy", "log_loss", "draw_recall", "score_l1", "score_exact"]]
        df = df.rename(
            columns={
                "accuracy": f"accuracy_{name}",
                "log_loss": f"log_loss_{name}",
                "draw_recall": f"draw_recall_{name}",
                "score_l1": f"score_l1_{name}",
                "score_exact": f"score_exact_{name}",
            }
        )
        loaded[name] = df

    merged = None
    for _, df in loaded.items():
        merged = df if merged is None else merged.merge(df, on="year", how="outer")

    if merged is None:
        raise ValueError("No summary data to compare")

    if "static" in loaded:
        for variant in loaded:
            if variant == "static":
                continue
            merged[f"delta_accuracy_{variant}_vs_static"] = (
                merged.get(f"accuracy_{variant}") - merged.get("accuracy_static")
            )
            merged[f"delta_log_loss_{variant}_vs_static"] = (
                merged.get(f"log_loss_{variant}") - merged.get("log_loss_static")
            )

    merged = merged.sort_values("year")

    csv_path = out_dir / "comparison_summary.csv"
    merged.to_csv(csv_path, index=False)

    json_path = out_dir / "comparison_summary.json"
    json_path.write_text(merged.to_json(orient="records", indent=2), encoding="utf-8")

    # Small HTML table report
    rows = ""
    for _, row in merged.iterrows():
        row_cells = "".join(f"<td>{row[c]:.4f}</td>" if isinstance(row[c], float) else f"<td>{row[c]}</td>" for c in merged.columns)
        rows += f"<tr>{row_cells}</tr>"

    headers = "".join(f"<th>{c}</th>" for c in merged.columns)

    html = f"""<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>Historical Quality Pipeline Comparison</title>
  <style>
    body {{ font-family: Cambria, Georgia, serif; margin: 0; padding: 18px; background: #f7f9fc; color: #13233f; }}
    .card {{ background: #fff; border: 1px solid #dce4f1; border-radius: 10px; padding: 14px; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border: 1px solid #dce4f1; padding: 6px 8px; font-size: 13px; text-align: left; }}
    th {{ background: #edf3fb; }}
  </style>
</head>
<body>
  <div class=\"card\">
    <h1>Historical Quality Pipeline Comparison</h1>
    <table>
      <tr>{headers}</tr>
      {rows}
    </table>
  </div>
</body>
</html>
"""
    html_path = out_dir / "comparison_summary.html"
    html_path.write_text(html, encoding="utf-8")

    print("\nComparison artifacts:")
    print(f"  CSV : {csv_path}")
    print(f"  JSON: {json_path}")
    print(f"  HTML: {html_path}")


def main() -> None:
    args = parse_args()
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    pipeline_root = Path(args.output_dir) / run_id
    pipeline_root.mkdir(parents=True, exist_ok=True)

    years_args = [str(y) for y in args.years] if args.years else []

    # 1) Build snapshots
    build_cmd = [
        sys.executable,
        "scripts/build_historical_feature_snapshots.py",
        "--team-features-file",
        args.team_features_file,
        "--output-dir",
        args.snapshot_dir,
        "--fallback-intl-max-matches",
        str(args.fallback_intl_max_matches),
    ]
    if args.intl_matches_file:
        build_cmd.extend(["--intl-matches-file", args.intl_matches_file])
    if args.auto_fetch_intl_history:
        build_cmd.append("--auto-fetch-intl-history")
    run_cmd(build_cmd, "STEP 1/4 - BUILD SNAPSHOTS")

    # 2) Validate snapshots
    validate_cmd = [
        sys.executable,
        "scripts/validate_historical_feature_snapshots.py",
        "--snapshot-dir",
        args.snapshot_dir,
        "--min-team-coverage",
        str(args.snapshot_min_team_coverage),
        "--max-imputed-pct",
        str(args.snapshot_max_imputed_pct),
        "--latest-per-year",
    ]

    try:
        run_cmd(validate_cmd, "STEP 2/4 - VALIDATE SNAPSHOTS")
    except subprocess.CalledProcessError:
        print("\nSnapshot validation failed under strict thresholds. Continuing to run strict backtest variant for explicit failure behavior.")

    variant_to_summary: Dict[str, Path] = {}

    # 3a) Snapshot strict variant
    snapshot_variant_base = pipeline_root / "variant_snapshot"
    snapshot_variant_base.mkdir(parents=True, exist_ok=True)

    snapshot_cmd = [
        sys.executable,
        "scripts/backtest_historical_world_cups.py",
        "--mode",
        args.mode,
        "--team-features-file",
        args.team_features_file,
        "--snapshot-dir",
        args.snapshot_dir,
        "--require-valid-snapshots",
        "--snapshot-min-team-coverage",
        str(args.snapshot_min_team_coverage),
        "--snapshot-max-imputed-pct",
        str(args.snapshot_max_imputed_pct),
        "--output-dir",
        str(snapshot_variant_base),
        "--root-html-output",
        str(pipeline_root / "historical_snapshot_strict.html"),
    ]
    if years_args:
        snapshot_cmd.extend(["--years", *years_args])

    snapshot_passed = True
    try:
        run_cmd(snapshot_cmd, "STEP 3/4 - SNAPSHOT STRICT BACKTEST")
        snap_run_dir = newest_run_dir(snapshot_variant_base)
        variant_to_summary["snapshot"] = snap_run_dir / "wc_backtest_summary.csv"
    except subprocess.CalledProcessError:
        snapshot_passed = False
        print("\nSnapshot strict backtest failed due to quality gates. This is expected when data quality thresholds are intentionally strict.")

    # 3b/c) Baseline variants
    if not args.skip_baselines:
        for variant_name, extra in [
            ("static", []),
            ("foldsafe", ["--fold-safe-cohesion"]),
        ]:
            base = pipeline_root / f"variant_{variant_name}"
            base.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "scripts/backtest_historical_world_cups.py",
                "--mode",
                args.mode,
                "--team-features-file",
                args.team_features_file,
                "--output-dir",
                str(base),
                "--root-html-output",
                str(pipeline_root / f"historical_{variant_name}.html"),
                *extra,
            ]
            if years_args:
                cmd.extend(["--years", *years_args])
            run_cmd(cmd, f"STEP 3/4 - {variant_name.upper()} BASELINE BACKTEST")
            run_dir = newest_run_dir(base)
            variant_to_summary[variant_name] = run_dir / "wc_backtest_summary.csv"

    # 4) Comparison report
    if variant_to_summary:
        build_comparison(variant_to_summary, pipeline_root)

    manifest = {
        "created_at": datetime.now().isoformat(),
        "run_id": run_id,
        "params": vars(args),
        "snapshot_strict_passed": snapshot_passed,
        "variant_summary_files": {k: str(v) for k, v in variant_to_summary.items()},
    }
    manifest_path = pipeline_root / "pipeline_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print("HISTORICAL QUALITY PIPELINE COMPLETE")
    print("=" * 90)
    print(f"Pipeline root: {pipeline_root}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
