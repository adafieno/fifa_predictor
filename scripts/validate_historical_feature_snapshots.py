"""
Validate historical feature snapshots for leakage and coverage.

Checks:
- required columns exist
- max_observation_date <= snapshot_cutoff_date when populated
- team coverage and imputation thresholds
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List

import pandas as pd


REQUIRED_COLUMNS = [
    "team_name",
    "snapshot_year",
    "snapshot_cutoff_date",
    "imputed_flag",
    "data_confidence_score",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate historical snapshot parquet files.")
    parser.add_argument(
        "--snapshot-dir",
        default="data/silver/teams/historical_snapshots",
        help="Directory containing team_features_snapshot_*.parquet files.",
    )
    parser.add_argument(
        "--min-team-coverage",
        type=float,
        default=0.98,
        help="Minimum required team coverage ratio.",
    )
    parser.add_argument(
        "--max-imputed-pct",
        type=float,
        default=0.30,
        help="Maximum allowed imputed ratio.",
    )
    parser.add_argument(
        "--latest-per-year",
        action="store_true",
        help="Validate only the latest snapshot file for each tournament year.",
    )
    return parser.parse_args()


def _select_latest_per_year(files: List[Path]) -> List[Path]:
    pattern = re.compile(r"team_features_snapshot_(\d{4})_(\d{8}_\d{6})\.parquet$")
    latest = {}
    for f in files:
        m = pattern.match(f.name)
        if not m:
            continue
        year = int(m.group(1))
        ts = m.group(2)
        cur = latest.get(year)
        if cur is None or ts > cur[0]:
            latest[year] = (ts, f)

    selected = [v[1] for _, v in sorted(latest.items(), key=lambda x: x[0])]
    return selected


def validate_file(path: Path, min_cov: float, max_imp: float) -> List[str]:
    errors: List[str] = []
    df = pd.read_parquet(path)

    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            errors.append(f"{path.name}: missing required column {col}")

    if errors:
        return errors

    # Coverage: no null team names and no duplicates.
    n_rows = len(df)
    n_unique = df["team_name"].nunique(dropna=True)
    coverage = (n_unique / n_rows) if n_rows else 1.0
    if coverage < min_cov:
        errors.append(f"{path.name}: low team coverage {coverage:.3f} < {min_cov:.3f}")

    # Imputation ratio threshold.
    imputed_pct = float(df["imputed_flag"].fillna(1).astype(float).mean()) if n_rows else 0.0
    if imputed_pct > max_imp:
        errors.append(f"{path.name}: imputed ratio {imputed_pct:.3f} > {max_imp:.3f}")

    # Leakage check: max_observation_date cannot exceed cutoff.
    if "max_observation_date" in df.columns:
        cutoff = pd.to_datetime(df["snapshot_cutoff_date"], errors="coerce")
        observed = pd.to_datetime(df["max_observation_date"], errors="coerce")
        bad = (observed.notna()) & (cutoff.notna()) & (observed > cutoff)
        if bad.any():
            count = int(bad.sum())
            errors.append(f"{path.name}: leakage check failed for {count} rows (max_observation_date > snapshot_cutoff_date)")

    # Confidence score range.
    conf = pd.to_numeric(df["data_confidence_score"], errors="coerce")
    if conf.isna().any():
        errors.append(f"{path.name}: data_confidence_score contains NaN")
    else:
        out_of_range = ((conf < 0.0) | (conf > 1.0)).sum()
        if out_of_range:
            errors.append(f"{path.name}: data_confidence_score out of [0,1] for {int(out_of_range)} rows")

    return errors


def main() -> None:
    args = parse_args()
    snapshot_dir = Path(args.snapshot_dir)
    files = sorted(snapshot_dir.glob("team_features_snapshot_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No snapshot files found in {snapshot_dir}")

    if args.latest_per_year:
        files = _select_latest_per_year(files)
        if not files:
            raise FileNotFoundError(
                f"No timestamped snapshot files found in {snapshot_dir} for --latest-per-year"
            )

    all_errors: List[str] = []

    print("=" * 90)
    print("VALIDATE HISTORICAL SNAPSHOTS")
    print("=" * 90)
    print(f"Snapshot dir: {snapshot_dir}")
    if args.latest_per_year:
        print("Mode: latest snapshot per year")

    for f in files:
        errs = validate_file(f, args.min_team_coverage, args.max_imputed_pct)
        if errs:
            all_errors.extend(errs)
            print(f"FAIL: {f.name}")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"OK: {f.name}")

    if all_errors:
        print("\nValidation failed.")
        raise SystemExit(1)

    print("\nAll snapshot files passed validation.")


if __name__ == "__main__":
    main()
