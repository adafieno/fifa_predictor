"""
Build historical tournament feature snapshots.

For each World Cup year in historical results, generate a feature table where
match-derived features are computed using only matches strictly before a
pre-tournament cutoff date (default: June 1 of that year).

Outputs:
- Snapshot parquet per year under data/silver/teams/historical_snapshots/
- Coverage report CSV for auditability
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build historical World Cup feature snapshots by year.")
    parser.add_argument(
        "--team-features-file",
        default=None,
        help="Base team features parquet. Defaults to latest team_features_historical_backfill_*.parquet or team_features_*.parquet.",
    )
    parser.add_argument(
        "--historical-matches-file",
        default=None,
        help="Historical WC matches parquet. Defaults to latest wc_historical_results_*.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/silver/teams/historical_snapshots",
        help="Output directory for per-year snapshot parquets.",
    )
    parser.add_argument(
        "--cutoff-month-day",
        default="06-01",
        help="Cutoff month-day in MM-DD format. Default is 06-01.",
    )
    parser.add_argument(
        "--intl-matches-file",
        default=None,
        help="Optional international matches parquet/csv for fallback priors. Defaults to latest data/bronze/intl_matches/*.parquet.",
    )
    parser.add_argument(
        "--auto-fetch-intl-history",
        action="store_true",
        help="If local intl matches do not include pre-2010 history, fetch full historical results CSV and cache to bronze.",
    )
    parser.add_argument(
        "--fallback-intl-max-matches",
        type=int,
        default=40,
        help="Maximum pre-cutoff international matches per team to use for fallback stats.",
    )
    return parser.parse_args()


def _pick_base_team_file(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Team feature file not found: {p}")
        return p

    silver_dir = Path("data/silver/teams")
    backfill = sorted(silver_dir.glob("team_features_historical_backfill_*.parquet"))
    if backfill:
        return backfill[-1]

    generic = sorted(silver_dir.glob("team_features_*.parquet"))
    if not generic:
        raise FileNotFoundError("No team feature parquet found in data/silver/teams")
    return generic[-1]


def _pick_hist_file(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Historical matches file not found: {p}")
        return p

    files = sorted(Path("data/bronze/match_results").glob("wc_historical_results_*.parquet"))
    if not files:
        raise FileNotFoundError("No historical WC results found in data/bronze/match_results")
    return files[-1]


def _pick_intl_file(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"International matches file not found: {p}")
        return p

    files = sorted(Path("data/bronze/intl_matches").glob("intl_matches_*.parquet"))
    if not files:
        return None
    return files[-1]


def _load_intl_matches(intl_file: Path | None) -> pd.DataFrame:
    if intl_file is None:
        return pd.DataFrame()

    if intl_file.suffix.lower() == ".csv":
        df = pd.read_csv(intl_file)
    else:
        df = pd.read_parquet(intl_file)

    rename_map = {
        "home_team": "team_1",
        "away_team": "team_2",
        "home_score": "team_1_score",
        "away_score": "team_2_score",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    required = {"date", "team_1", "team_2", "team_1_score", "team_2_score"}
    if not required.issubset(set(df.columns)):
        return pd.DataFrame()

    out = df[["date", "team_1", "team_2", "team_1_score", "team_2_score"]].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["team_1_score"] = pd.to_numeric(out["team_1_score"], errors="coerce")
    out["team_2_score"] = pd.to_numeric(out["team_2_score"], errors="coerce")
    out = out.dropna(subset=["date", "team_1", "team_2", "team_1_score", "team_2_score"])

    out["team_1_score"] = out["team_1_score"].astype(int)
    out["team_2_score"] = out["team_2_score"].astype(int)
    out["outcome_team1"] = np.where(
        out["team_1_score"] > out["team_2_score"],
        "Win",
        np.where(out["team_1_score"] < out["team_2_score"], "Loss", "Draw"),
    )
    return out


def _fetch_full_intl_history() -> Path:
    url = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
    raw = pd.read_csv(url)
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"]).copy()

    out = raw.rename(
        columns={
            "home_team": "team_1",
            "away_team": "team_2",
            "home_score": "team_1_score",
            "away_score": "team_2_score",
        }
    )
    out["team_1_score"] = pd.to_numeric(out["team_1_score"], errors="coerce")
    out["team_2_score"] = pd.to_numeric(out["team_2_score"], errors="coerce")
    out = out.dropna(subset=["team_1_score", "team_2_score"])
    out["team_1_score"] = out["team_1_score"].astype(int)
    out["team_2_score"] = out["team_2_score"].astype(int)

    out["outcome_team1"] = np.where(
        out["team_1_score"] > out["team_2_score"],
        "Win",
        np.where(out["team_1_score"] < out["team_2_score"], "Loss", "Draw"),
    )

    out_dir = Path("data/bronze/intl_matches")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"intl_matches_full_history_{ts}.parquet"
    out[["date", "team_1", "team_2", "team_1_score", "team_2_score", "outcome_team1"]].to_parquet(out_file, index=False)
    return out_file


def _team_stats_pre_cutoff(matches: pd.DataFrame, teams: List[str]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}

    for team in teams:
        t1 = matches[matches["team_1"] == team]
        t2 = matches[matches["team_2"] == team]
        mp = len(t1) + len(t2)

        if mp == 0:
            out[team] = {
                "matches_played": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "goals_for": 0.0,
                "goals_against": 0.0,
                "goal_diff": 0.0,
                "avg_goal_diff": 0.0,
                "avg_goals_for": 0.0,
                "avg_goals_against": 0.0,
                "points": 0,
                "points_per_game": 0.0,
                "win_pct": 0.0,
                "draw_rate": 0.0,
                "max_observation_date": pd.NaT,
            }
            continue

        wins = int((t1["outcome_team1"] == "Win").sum() + (t2["outcome_team1"] == "Loss").sum())
        draws = int((t1["outcome_team1"] == "Draw").sum() + (t2["outcome_team1"] == "Draw").sum())
        losses = int((t1["outcome_team1"] == "Loss").sum() + (t2["outcome_team1"] == "Win").sum())

        gf = float(t1["team_1_score"].sum() + t2["team_2_score"].sum())
        ga = float(t1["team_2_score"].sum() + t2["team_1_score"].sum())

        points = wins * 3 + draws
        ppg = points / mp
        win_pct = wins / mp
        draw_rate = draws / mp
        gd = gf - ga

        max_date = pd.concat([t1["date"], t2["date"]]).max()

        out[team] = {
            "matches_played": mp,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "goals_for": gf,
            "goals_against": ga,
            "goal_diff": gd,
            "avg_goal_diff": gd / mp,
            "avg_goals_for": gf / mp,
            "avg_goals_against": ga / mp,
            "points": points,
            "points_per_game": ppg,
            "win_pct": win_pct,
            "draw_rate": draw_rate,
            "max_observation_date": max_date,
        }

    return out


def _cohesion_from_stats(stats: Dict[str, dict]) -> Dict[str, float]:
    rows = []
    for team, s in stats.items():
        rows.append({"team_name": team, "ppg": s["points_per_game"], "draw_rate": s["draw_rate"]})

    df = pd.DataFrame(rows)
    if df.empty:
        return {}

    ppg_min = float(df["ppg"].min())
    ppg_max = float(df["ppg"].max())
    denom = (ppg_max - ppg_min) if (ppg_max - ppg_min) > 1e-9 else 1.0
    df["ppg_norm"] = (df["ppg"] - ppg_min) / denom
    df["cohesion"] = (0.25 + 0.55 * df["ppg_norm"] + 0.20 * df["draw_rate"]).clip(0.20, 0.95)
    return df.set_index("team_name")["cohesion"].to_dict()


def _fallback_stats_from_intl(
    intl_matches: pd.DataFrame,
    teams: List[str],
    cutoff: pd.Timestamp,
    max_matches: int,
) -> Dict[str, dict]:
    if intl_matches.empty:
        return {}

    pre = intl_matches[intl_matches["date"] < cutoff].copy()
    if pre.empty:
        return {}

    out: Dict[str, dict] = {}
    for team in teams:
        t1 = pre[pre["team_1"] == team].sort_values("date", ascending=False).head(max_matches)
        t2 = pre[pre["team_2"] == team].sort_values("date", ascending=False).head(max_matches)

        matches = pd.concat([t1, t2], ignore_index=True).sort_values("date", ascending=False).head(max_matches)
        if matches.empty:
            continue

        m1 = matches[matches["team_1"] == team]
        m2 = matches[matches["team_2"] == team]

        mp = len(matches)
        wins = int((m1["outcome_team1"] == "Win").sum() + (m2["outcome_team1"] == "Loss").sum())
        draws = int((m1["outcome_team1"] == "Draw").sum() + (m2["outcome_team1"] == "Draw").sum())
        losses = int((m1["outcome_team1"] == "Loss").sum() + (m2["outcome_team1"] == "Win").sum())

        gf = float(m1["team_1_score"].sum() + m2["team_2_score"].sum())
        ga = float(m1["team_2_score"].sum() + m2["team_1_score"].sum())

        points = wins * 3 + draws
        ppg = points / mp if mp else 0.0
        gd = gf - ga

        out[team] = {
            "matches_played": mp,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "goals_for": gf,
            "goals_against": ga,
            "goal_diff": gd,
            "avg_goal_diff": gd / mp if mp else 0.0,
            "avg_goals_for": gf / mp if mp else 0.0,
            "avg_goals_against": ga / mp if mp else 0.0,
            "points": points,
            "points_per_game": ppg,
            "win_pct": wins / mp if mp else 0.0,
            "draw_rate": draws / mp if mp else 0.0,
            "max_observation_date": matches["date"].max(),
            "stats_source": "intl_fallback",
        }

    return out


def build_snapshots() -> None:
    args = parse_args()

    team_file = _pick_base_team_file(args.team_features_file)
    hist_file = _pick_hist_file(args.historical_matches_file)

    base_df = pd.read_parquet(team_file).copy()
    hist_df = pd.read_parquet(hist_file).copy()
    hist_df["date"] = pd.to_datetime(hist_df["date"])

    intl_file = _pick_intl_file(args.intl_matches_file)
    intl_df = _load_intl_matches(intl_file)

    if args.auto_fetch_intl_history:
        min_date = pd.to_datetime(intl_df["date"], errors="coerce").min() if not intl_df.empty else pd.NaT
        if pd.isna(min_date) or min_date > pd.Timestamp("2010-01-01"):
            fetched = _fetch_full_intl_history()
            print(f"Fetched full international history for fallback priors: {fetched}")
            intl_df = _load_intl_matches(fetched)

    years = sorted(int(y) for y in hist_df["year"].unique())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_rows = []

    print("=" * 90)
    print("BUILD HISTORICAL FEATURE SNAPSHOTS")
    print("=" * 90)
    print(f"Base features: {team_file}")
    print(f"Historical matches: {hist_file}")
    if not intl_df.empty:
        print(
            "Intl fallback matches: "
            f"{len(intl_df)} rows ({intl_df['date'].min().date()} to {intl_df['date'].max().date()})"
        )
    else:
        print("Intl fallback matches: not available")
    print(f"Years: {years}")

    for year in years:
        cutoff = pd.Timestamp(f"{year}-{args.cutoff_month_day}")
        pre = hist_df[hist_df["date"] < cutoff].copy()

        year_teams = sorted(
            set(hist_df[hist_df["year"] == year]["team_1"]).union(set(hist_df[hist_df["year"] == year]["team_2"]))
        )

        stats = _team_stats_pre_cutoff(pre, year_teams)

        fallback_stats = _fallback_stats_from_intl(
            intl_matches=intl_df,
            teams=year_teams,
            cutoff=cutoff,
            max_matches=args.fallback_intl_max_matches,
        )

        for team in year_teams:
            if stats.get(team, {}).get("matches_played", 0) == 0 and team in fallback_stats:
                stats[team] = fallback_stats[team]

        cohesion_lookup = _cohesion_from_stats(stats)

        snap = base_df[base_df["team_name"].isin(year_teams)].copy()
        missing = sorted(set(year_teams) - set(snap["team_name"]))

        if missing:
            # Create synthetic rows from base medians for truly absent teams.
            med = base_df.median(numeric_only=True).to_dict()
            modes = {c: (base_df[c].mode(dropna=True).iloc[0] if len(base_df[c].mode(dropna=True)) else None)
                     for c in base_df.columns if c not in med}
            add_rows = []
            for t in missing:
                row = {}
                for c in base_df.columns:
                    row[c] = float(med[c]) if c in med else modes[c]
                row["team_name"] = t
                row["source"] = "historical_snapshot_backfill"
                add_rows.append(row)
            snap = pd.concat([snap, pd.DataFrame(add_rows)], ignore_index=True)

        # Update dynamic stats from pre-cutoff data.
        for c in [
            "matches_played", "wins", "draws", "losses", "goals_for", "goals_against",
            "goal_diff", "avg_goal_diff", "avg_goals_for", "avg_goals_against",
            "points", "points_per_game", "win_pct"
        ]:
            if c in snap.columns:
                snap[c] = snap["team_name"].map(lambda t: stats[t][c] if t in stats else snap.loc[snap["team_name"] == t, c].iloc[0])

        if "attack_strength" in snap.columns and "avg_goals_for" in snap.columns:
            snap["attack_strength"] = snap["avg_goals_for"]
        if "defense_strength" in snap.columns and "avg_goals_against" in snap.columns:
            snap["defense_strength"] = 3.0 - snap["avg_goals_against"]

        if "team_cohesion_score" in snap.columns:
            snap["team_cohesion_score"] = snap["team_name"].map(lambda t: cohesion_lookup.get(t, 0.5))

        # Provenance / quality fields.
        snap["snapshot_year"] = year
        snap["snapshot_cutoff_date"] = cutoff.date().isoformat()
        snap["stats_source"] = snap["team_name"].map(lambda t: stats.get(t, {}).get("stats_source", "wc_pre_cutoff"))
        snap["max_observation_date"] = snap["team_name"].map(
            lambda t: stats[t]["max_observation_date"].date().isoformat() if (t in stats and pd.notna(stats[t]["max_observation_date"])) else None
        )
        snap["imputed_flag"] = snap["team_name"].map(lambda t: int(t in missing or stats.get(t, {}).get("matches_played", 0) == 0))
        snap["data_confidence_score"] = np.where(
            snap["imputed_flag"] == 1,
            0.45,
            np.where(
                snap["stats_source"] == "intl_fallback",
                np.clip(0.55 + 0.006 * snap["matches_played"].astype(float), 0.55, 0.85),
                np.clip(0.60 + 0.01 * snap["matches_played"].astype(float), 0.60, 0.95),
            ),
        )

        out_file = out_dir / f"team_features_snapshot_{year}_{run_ts}.parquet"
        snap.to_parquet(out_file, index=False)

        coverage = float(snap["team_name"].nunique() / len(year_teams)) if year_teams else 1.0
        imputed_pct = float(snap["imputed_flag"].mean()) if len(snap) else 0.0

        report_rows.append(
            {
                "year": year,
                "cutoff_date": cutoff.date().isoformat(),
                "n_teams": len(year_teams),
                "n_rows": len(snap),
                "team_coverage": coverage,
                "imputed_pct": imputed_pct,
                "n_intl_fallback": int((snap["stats_source"] == "intl_fallback").sum()),
                "snapshot_file": str(out_file),
            }
        )

        print(
            f"{year}: teams={len(year_teams)} rows={len(snap)} coverage={coverage:.1%} "
            f"imputed={imputed_pct:.1%} -> {out_file.name}"
        )

    report_df = pd.DataFrame(report_rows)
    report_file = out_dir / f"historical_snapshot_report_{run_ts}.csv"
    report_df.to_csv(report_file, index=False)

    print("\n" + "=" * 90)
    print("SNAPSHOT BUILD COMPLETE")
    print("=" * 90)
    print(f"Report: {report_file}")


if __name__ == "__main__":
    build_snapshots()
