"""
Backfill historical World Cup team features for missing teams.

Creates a new parquet file containing the current team feature table plus
data-driven rows for historical teams that are missing in the current 48-team set.

Backfilled rows emphasize non-default historical signals:
- avg_goals_for / avg_goals_against from historical WC matches
- win_pct, points_per_game, goal differential stats
- team_cohesion_score derived from historical performance percentile
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from pandas.api.types import is_categorical_dtype


CONCACAF_TEAMS = {
    "United States", "Canada", "Mexico", "Panama", "Haiti", "Curacao", "Curaçao"
}

AMERICAS_EXTRA = {"Brazil", "Argentina", "Uruguay", "Colombia", "Ecuador", "Paraguay", "Chile", "Peru", "Costa Rica"}

EUROPE_TEAMS = {
    "England", "France", "Spain", "Germany", "Portugal", "Belgium", "Netherlands", "Croatia",
    "Italy", "Switzerland", "Austria", "Czech Republic", "Norway", "Scotland", "Sweden", "Turkey",
    "Bosnia and Herzegovina", "Denmark", "Poland", "Russia", "Serbia", "Slovakia", "Slovenia", "Wales", "Greece", "Iceland",
}


def _safe_div(n: float, d: float, default: float = 0.0) -> float:
    return float(n / d) if d else float(default)


def _build_historical_team_stats(matches_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    teams = sorted(set(matches_df["team_1"]).union(set(matches_df["team_2"])))

    for team in teams:
        t1 = matches_df[matches_df["team_1"] == team].copy()
        t2 = matches_df[matches_df["team_2"] == team].copy()

        mp = len(t1) + len(t2)
        wins = int((t1["outcome_team1"] == "Win").sum() + (t2["outcome_team1"] == "Loss").sum())
        draws = int((t1["outcome_team1"] == "Draw").sum() + (t2["outcome_team1"] == "Draw").sum())
        losses = int((t1["outcome_team1"] == "Loss").sum() + (t2["outcome_team1"] == "Win").sum())

        gf = int(t1["team_1_score"].sum() + t2["team_2_score"].sum())
        ga = int(t1["team_2_score"].sum() + t2["team_1_score"].sum())

        points = wins * 3 + draws
        ppg = _safe_div(points, mp)
        gd = gf - ga
        gd_pg = _safe_div(gd, mp)
        win_pct = _safe_div(wins, mp)
        draw_rate = _safe_div(draws, mp)

        rows.append(
            {
                "team_name": team,
                "matches_played": mp,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "goals_for": gf,
                "goals_against": ga,
                "goal_diff": gd,
                "avg_goal_diff": gd_pg,
                "avg_goals_for": _safe_div(gf, mp),
                "avg_goals_against": _safe_div(ga, mp),
                "win_pct": win_pct,
                "draw_rate": draw_rate,
                "points": points,
                "points_per_game": ppg,
                "attack_strength": _safe_div(gf, mp),
                "defense_strength": 3.0 - _safe_div(ga, mp),
                "historical_strength": 0.7 * ppg + 0.3 * (gd_pg + 1.5),
            }
        )

    return pd.DataFrame(rows)


def _compute_host_and_travel_fields(team: str) -> Dict[str, float]:
    host_nation = int(team in {"United States", "Canada", "Mexico"})
    host_usa = int(team == "United States")
    host_canada = int(team == "Canada")
    host_mexico = int(team == "Mexico")

    concacaf = int(team in CONCACAF_TEAMS)
    americas = int(team in (CONCACAF_TEAMS | AMERICAS_EXTRA))

    travel_distance_category = 3
    if host_nation:
        travel_distance_category = 0
    elif americas:
        travel_distance_category = 1
    elif team in EUROPE_TEAMS:
        travel_distance_category = 2

    travel_burden_norm = travel_distance_category / 3.0
    home_advantage_score = np.clip(
        host_nation * 1.0 + concacaf * 0.4 + americas * 0.2 - travel_burden_norm * 0.3,
        0,
        1.5,
    )

    return {
        "host_nation": host_nation,
        "host_usa": host_usa,
        "host_canada": host_canada,
        "host_mexico": host_mexico,
        "concacaf_advantage": concacaf,
        "americas_advantage": americas,
        "travel_distance_category": travel_distance_category,
        "travel_burden_norm": float(travel_burden_norm),
        "home_advantage_score": float(home_advantage_score),
    }


def main() -> None:
    team_file = sorted(Path("data/silver/teams").glob("team_features_*.parquet"))[-1]
    match_file = sorted(Path("data/bronze/match_results").glob("wc_historical_results_*.parquet"))[-1]

    team_df = pd.read_parquet(team_file).copy()
    match_df = pd.read_parquet(match_file).copy()

    hist_stats = _build_historical_team_stats(match_df)

    current_teams = set(team_df["team_name"])
    all_hist_teams = set(hist_stats["team_name"])
    missing_teams = sorted(all_hist_teams - current_teams)

    print(f"Current team features file: {team_file}")
    print(f"Historical match file: {match_file}")
    print(f"Missing teams to backfill: {len(missing_teams)}")

    numeric_medians = team_df.median(numeric_only=True).to_dict()
    categorical_modes = {}
    for col in team_df.columns:
        if col not in numeric_medians:
            mode = team_df[col].mode(dropna=True)
            categorical_modes[col] = mode.iloc[0] if len(mode) > 0 else None

    # Build percentile map from historical strength across all historical teams.
    hist_rank = hist_stats[["team_name", "historical_strength"]].copy()
    hist_rank["percentile"] = hist_rank["historical_strength"].rank(method="average", pct=True)
    percentile_lookup = hist_rank.set_index("team_name")["percentile"].to_dict()

    fifa_points_series = team_df["fifa_points"].dropna().astype(float)
    rank_series = team_df["rank"].dropna().astype(float)
    squad_rank_series = team_df["squad_value_rank"].dropna().astype(float)

    backfilled_rows = []
    today = datetime.now().date().isoformat()

    for team in missing_teams:
        row = {}
        for col in team_df.columns:
            if col in numeric_medians:
                row[col] = float(numeric_medians[col])
            else:
                row[col] = categorical_modes.get(col)

        s = hist_stats[hist_stats["team_name"] == team].iloc[0]
        p = float(percentile_lookup.get(team, 0.5))

        row["team_name"] = team
        row["as_of_date"] = today
        row["source"] = "historical_backfill"

        # Historical WC-driven stats.
        for c in [
            "matches_played", "wins", "draws", "losses", "goals_for", "goals_against",
            "win_pct", "avg_goals_for", "avg_goals_against", "goal_diff", "avg_goal_diff",
            "points", "points_per_game", "attack_strength", "defense_strength",
        ]:
            if c in row:
                row[c] = float(s[c]) if isinstance(s[c], (float, np.floating)) else int(s[c])

        # Non-default data-driven FIFA-like calibration.
        row["fifa_points"] = float(np.quantile(fifa_points_series, p))
        # Better teams should have lower rank numbers.
        row["rank"] = float(np.quantile(rank_series, max(0.0, 1.0 - p)))
        row["squad_value_rank"] = float(np.quantile(squad_rank_series, max(0.0, 1.0 - p)))

        # Derived normalizations used by downstream logic.
        if "fifa_points_norm" in row:
            min_fp = float(team_df["fifa_points"].min())
            max_fp = float(team_df["fifa_points"].max())
            row["fifa_points_norm"] = (row["fifa_points"] - min_fp) / (max_fp - min_fp + 1e-9)

        if "log_population" in row and "population" in row:
            row["log_population"] = float(np.log1p(max(row["population"], 0)))
        if "log_gdp_per_capita" in row and "gdp_per_capita" in row:
            row["log_gdp_per_capita"] = float(np.log1p(max(row["gdp_per_capita"], 0)))
        if "log_squad_value" in row and "squad_value_millions_eur" in row:
            row["log_squad_value"] = float(np.log1p(max(row["squad_value_millions_eur"], 0)))

        # Data-driven cohesion score from historical performance + draw profile.
        draw_rate = float(s["draw_rate"])
        cohesion = np.clip(0.30 + 0.55 * p + 0.15 * draw_rate, 0.20, 0.95)
        if "team_cohesion_score" in row:
            row["team_cohesion_score"] = float(cohesion)
        if "cohesion_risk_level" in row:
            if cohesion >= 0.75:
                row["cohesion_risk_level"] = "LOW"
            elif cohesion >= 0.55:
                row["cohesion_risk_level"] = "MEDIUM"
            else:
                row["cohesion_risk_level"] = "HIGH"

        # Keep a plausible composite score and tier tied to historical performance.
        if "strength_composite" in row:
            row["strength_composite"] = float(np.clip(0.20 + 0.70 * p, 0.05, 0.98))
        if "team_tier" in row:
            sc = row.get("strength_composite", 0.5)
            if sc < 0.3:
                row["team_tier"] = "Tier 4"
            elif sc < 0.5:
                row["team_tier"] = "Tier 3"
            elif sc < 0.7:
                row["team_tier"] = "Tier 2"
            else:
                row["team_tier"] = "Tier 1"

        if "economic_power" in row and "log_gdp_per_capita" in row and "log_population" in row:
            row["economic_power"] = float(row["log_gdp_per_capita"] * row["log_population"])

        # WC2026 host/travel fields.
        for k, v in _compute_host_and_travel_fields(team).items():
            if k in row:
                row[k] = v

        backfilled_rows.append(row)

    backfill_df = pd.DataFrame(backfilled_rows, columns=team_df.columns)
    merged_df = pd.concat([team_df, backfill_df], ignore_index=True)

    # Ensure key modeling columns are fully populated.
    if "team_cohesion_score" in merged_df.columns:
        cohesion_med = float(merged_df["team_cohesion_score"].dropna().median())
        merged_df["team_cohesion_score"] = merged_df["team_cohesion_score"].fillna(cohesion_med)
    if "cohesion_risk_level" in merged_df.columns and "team_cohesion_score" in merged_df.columns:
        def _risk_from_score(x: float) -> str:
            if x >= 0.75:
                return "LOW"
            if x >= 0.55:
                return "MEDIUM"
            return "HIGH"

        missing_risk = merged_df["cohesion_risk_level"].isna() | (merged_df["cohesion_risk_level"].astype(str).str.lower() == "nan")
        merged_df.loc[missing_risk, "cohesion_risk_level"] = merged_df.loc[missing_risk, "team_cohesion_score"].map(_risk_from_score)

    # Normalize dtypes to match source table for robust parquet serialization.
    for col in team_df.columns:
        source_dtype = team_df[col].dtype

        if is_categorical_dtype(source_dtype):
            merged_df[col] = merged_df[col].astype("category")
            continue

        if pd.api.types.is_integer_dtype(source_dtype):
            merged_df[col] = pd.to_numeric(merged_df[col], errors="coerce")
            fill_val = int(team_df[col].median()) if len(team_df[col].dropna()) else 0
            merged_df[col] = merged_df[col].fillna(fill_val).astype(source_dtype)
            continue

        if pd.api.types.is_float_dtype(source_dtype):
            merged_df[col] = pd.to_numeric(merged_df[col], errors="coerce").astype(source_dtype)
            continue

        # Object/string-like columns
        merged_df[col] = merged_df[col].astype(str)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = Path("data/silver/teams") / f"team_features_historical_backfill_{timestamp}.parquet"
    merged_df.to_parquet(out_file, index=False)

    print("\nBackfill complete")
    print(f"Added rows: {len(backfill_df)}")
    print(f"Total rows: {len(merged_df)}")
    print(f"Output: {out_file}")
    print("Added teams:")
    for t in missing_teams:
        print(f"  - {t}")


if __name__ == "__main__":
    main()
