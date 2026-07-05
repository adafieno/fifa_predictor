"""
Fetch WC2026 group-stage results from public feeds and convert to local CSV.

Primary feed:
- OpenFootball JSON (public GitHub raw URL)

Output:
- data/raw/wc2026_group_stage_actual_results.csv
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Any

import pandas as pd
import requests

OPENFOOTBALL_URL = "https://raw.githubusercontent.com/openfootball/world-cup.json/master/2026/worldcup.json"
SCHEDULE_CSV = Path("data/wc2026_group_stage_matches.csv")
OUTPUT_CSV = Path("data/raw/wc2026_group_stage_actual_results.csv")

TEAM_NAME_MAP = {
    "Korea Republic": "South Korea",
    "South Korea": "South Korea",
    "Czechia": "Czech Republic",
    "Czech Republic": "Czech Republic",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "USA": "United States",
    "Curaçao": "Curacao",
}


def normalize_team_name(name: str) -> str:
    return TEAM_NAME_MAP.get(name, name)


def fixture_key(group_id: str, team1: str, team2: str) -> Tuple[str, str, str]:
    a, b = sorted([normalize_team_name(team1), normalize_team_name(team2)])
    return group_id, a, b


def fetch_openfootball_payload() -> Dict[str, Any]:
    headers = {"User-Agent": "fifa-predictor-feed/1.0"}
    resp = requests.get(OPENFOOTBALL_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()


def extract_group_results(payload: Dict[str, Any]) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    matches = payload.get("matches", [])
    result_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for match in matches:
        group_label = str(match.get("group", ""))
        if not group_label.startswith("Group "):
            continue

        group_id = group_label.replace("Group ", "").strip()
        team1 = str(match.get("team1", "")).strip()
        team2 = str(match.get("team2", "")).strip()

        if not team1 or not team2 or not group_id:
            continue

        score = match.get("score") if isinstance(match.get("score"), dict) else None
        ft = score.get("ft") if isinstance(score, dict) else None

        if isinstance(ft, list) and len(ft) == 2 and all(v is not None for v in ft):
            team1_score, team2_score = int(ft[0]), int(ft[1])
            status = "completed"
        else:
            team1_score, team2_score = None, None
            status = "pending"

        key = fixture_key(group_id, team1, team2)
        result_map[key] = {
            "team1_score": team1_score,
            "team2_score": team2_score,
            "status": status,
            "source": "openfootball",
            "source_team1": normalize_team_name(team1),
            "source_team2": normalize_team_name(team2),
        }

    return result_map


def build_output(schedule_df: pd.DataFrame, result_map: Dict[Tuple[str, str, str], Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    now_iso = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

    for _, row in schedule_df.iterrows():
        group_id = str(row["group"]).strip()
        team1 = str(row["team1"]).strip()
        team2 = str(row["team2"]).strip()
        key = fixture_key(group_id, team1, team2)

        result = result_map.get(
            key,
            {
                "team1_score": None,
                "team2_score": None,
                "status": "pending",
                "source": "openfootball",
                "source_team1": normalize_team_name(team1),
                "source_team2": normalize_team_name(team2),
            },
        )

        # Align scores to schedule orientation to avoid reversed scorelines.
        schedule_t1 = normalize_team_name(team1)
        schedule_t2 = normalize_team_name(team2)
        src_t1 = result.get("source_team1")
        src_t2 = result.get("source_team2")
        out_s1 = result["team1_score"]
        out_s2 = result["team2_score"]
        if src_t1 == schedule_t2 and src_t2 == schedule_t1:
            out_s1, out_s2 = out_s2, out_s1

        rows.append(
            {
                "match_id": int(row["match_id"]),
                "date": str(row["date"]).strip(),
                "time_et": str(row["time_et"]).strip(),
                "group": group_id,
                "team1": team1,
                "team2": team2,
                "team1_score": out_s1,
                "team2_score": out_s2,
                "status": result["status"],
                "source": result["source"],
                "source_updated_at": now_iso,
            }
        )

    out = pd.DataFrame(rows).sort_values("match_id").reset_index(drop=True)
    return out


def main() -> None:
    if not SCHEDULE_CSV.exists():
        raise FileNotFoundError(f"Schedule CSV not found: {SCHEDULE_CSV}")

    schedule_df = pd.read_csv(SCHEDULE_CSV)
    payload = fetch_openfootball_payload()
    result_map = extract_group_results(payload)

    output_df = build_output(schedule_df, result_map)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(OUTPUT_CSV, index=False)

    completed = int((output_df["status"] == "completed").sum())
    pending = int((output_df["status"] == "pending").sum())

    print(f"Saved: {OUTPUT_CSV}")
    print(f"Total group fixtures: {len(output_df)}")
    print(f"Completed: {completed}")
    print(f"Pending: {pending}")


if __name__ == "__main__":
    main()
