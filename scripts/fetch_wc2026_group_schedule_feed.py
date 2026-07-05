"""
Fetch WC2026 group-stage schedule from public feed and export to CSV.

Source:
- OpenFootball JSON feed

Outputs:
- data/wc2026_group_stage_matches_feed.csv
- Optional overwrite of data/wc2026_group_stage_matches.csv with --overwrite
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import requests

OPENFOOTBALL_URL = "https://raw.githubusercontent.com/openfootball/world-cup.json/master/2026/worldcup.json"
OUTPUT_FEED = Path("data/wc2026_group_stage_matches_feed.csv")
OUTPUT_MAIN = Path("data/wc2026_group_stage_matches.csv")

CITY_TO_REGION = {
    "Vancouver": "Western",
    "Seattle": "Western",
    "San Francisco": "Western",
    "Los Angeles": "Western",
    "Guadalajara": "Central",
    "Mexico City": "Central",
    "Monterrey": "Central",
    "Houston": "Central",
    "Dallas": "Central",
    "Kansas City": "Central",
    "Atlanta": "Eastern",
    "Miami": "Eastern",
    "Toronto": "Eastern",
    "Boston": "Eastern",
    "Philadelphia": "Eastern",
    "New York": "Eastern",
}

FEED_TO_LOCAL_TEAM_NAME = {
    "USA": "United States",
    "South Korea": "Korea Republic",
    "Czech Republic": "Czechia",
    "Curaçao": "Curacao",
}


def parse_time_to_et(time_str: str) -> str:
    """Convert feed time strings like '13:00 UTC-6' to ET (UTC-4) HH:MM."""
    m = re.match(r"^(\d{1,2}):(\d{2})\s+UTC([+-]\d+)$", str(time_str).strip())
    if not m:
        # Fallback: if unknown format, keep HH:MM if present; otherwise default noon.
        m2 = re.match(r"^(\d{1,2}):(\d{2})$", str(time_str).strip())
        if m2:
            hour = int(m2.group(1))
            minute = int(m2.group(2))
            return f"{hour:02d}:{minute:02d}"
        return "12:00"

    hour = int(m.group(1))
    minute = int(m.group(2))
    utc_offset = int(m.group(3))

    # Convert source local time to UTC, then UTC -> ET (UTC-4 in June)
    utc_hour = hour - utc_offset
    et_hour = (utc_hour - 4) % 24

    return f"{et_hour:02d}:{minute:02d}"


def map_venue_region(city: str) -> str:
    c = str(city).strip()
    if c in CITY_TO_REGION:
        return CITY_TO_REGION[c]
    # Coarse fallback by first token
    first = c.split(",")[0].strip()
    return CITY_TO_REGION.get(first, "Central")


def normalize_feed_team_name(name: str) -> str:
    n = str(name).strip()
    return FEED_TO_LOCAL_TEAM_NAME.get(n, n)


def main(overwrite: bool) -> None:
    headers = {"User-Agent": "fifa-predictor-feed/1.0"}
    resp = requests.get(OPENFOOTBALL_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    matches = payload.get("matches", [])
    group_matches = [m for m in matches if str(m.get("group", "")).startswith("Group ")]

    rows = []
    for m in group_matches:
        group_id = str(m["group"]).replace("Group ", "").strip()
        city = str(m.get("ground", "")).strip()
        rows.append(
            {
                "date": str(m.get("date", "")).strip(),
                "time_et": parse_time_to_et(str(m.get("time", "")).strip()),
                "team1": normalize_feed_team_name(m.get("team1", "")),
                "team2": normalize_feed_team_name(m.get("team2", "")),
                "group": group_id,
                "venue_region": map_venue_region(city),
            }
        )

    df = pd.DataFrame(rows)
    df["_sort_dt"] = pd.to_datetime(df["date"] + " " + df["time_et"], errors="coerce")
    df = df.sort_values(["_sort_dt", "group", "team1", "team2"]).drop(columns=["_sort_dt"]).reset_index(drop=True)
    df.insert(0, "match_id", range(1, len(df) + 1))

    OUTPUT_FEED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FEED, index=False)
    print(f"Saved feed schedule: {OUTPUT_FEED} ({len(df)} matches)")

    if overwrite:
        backup = OUTPUT_MAIN.with_name("wc2026_group_stage_matches_legacy.csv")
        if OUTPUT_MAIN.exists():
            OUTPUT_MAIN.replace(backup)
            print(f"Backed up existing schedule: {backup}")
        df.to_csv(OUTPUT_MAIN, index=False)
        print(f"Overwrote schedule: {OUTPUT_MAIN}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build WC2026 group schedule CSV from feed")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite data/wc2026_group_stage_matches.csv")
    args = parser.parse_args()
    main(overwrite=args.overwrite)
