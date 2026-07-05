"""Build official knockout bracket artifacts from ESPN scoreboard JSON.

Outputs:
- data/raw/wc2026_knockout_bracket_feed.csv  (normalized tabular feed)
- data/wc2026_knockout_progression.json      (winner-graph for R16/QF/SF/final/3rd)

This uses ESPN's machine-readable scoreboard API instead of parsing HTML pages.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

import requests

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard?dates={date}"
CORE_EVENT_BASE = "https://sports.core.api.espn.com/v2/sports/soccer/leagues/fifa.world/events/{event_id}?lang=en&region=us"
DATES = [
    "20260628", "20260629", "20260630", "20260701", "20260702", "20260703",
    "20260704", "20260705", "20260706", "20260707", "20260708", "20260709",
    "20260710", "20260711", "20260712", "20260713", "20260714", "20260715",
    "20260716", "20260717", "20260718", "20260719",
]
OUT_PATH = Path("data/wc2026_knockout_progression.json")
FEED_PATH = Path("data/raw/wc2026_knockout_bracket_feed.csv")
OVERRIDES_PATH = Path("data/wc2026_confirmed_r32_overrides.csv")


TEAM_NAME_MAP = {
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Curaçao": "Curacao",
    "Czechia": "Czech Republic",
    "Korea Republic": "South Korea",
}


def normalize_team_name(name: str) -> str:
    return TEAM_NAME_MAP.get(name, name)


def parse_slot(label: str) -> Optional[str]:
    label = str(label).strip()

    m = re.fullmatch(r"Group\s+([A-L])\s+Winner", label, flags=re.IGNORECASE)
    if m:
        return f"1{m.group(1).upper()}"

    m = re.fullmatch(r"Group\s+([A-L])\s+2nd\s+Place", label, flags=re.IGNORECASE)
    if m:
        return f"2{m.group(1).upper()}"

    m = re.fullmatch(r"Third\s+Place\s+Group\s+([A-L](?:/[A-L])*)", label, flags=re.IGNORECASE)
    if m:
        groups = "/".join(x.upper() for x in m.group(1).split("/"))
        return f"3({groups})"

    m = re.fullmatch(r"Round\s+of\s+32\s+(\d+)\s+Winner", label, flags=re.IGNORECASE)
    if m:
        return f"R32W{int(m.group(1))}"

    m = re.fullmatch(r"Round\s+of\s+16\s+(\d+)\s+Winner", label, flags=re.IGNORECASE)
    if m:
        return f"R16W{int(m.group(1))}"

    m = re.fullmatch(r"Quarterfinal\s+(\d+)\s+Winner", label, flags=re.IGNORECASE)
    if m:
        return f"QFW{int(m.group(1))}"

    m = re.fullmatch(r"Semifinal\s+(\d+)\s+Winner", label, flags=re.IGNORECASE)
    if m:
        return f"SFW{int(m.group(1))}"

    m = re.fullmatch(r"Semifinal\s+(\d+)\s+Loser", label, flags=re.IGNORECASE)
    if m:
        return f"SFL{int(m.group(1))}"

    return None


def infer_round(home_slot: Optional[str], away_slot: Optional[str], event_name: str) -> str:
    slots = [s for s in [home_slot, away_slot] if s]
    if any(s.startswith("R32W") for s in slots):
        return "round_of_16"
    if any(s.startswith("R16W") for s in slots):
        return "quarter_finals"
    if any(s.startswith("QFW") for s in slots):
        return "semi_finals"
    if any(s.startswith("SFL") for s in slots):
        return "third_place"
    if any(s.startswith("SFW") for s in slots):
        return "final"
    if "3rd-Place" in event_name or "Third-Place" in event_name:
        return "third_place"
    return "round_of_32"


def infer_round_from_match_number(match_number: Optional[int]) -> Optional[str]:
    """Infer knockout round directly from FIFA match-number ranges when available."""
    if match_number is None:
        return None
    try:
        mn = int(match_number)
    except Exception:
        return None

    # FIFA WC2026 knockout numbering in ESPN feed:
    # 73-88: R32, 89-96: R16, 97-100: QF, 101-102: SF, 103: 3rd, 104: Final
    if 73 <= mn <= 88:
        return "round_of_32"
    if 89 <= mn <= 96:
        return "round_of_16"
    if 97 <= mn <= 100:
        return "quarter_finals"
    if 101 <= mn <= 102:
        return "semi_finals"
    if mn == 103:
        return "third_place"
    if mn == 104:
        return "final"
    return None


def main() -> None:
    rows = []
    seen_event_ids = set()
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    })

    core_matchnum_cache: dict[str, int | None] = {}

    def get_core_match_number(event_id: str):
        if event_id in core_matchnum_cache:
            return core_matchnum_cache[event_id]
        try:
            resp = session.get(CORE_EVENT_BASE.format(event_id=event_id), timeout=20)
            resp.raise_for_status()
            data = resp.json()
            comp = (data.get('competitions') or [{}])[0]
            mn = comp.get('matchNumber')
            core_matchnum_cache[event_id] = int(mn) if mn is not None else None
        except Exception:
            core_matchnum_cache[event_id] = None
        return core_matchnum_cache[event_id]

    for d in DATES:
        url = BASE.format(date=d)
        resp = session.get(url, timeout=20)
        resp.raise_for_status()
        payload = resp.json()

        for event in payload.get("events", []):
            event_id = str(event.get("id", "")).strip()
            if not event_id or event_id in seen_event_ids:
                continue
            seen_event_ids.add(event_id)

            comp = (event.get("competitions") or [{}])[0]
            competitors = comp.get("competitors", [])
            if not competitors:
                continue

            home = next((c for c in competitors if str(c.get("homeAway", "")).lower() == "home"), competitors[0])
            away = next((c for c in competitors if str(c.get("homeAway", "")).lower() == "away"), competitors[-1])

            home_label = str((home.get("team") or {}).get("displayName", "")).strip()
            away_label = str((away.get("team") or {}).get("displayName", "")).strip()

            home_slot = parse_slot(home_label)
            away_slot = parse_slot(away_label)

            match_number = get_core_match_number(event_id)
            round_name = (
                infer_round_from_match_number(match_number)
                or infer_round(home_slot, away_slot, str(event.get("name", "")))
            )

            row = {
                "event_id": event_id,
                "event_date_utc": str(event.get("date", "")),
                "event_name": str(event.get("name", "")),
                "short_name": str(event.get("shortName", "")),
                "match_number": match_number,
                "round": round_name,
                "home_label": home_label,
                "away_label": away_label,
                "home_slot": home_slot or "",
                "away_slot": away_slot or "",
                "home_team": "" if home_slot else normalize_team_name(home_label),
                "away_team": "" if away_slot else normalize_team_name(away_label),
                "status": str((comp.get("status") or {}).get("type", {}).get("name", "")),
                "venue": str(((comp.get("venue") or {}).get("fullName") or "")),
                "source": "espn_scoreboard_api",
            }
            rows.append(row)

    if not rows:
        raise RuntimeError("No knockout events were returned by ESPN scoreboard API")

    df = pd.DataFrame(rows).sort_values(["event_date_utc", "event_id"]).reset_index(drop=True)

    r32_mask = df['round'] == 'round_of_32'
    r32_numbers = sorted([int(x) for x in df.loc[r32_mask, 'match_number'].dropna().tolist()])
    if r32_numbers:
        min_match = min(r32_numbers)
        df['r32_index'] = ''
        for i in df.index[df['round'] == 'round_of_32']:
            mn = df.at[i, 'match_number']
            if pd.notna(mn):
                df.at[i, 'r32_index'] = int(mn) - int(min_match) + 1
    FEED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEED_PATH, index=False)

    def extract_stage_pairs(stage: str, prefix: str) -> list[list[int]]:
        stage_df = df[df["round"] == stage]
        pairs = []
        for _, r in stage_df.iterrows():
            left = str(r["home_slot"])
            right = str(r["away_slot"])
            m1 = re.fullmatch(rf"{prefix}(\d+)", left)
            m2 = re.fullmatch(rf"{prefix}(\d+)", right)
            if not (m1 and m2):
                continue
            pairs.append([int(m1.group(1)), int(m2.group(1))])
        return pairs

    r16_pairs = extract_stage_pairs("round_of_16", "R32W")
    qf_pairs = extract_stage_pairs("quarter_finals", "R16W")
    sf_pairs = extract_stage_pairs("semi_finals", "QFW")

    final_pairs = extract_stage_pairs("final", "SFW")
    third_pairs = extract_stage_pairs("third_place", "SFL")

    final_pair = final_pairs[0] if final_pairs else None
    third_pair = third_pairs[0] if third_pairs else None

    default_progression = {
        "round_of_16": [[1, 3], [2, 5], [4, 6], [7, 8], [11, 12], [9, 10], [14, 16], [13, 15]],
        "quarter_finals": [[1, 2], [5, 6], [3, 4], [7, 8]],
        "semi_finals": [[1, 2], [3, 4]],
        "third_place": [1, 2],
        "final": [1, 2],
    }

    if len(r16_pairs) != 8:
        print(f"Warning: Expected 8 Round-of-16 pairings, found {len(r16_pairs)}. Falling back to default progression.")
        r16_pairs = default_progression["round_of_16"]
    if len(qf_pairs) != 4:
        print(f"Warning: Expected 4 Quarter-final pairings, found {len(qf_pairs)}. Falling back to default progression.")
        qf_pairs = default_progression["quarter_finals"]
    if len(sf_pairs) != 2:
        print(f"Warning: Expected 2 Semi-final pairings, found {len(sf_pairs)}. Falling back to default progression.")
        sf_pairs = default_progression["semi_finals"]
    if final_pair is None:
        print("Warning: Could not extract final pairing references; falling back to default progression.")
        final_pair = default_progression["final"]
    if third_pair is None:
        print("Warning: Could not extract third-place pairing references; falling back to default progression.")
        third_pair = default_progression["third_place"]

    payload = {
        "source": f"espn_scoreboard_api_auto_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}",
        "round_of_16": r16_pairs,
        "quarter_finals": qf_pairs,
        "semi_finals": sf_pairs,
        "third_place": third_pair,
        "final": final_pair,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Auto-refresh confirmed Round-of-32 concrete pairings from the same source.
    r32_df = df[df["round"] == "round_of_32"].copy()
    overrides = r32_df[
        (r32_df["home_slot"].astype(str).str.len() > 0)
        & (r32_df["away_slot"].astype(str).str.len() > 0)
        & (r32_df["home_team"].astype(str).str.len() > 0)
        & (r32_df["away_team"].astype(str).str.len() > 0)
    ][["home_slot", "away_slot", "home_team", "away_team"]].rename(columns={
        "home_slot": "slot_left",
        "away_slot": "slot_right",
        "home_team": "team_left",
        "away_team": "team_right",
    })
    if not overrides.empty:
        overrides["source"] = "espn_scoreboard_api"
        overrides = overrides.sort_values(["slot_left", "slot_right"]).reset_index(drop=True)
        OVERRIDES_PATH.write_text(overrides.to_csv(index=False), encoding="utf-8")
        print(f"Saved confirmed R32 overrides: {OVERRIDES_PATH}")

    print(f"Saved knockout bracket feed: {FEED_PATH}")
    print(f"Saved knockout progression: {OUT_PATH}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
