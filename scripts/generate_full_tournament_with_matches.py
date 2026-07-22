"""
Generate Complete WC2026 Tournament Predictions with Tabbed Interface
Includes game-by-game group stage predictions with venues and times
"""

import json
import re
import argparse
import subprocess
import sys
import requests
import pandas as pd
import numpy as np
from itertools import combinations
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.wc2026_predictions import WC2026PredictionService
from math import exp, sqrt

# Draw sensitivity defaults (tunable)
N_EFFECTIVE = 50.0   # larger -> model more confident -> fewer draws called
K_SD = 1.0           # multiplier on standard error for 'close' comparison
MIN_DRAW_PROB = 0.18 # minimum draw probability to consider a draw when close

PHASE_SEQUENCE = [
    'group',
    'round_of_32',
    'round_of_16',
    'quarter_finals',
    'semi_finals',
    'final',
]

PHASE_ALIASES = {
    'group': 'group',
    'groups': 'group',
    'r32': 'round_of_32',
    'round32': 'round_of_32',
    'round_of_32': 'round_of_32',
    'ro32': 'round_of_32',
    'r16': 'round_of_16',
    'round16': 'round_of_16',
    'round_of_16': 'round_of_16',
    'ro16': 'round_of_16',
    'qf': 'quarter_finals',
    'quarterfinal': 'quarter_finals',
    'quarterfinals': 'quarter_finals',
    'quarter_finals': 'quarter_finals',
    'sf': 'semi_finals',
    'semifinal': 'semi_finals',
    'semifinals': 'semi_finals',
    'semi_finals': 'semi_finals',
    'final': 'final',
}

# ---------------------------------------------------------------------------
# Team goal-scoring / conceding lookup (Dixon-Coles calibration)
# Built from the most recent silver team features (avg over last 10 matches).
# WC_AVG_GF is the normaliser: average goals per team per WC match (historical).
# ---------------------------------------------------------------------------
WC_AVG_GF = 1.335  # from historical WC data (124 matches)

def _load_team_goal_stats():
    """Return {team_name: {'gf': float, 'ga': float}} from the latest silver parquet."""
    silver_dir = Path('data/silver/teams')
    files = sorted(silver_dir.glob('team_features_*.parquet'))
    if not files:
        return {}
    tf = pd.read_parquet(files[-1], columns=['team_name', 'avg_goals_for', 'avg_goals_against'])
    return {
        row['team_name']: {'gf': row['avg_goals_for'], 'ga': row['avg_goals_against']}
        for _, row in tf.iterrows()
    }

TEAM_GOAL_STATS = _load_team_goal_stats()

def simulate_score(p1, pdraw, p2, team1=None, team2=None):
    """
    Estimate a realistic scoreline using a Dixon-Coles-style model.

    Expected goals are derived from each team's historical avg_goals_for and
    avg_goals_against (from silver/team_features), normalised by the WC average.
    This means a prolific attacker facing a weak defence will produce higher
    lambdas than the generic baseline — yielding scores like 3-0 or 3-1 when
    the mismatch is real.  A win-probability tilt then biases goals toward the
    predicted winner.  Falls back to WC_AVG_GF for unknown teams.
    """
    # --- Dixon-Coles base lambdas ---
    s1_stats = TEAM_GOAL_STATS.get(team1, {})
    s2_stats = TEAM_GOAL_STATS.get(team2, {})
    gf1 = s1_stats.get('gf', WC_AVG_GF)
    ga1 = s1_stats.get('ga', WC_AVG_GF)
    gf2 = s2_stats.get('gf', WC_AVG_GF)
    ga2 = s2_stats.get('ga', WC_AVG_GF)

    # team1 expected goals = team1 attack × team2 defense weakness (relative to WC avg)
    lam1_base = gf1 * (ga2 / WC_AVG_GF)
    lam2_base = gf2 * (ga1 / WC_AVG_GF)

    # --- Win-probability tilt ---
    # Shifts goals toward the predicted winner without destroying the base rates.
    advantage = p1 - p2  # [-1, +1]
    lam1 = lam1_base * exp(0.5 * advantage)
    lam2 = lam2_base * exp(-0.5 * advantage)

    try:
        se = sqrt((p1 * (1 - p1)) / N_EFFECTIVE + (p2 * (1 - p2)) / N_EFFECTIVE)
    except Exception:
        se = 1.0

    is_draw = (se > 0 and abs(p1 - p2) <= K_SD * se and pdraw >= MIN_DRAW_PROB)

    if is_draw:
        # Draw: both teams score the average of the two lambdas
        s = max(0, round((lam1 + lam2) / 2))
        return s, s
    elif p1 >= pdraw and p1 >= p2:  # team1 wins
        s2 = max(0, round(lam2))
        s1 = max(s2 + 1, round(lam1))
        return s1, s2
    else:  # team2 wins
        s1 = max(0, round(lam1))
        s2 = max(s1 + 1, round(lam2))
        return s1, s2


def normalize_phase_name(phase_name):
    """Normalize user-provided phase string to canonical phase names."""
    if phase_name is None:
        return 'round_of_32'
    key = str(phase_name).strip().lower()
    canonical = PHASE_ALIASES.get(key)
    if canonical is None:
        valid = ', '.join(PHASE_SEQUENCE)
        raise ValueError(f"Invalid current phase '{phase_name}'. Use one of: {valid}")
    return canonical


def phase_scores_available_for(phase_name, current_phase):
    """Return True when scores from phase_name are allowed for current-phase predictions."""
    return PHASE_SEQUENCE.index(current_phase) > PHASE_SEQUENCE.index(phase_name)


def get_best_third_from(allowed_groups, used_thirds_set, thirds_list):
    """Greedy: return the highest-ranked third-place team from allowed groups
    that has not yet been assigned to a bracket slot."""
    for t in thirds_list:
        if t['group'] in allowed_groups and t['team'] not in used_thirds_set:
            used_thirds_set.add(t['team'])
            return t['team']
    return None  # should not happen if bracket is valid

# Country codes for FIFA API flags
COUNTRY_CODES = {
    'Mexico': 'MEX', 'South Africa': 'RSA', 'South Korea': 'KOR', 'Korea Republic': 'KOR', 
    'Czech Republic': 'CZE', 'Czechia': 'CZE',
    'Canada': 'CAN', 'Bosnia': 'BIH', 'Bosnia & Herzegovina': 'BIH', 'Qatar': 'QAT', 
    'Switzerland': 'SUI',
    'Brazil': 'BRA', 'Morocco': 'MAR', 'Haiti': 'HAI', 'Scotland': 'SCO',
    'United States': 'USA', 'Paraguay': 'PAR', 'Australia': 'AUS', 'Turkey': 'TUR',
    'Germany': 'GER', 'Curacao': 'CUR', 'Ivory Coast': 'CIV', 'Ecuador': 'ECU',
    'Netherlands': 'NED', 'Japan': 'JPN', 'Sweden': 'SWE', 'Tunisia': 'TUN',
    'Belgium': 'BEL', 'Egypt': 'EGY', 'Iran': 'IRN', 'New Zealand': 'NZL',
    'Spain': 'ESP', 'Cape Verde': 'CPV', 'Saudi Arabia': 'KSA', 'Uruguay': 'URU',
    'France': 'FRA', 'Senegal': 'SEN', 'Iraq': 'IRQ', 'Norway': 'NOR',
    'Argentina': 'ARG', 'Algeria': 'ALG', 'Austria': 'AUT', 'Jordan': 'JOR',
    'Portugal': 'POR', 'DR Congo': 'COD', 'Uzbekistan': 'UZB', 'Colombia': 'COL',
    'England': 'ENG', 'Croatia': 'CRO', 'Ghana': 'GHA', 'Panama': 'PAN'
}

# Venue assignments for WC2026
VENUES = {
    'A': 'Estadio Azteca, Mexico City',
    'B': 'BMO Field, Toronto',
    'C': 'Rose Bowl, Los Angeles',
    'D': 'AT&T Stadium, Arlington',
    'E': 'MetLife Stadium, New York/NJ',
    'F': 'Lincoln Financial Field, Philadelphia',
    'G': 'Mercedes-Benz Stadium, Atlanta',
    'H': 'Hard Rock Stadium, Miami',
    'I': 'Levi\'s Stadium, San Francisco',
    'J': 'SoFi Stadium, Los Angeles',
    'K': 'BC Place, Vancouver',
    'L': 'Gillette Stadium, Boston'
}

# Team name normalization (JSON name -> feature-data name)
TEAM_NAME_MAP = {
    'Korea Republic': 'South Korea',
    'South Korea': 'South Korea',
    'Czechia': 'Czech Republic',
    'Czech Republic': 'Czech Republic',
    'Bosnia & Herzegovina': 'Bosnia and Herzegovina',
    'USA': 'United States',
    'Curaçao': 'Curacao',
}

def normalize_team_name(name):
    """Convert PDF team names to our data team names"""
    return TEAM_NAME_MAP.get(name, name)


def _fixture_key(group_id, team1, team2):
    """Return canonical key for a group fixture regardless of home/away order."""
    a, b = sorted([normalize_team_name(team1), normalize_team_name(team2)])
    return (group_id, a, b)


def auto_refresh_group_results_feed(
    script_path='scripts/fetch_wc2026_group_results_feed.py',
    enabled=True,
):
    """Refresh group-stage actual results before prediction generation.

    Non-fatal by design: if refresh fails, keep running with existing local data.
    """
    if not enabled:
        print("✓ Auto-refresh for group results disabled by CLI flag.")
        return False

    script = Path(script_path)
    if not script.exists():
        print(f"⚠️ Auto-refresh skipped: fetch script not found at {script_path}")
        return False

    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )
        print("✓ Auto-refreshed group actual results feed.")
        for line in (result.stdout or '').splitlines():
            if line.strip():
                print(f"  {line}")
        return True
    except subprocess.TimeoutExpired:
        print("⚠️ Auto-refresh timed out after 90s. Continuing with existing local group results.")
    except subprocess.CalledProcessError as exc:
        print("⚠️ Auto-refresh failed. Continuing with existing local group results.")
        if exc.stderr:
            tail = '\n'.join(exc.stderr.strip().splitlines()[-5:])
            if tail:
                print(f"  Details:\n{tail}")

    return False


def load_group_stage_schedule(csv_path='data/wc2026_group_stage_matches.csv'):
    """Load official group-stage schedule feed and index by fixture key."""
    schedule_df = pd.read_csv(csv_path)
    required_cols = {'date', 'time_et', 'team1', 'team2', 'group'}
    missing = required_cols - set(schedule_df.columns)
    if missing:
        raise ValueError(f"Schedule feed missing required columns: {sorted(missing)}")

    schedule_lookup = {}
    for _, row in schedule_df.iterrows():
        group_id = str(row['group']).strip()
        team1 = str(row['team1']).strip()
        team2 = str(row['team2']).strip()
        key = _fixture_key(group_id, team1, team2)

        dt_str = f"{str(row['date']).strip()} {str(row['time_et']).strip()}"
        dt = datetime.strptime(dt_str, '%Y-%m-%d %H:%M')

        schedule_lookup[key] = {
            'datetime': dt.strftime('%b %d, %I:%M %p ET'),
            'date': str(row['date']).strip(),
            'time_et': str(row['time_et']).strip(),
            'team1': team1,
            'team2': team2,
            'group': group_id,
        }

    return schedule_lookup


def load_group_stage_actual_results(csv_path='data/raw/wc2026_group_stage_actual_results.csv'):
    """Load actual group-stage outcomes keyed by fixture; returns empty dict if file missing."""
    path = Path(csv_path)
    if not path.exists():
        return {}

    df = pd.read_csv(path)
    required_cols = {'group', 'team1', 'team2', 'status', 'team1_score', 'team2_score'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Actual results feed missing required columns: {sorted(missing)}")

    lookup = {}
    for _, row in df.iterrows():
        key = _fixture_key(str(row['group']).strip(), str(row['team1']).strip(), str(row['team2']).strip())
        status = str(row['status']).strip().lower()

        t1_raw = row.get('team1_score')
        t2_raw = row.get('team2_score')
        has_scores = pd.notna(t1_raw) and pd.notna(t2_raw)

        lookup[key] = {
            'status': status,
            'team1_score': int(t1_raw) if has_scores else None,
            'team2_score': int(t2_raw) if has_scores else None,
            'team1': normalize_team_name(str(row['team1']).strip()),
            'team2': normalize_team_name(str(row['team2']).strip()),
        }

    return lookup


def load_confirmed_r32_overrides(csv_path='data/wc2026_confirmed_r32_overrides.csv'):
    """Load optional confirmed R32 pairings keyed by slot tuple.

    Expected columns: slot_left, slot_right, team_left, team_right.
    Additional columns are ignored.
    """
    path = Path(csv_path)
    if not path.exists():
        return {}

    df = pd.read_csv(path)
    required_cols = {'slot_left', 'slot_right', 'team_left', 'team_right'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Confirmed R32 overrides missing required columns: {sorted(missing)}")

    overrides = {}
    for _, row in df.iterrows():
        left = str(row['slot_left']).strip()
        right = str(row['slot_right']).strip()
        overrides[(left, right)] = {
            'team_left': normalize_team_name(str(row['team_left']).strip()),
            'team_right': normalize_team_name(str(row['team_right']).strip()),
            'source': str(row.get('source', 'external')).strip() if 'source' in df.columns else 'external',
        }
    return overrides


def load_confirmed_r32_pairs_from_feed(csv_path='data/raw/wc2026_knockout_bracket_feed.csv'):
    """Load concrete Round-of-32 team-vs-team pairings from normalized knockout feed.

    Returns a list of dicts with normalized team_left/team_right for matches where both
    sides are already concrete team names (not slot placeholders).
    """
    path = Path(csv_path)
    if not path.exists():
        return []

    df = pd.read_csv(path)
    required_cols = {'round', 'home_team', 'away_team'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Knockout feed missing required columns: {sorted(missing)}")

    r32 = df[df['round'].astype(str).str.lower() == 'round_of_32'].copy()
    concrete = r32[
        r32['home_team'].notna()
        & r32['away_team'].notna()
        & (r32['home_team'].astype(str).str.strip() != '')
        & (r32['away_team'].astype(str).str.strip() != '')
    ]

    pairs = []
    for _, row in concrete.iterrows():
        t1 = normalize_team_name(str(row['home_team']).strip())
        t2 = normalize_team_name(str(row['away_team']).strip())
        if t1 == t2:
            continue
        pairs.append({'team_left': t1, 'team_right': t2, 'source': 'espn_scoreboard_api'})

    # De-duplicate unordered pairs.
    uniq = {}
    for p in pairs:
        key = tuple(sorted([p['team_left'], p['team_right']]))
        uniq[key] = p
    return list(uniq.values())


def load_knockout_progression(json_path='data/wc2026_knockout_progression.json'):
    """Load knockout progression mapping for rounds beyond R32.

    Expected keys:
      - round_of_16: list[[r32_match_num, r32_match_num], ...] (8 items)
      - quarter_finals: list[[r16_match_num, r16_match_num], ...] (4 items)
      - semi_finals: list[[qf_match_num, qf_match_num], ...] (2 items)
      - final: [sf_match_num, sf_match_num]
      - third_place: [sf_match_num, sf_match_num]
    """
    default_progression = {
        'source': 'default_official_espn_2026_06_27',
        'round_of_16': [[1, 3], [2, 5], [4, 6], [7, 8], [11, 12], [9, 10], [14, 16], [13, 15]],
        'quarter_finals': [[1, 2], [5, 6], [3, 4], [7, 8]],
        'semi_finals': [[1, 2], [3, 4]],
        'final': [1, 2],
        'third_place': [1, 2],
    }

    path = Path(json_path)
    if not path.exists():
        return default_progression

    data = json.loads(path.read_text(encoding='utf-8'))
    for key in ['round_of_16', 'quarter_finals', 'semi_finals', 'final', 'third_place']:
        if key not in data:
            raise ValueError(f"Knockout progression file missing required key: {key}")
    return data


def load_knockout_feed(csv_path='data/raw/wc2026_knockout_bracket_feed.csv'):
    """Load normalized knockout bracket feed produced from ESPN scoreboard JSON."""
    path = Path(csv_path)
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path)
    required_cols = {
        'event_id', 'event_date_utc', 'round',
        'home_slot', 'away_slot', 'home_team', 'away_team'
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Knockout feed missing required columns: {sorted(missing)}")

    return df.sort_values(['event_date_utc', 'event_id']).reset_index(drop=True)


def _find_knockout_score_columns(df):
    """Return (home_score_col, away_score_col) if present, else (None, None)."""
    candidates = [
        ('home_score', 'away_score'),
        ('score_home', 'score_away'),
        ('home_goals', 'away_goals'),
    ]
    for h, a in candidates:
        if h in df.columns and a in df.columns:
            return h, a
    return None, None


def load_knockout_actual_results_from_feed(knockout_feed_df):
    """Load completed knockout actuals by round and unordered team pair.

    Returns: {round_name: {('A','B'): {'team1','team2','score1','score2','winner'}}}
    where team1/team2 preserve feed orientation and key is alphabetically sorted tuple.
    """
    if knockout_feed_df is None or knockout_feed_df.empty:
        return {}

    def _is_completed_status(raw_status):
        status = str(raw_status).strip().lower()
        return ('complete' in status) or ('final' in status) or ('full_time' in status)

    def _normalize_event_id(value):
        try:
            return str(int(float(value)))
        except Exception:
            s = str(value).strip()
            return s if s else None

    def _fetch_espn_completed_events(feed_df):
        """Fetch completed knockout event outcomes from ESPN scoreboard using event IDs."""
        completed = feed_df[feed_df['status'].apply(_is_completed_status)].copy()
        if completed.empty:
            return {}

        completed['event_id_norm'] = completed['event_id'].apply(_normalize_event_id)
        completed = completed[completed['event_id_norm'].notna()].copy()
        if completed.empty:
            return {}

        date_tokens = sorted(set(completed['event_date_utc'].astype(str).str[:10].str.replace('-', '', regex=False)))
        session = requests.Session()
        session.headers.update({'User-Agent': 'Mozilla/5.0'})

        by_event_id = {}
        for date_token in date_tokens:
            try:
                url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard?dates={date_token}"
                payload = session.get(url, timeout=20).json()
            except Exception:
                continue

            for event in payload.get('events', []):
                event_id = _normalize_event_id(event.get('id'))
                if not event_id:
                    continue

                comp = (event.get('competitions') or [{}])[0]
                competitors = comp.get('competitors') or []
                if len(competitors) < 2:
                    continue

                c1, c2 = competitors[0], competitors[1]
                t1 = normalize_team_name(str((c1.get('team') or {}).get('displayName', '')).strip())
                t2 = normalize_team_name(str((c2.get('team') or {}).get('displayName', '')).strip())
                if not t1 or not t2:
                    continue

                s1 = c1.get('score')
                s2 = c2.get('score')
                try:
                    s1 = int(s1) if s1 is not None else None
                    s2 = int(s2) if s2 is not None else None
                except Exception:
                    s1, s2 = None, None

                winner = None
                if bool(c1.get('winner')):
                    winner = t1
                elif bool(c2.get('winner')):
                    winner = t2
                elif s1 is not None and s2 is not None and s1 != s2:
                    winner = t1 if s1 > s2 else t2

                by_event_id[event_id] = {
                    'team1': t1,
                    'team2': t2,
                    'score1': s1,
                    'score2': s2,
                    'winner': winner,
                    'status': str((comp.get('status') or {}).get('type', {}).get('name', '')).strip(),
                }

        return by_event_id

    h_col, a_col = _find_knockout_score_columns(knockout_feed_df)

    out = {}
    knockout_rounds = set(PHASE_SEQUENCE[1:]) | {'third_place'}
    if h_col is not None and a_col is not None:
        for _, row in knockout_feed_df.iterrows():
            round_name = str(row.get('round', '')).strip().lower()
            if round_name not in knockout_rounds:
                continue

            if not _is_completed_status(row.get('status', '')):
                continue

            if pd.isna(row.get(h_col)) or pd.isna(row.get(a_col)):
                continue

            t1 = normalize_team_name(str(row.get('home_team', '')).strip())
            t2 = normalize_team_name(str(row.get('away_team', '')).strip())
            if not t1 or not t2:
                continue

            s1 = int(row.get(h_col))
            s2 = int(row.get(a_col))

            winner = t1 if s1 > s2 else t2
            key = tuple(sorted([t1, t2]))
            out.setdefault(round_name, {})[key] = {
                'team1': t1,
                'team2': t2,
                'score1': s1,
                'score2': s2,
                'winner': winner,
                'status': str(row.get('status', '')).strip(),
            }

    # If feed lacks scores (or has tied scores without winner context), backfill from ESPN events.
    espn_events = _fetch_espn_completed_events(knockout_feed_df)
    if not espn_events:
        return out

    for _, row in knockout_feed_df.iterrows():
        round_name = str(row.get('round', '')).strip().lower()
        if round_name not in knockout_rounds:
            continue
        if not _is_completed_status(row.get('status', '')):
            continue

        event_id = _normalize_event_id(row.get('event_id'))
        if not event_id or event_id not in espn_events:
            continue

        ev = espn_events[event_id]
        if not ev.get('winner'):
            continue

        row_t1 = normalize_team_name(str(row.get('home_team', '')).strip())
        row_t2 = normalize_team_name(str(row.get('away_team', '')).strip())
        t1 = row_t1 if row_t1 else ev['team1']
        t2 = row_t2 if row_t2 else ev['team2']
        if not t1 or not t2:
            continue

        winner = normalize_team_name(ev['winner'])
        if winner not in {t1, t2}:
            # Fallback to event orientation if names differ from row aliases.
            t1, t2 = ev['team1'], ev['team2']
            winner = normalize_team_name(ev['winner'])

        key = tuple(sorted([t1, t2]))
        out.setdefault(round_name, {})[key] = {
            'team1': t1,
            'team2': t2,
            'score1': ev.get('score1'),
            'score2': ev.get('score2'),
            'winner': winner,
            'status': str(ev.get('status', '')).strip(),
        }

    return out


def get_oriented_knockout_actual(round_name, team1, team2, knockout_actual_lookup):
    """Return actual knockout result oriented to requested team1/team2 order."""
    round_map = knockout_actual_lookup.get(str(round_name).lower(), {})
    key = tuple(sorted([normalize_team_name(team1), normalize_team_name(team2)]))
    res = round_map.get(key)
    if res is None:
        return None

    if normalize_team_name(team1) == res['team1'] and normalize_team_name(team2) == res['team2']:
        return {
            'score1': int(res['score1']),
            'score2': int(res['score2']),
            'winner': normalize_team_name(res['winner']),
            'status': str(res.get('status', '')).strip(),
        }

    if normalize_team_name(team1) == res['team2'] and normalize_team_name(team2) == res['team1']:
        return {
            'score1': int(res['score2']),
            'score2': int(res['score1']),
            'winner': normalize_team_name(res['winner']),
            'status': str(res.get('status', '')).strip(),
        }

    return None


_scoreboard_event_cache = {}


def fetch_knockout_actual_from_event(event_id, event_date_utc, team1, team2):
    """Fetch and orient a single knockout actual result from ESPN scoreboard by event ID."""
    if event_id is None or str(event_id).strip() == '':
        return None

    try:
        event_id_norm = str(int(float(event_id)))
    except Exception:
        event_id_norm = str(event_id).strip()
    if not event_id_norm:
        return None

    date_token = str(event_date_utc)[:10].replace('-', '') if event_date_utc else ''
    if not date_token:
        return None

    payload = _scoreboard_event_cache.get(date_token)
    if payload is None:
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard?dates={date_token}"
            payload = requests.get(url, timeout=20).json()
        except Exception:
            payload = {}
        _scoreboard_event_cache[date_token] = payload

    event = None
    for e in payload.get('events', []):
        if str(e.get('id')) == event_id_norm:
            event = e
            break
    if event is None:
        return None

    comp = (event.get('competitions') or [{}])[0]
    status = str((comp.get('status') or {}).get('type', {}).get('name', '')).strip()
    status_low = status.lower()
    if not (('final' in status_low) or ('complete' in status_low) or ('full_time' in status_low)):
        return None

    competitors = comp.get('competitors') or []
    if len(competitors) < 2:
        return None

    c1, c2 = competitors[0], competitors[1]
    t1 = normalize_team_name(str((c1.get('team') or {}).get('displayName', '')).strip())
    t2 = normalize_team_name(str((c2.get('team') or {}).get('displayName', '')).strip())
    if not t1 or not t2:
        return None

    s1 = c1.get('score')
    s2 = c2.get('score')
    if s1 is None or s2 is None:
        return None
    s1 = int(s1)
    s2 = int(s2)

    winner = None
    if bool(c1.get('winner')):
        winner = t1
    elif bool(c2.get('winner')):
        winner = t2
    elif s1 != s2:
        winner = t1 if s1 > s2 else t2
    if winner is None:
        return None

    req1 = normalize_team_name(team1)
    req2 = normalize_team_name(team2)
    if req1 == t1 and req2 == t2:
        return {'score1': s1, 'score2': s2, 'winner': winner, 'status': status}
    if req1 == t2 and req2 == t1:
        return {'score1': s2, 'score2': s1, 'winner': winner, 'status': status}

    # Fallback when naming differs; return event orientation and let caller handle by names.
    return {'score1': s1, 'score2': s2, 'winner': winner, 'status': status}


def build_r32_matchups_from_feed_order(r32_feed_df, slot_to_team):
    """Build Round-of-32 matchups in official feed order (R32-1..R32-16)."""
    if r32_feed_df.empty:
        raise ValueError("Round-of-32 feed is empty; cannot derive official R32 order")

    if 'r32_index' in r32_feed_df.columns:
        tmp = r32_feed_df.copy()
        tmp['r32_index_num'] = pd.to_numeric(tmp['r32_index'], errors='coerce')
        if tmp['r32_index_num'].notna().any():
            r32_feed_df = tmp.sort_values(['r32_index_num', 'event_date_utc', 'event_id']).drop(columns=['r32_index_num'])

    matchups = []
    rows = []
    for i, row in enumerate(r32_feed_df.itertuples(index=False), 1):
        home_team = normalize_team_name(str(getattr(row, 'home_team', '')).strip()) if pd.notna(getattr(row, 'home_team', None)) else ''
        away_team = normalize_team_name(str(getattr(row, 'away_team', '')).strip()) if pd.notna(getattr(row, 'away_team', None)) else ''
        home_slot = str(getattr(row, 'home_slot', '')).strip() if pd.notna(getattr(row, 'home_slot', None)) else ''
        away_slot = str(getattr(row, 'away_slot', '')).strip() if pd.notna(getattr(row, 'away_slot', None)) else ''

        t1 = home_team if home_team else slot_to_team.get(home_slot)
        t2 = away_team if away_team else slot_to_team.get(away_slot)

        if not t1 or not t2:
            raise ValueError(
                f"Could not resolve feed-ordered R32 match {i}: home_slot={home_slot}, away_slot={away_slot}, home_team={home_team}, away_team={away_team}"
            )

        matchups.append((t1, t2))
        rows.append({
            'match_num': i,
            'event_id': getattr(row, 'event_id', ''),
            'event_date_utc': getattr(row, 'event_date_utc', ''),
            'round': getattr(row, 'round', ''),
            'source_left': home_slot if home_slot else 'TEAM',
            'source_right': away_slot if away_slot else 'TEAM',
            'team_left': t1,
            'team_right': t2,
        })

    return matchups, rows


def build_stage_matchups_from_pairs(prev_winners, pairs, prev_label):
    """Resolve stage matchups from 1-based index pairs into previous stage winners."""
    matchups = []
    rows = []

    for i, pair in enumerate(pairs, 1):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid pairing at position {i}: {pair}")
        a, b = int(pair[0]), int(pair[1])
        if a < 1 or b < 1 or a > len(prev_winners) or b > len(prev_winners):
            raise ValueError(
                f"Pairing index out of range at position {i}: {pair} for {prev_label} size {len(prev_winners)}"
            )
        t1 = prev_winners[a - 1]
        t2 = prev_winners[b - 1]
        matchups.append((t1, t2))
        rows.append({
            'match_num': i,
            'source_left': f'{prev_label}-{a}W',
            'source_right': f'{prev_label}-{b}W',
            'team_left': t1,
            'team_right': t2,
        })

    return matchups, rows


def apply_completed_group_results_to_elo(service, actual_results_lookup):
    """Update predictor Elo with completed WC2026 group matches."""
    if not actual_results_lookup:
        return 0

    k_factor = getattr(service.predictor, 'BASE_K', 32)
    updated = 0

    for result in actual_results_lookup.values():
        if result.get('status') != 'completed':
            continue

        t1 = result.get('team1')
        t2 = result.get('team2')
        s1 = result.get('team1_score')
        s2 = result.get('team2_score')

        if t1 is None or t2 is None or s1 is None or s2 is None:
            continue

        r1 = float(service.predictor.country_elo.get(t1, 1500.0))
        r2 = float(service.predictor.country_elo.get(t2, 1500.0))

        e1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
        e2 = 1.0 - e1

        if s1 > s2:
            a1, a2 = 1.0, 0.0
        elif s2 > s1:
            a1, a2 = 0.0, 1.0
        else:
            a1, a2 = 0.5, 0.5

        service.predictor.country_elo[t1] = r1 + k_factor * (a1 - e1)
        service.predictor.country_elo[t2] = r2 + k_factor * (a2 - e2)
        updated += 1

    return updated


def get_oriented_actual_result(group_id, team1, team2, actual_results_lookup):
    """Return actual result aligned to requested team1/team2 orientation."""
    key = _fixture_key(group_id, team1, team2)
    result = actual_results_lookup.get(key)
    if result is None:
        return None

    r_team1 = normalize_team_name(result.get('team1', ''))
    r_team2 = normalize_team_name(result.get('team2', ''))
    t1 = normalize_team_name(team1)
    t2 = normalize_team_name(team2)

    status = result.get('status')
    s1 = result.get('team1_score')
    s2 = result.get('team2_score')

    if r_team1 == t1 and r_team2 == t2:
        return {'status': status, 'team1_score': s1, 'team2_score': s2}
    if r_team1 == t2 and r_team2 == t1:
        return {'status': status, 'team1_score': s2, 'team2_score': s1}

    return {'status': status, 'team1_score': s1, 'team2_score': s2}


def resolve_round_of_32_slot(slot, qualified_teams):
    """Resolve fixed slot token like 1A or 2B to a concrete team."""
    token = slot.strip()
    m = re.fullmatch(r'([12])([A-L])', token)
    if not m:
        raise ValueError(f"Unsupported fixed slot format: {slot}")
    pos, group_id = m.group(1), m.group(2)
    if pos == '1':
        return qualified_teams[group_id]['first']
    return qualified_teams[group_id]['second']


def build_round_of_32_matchups_from_structure(
    knockout_structure,
    qualified_teams,
    best_thirds_sorted,
    confirmed_overrides=None,
    confirmed_pairs=None,
):
    """Build Round-of-32 matchups from JSON specs with constrained third-place assignment.

    confirmed_overrides is an optional dict keyed by (slot_left, slot_right), with
    normalized team names in team_left/team_right for officially confirmed pairings.
    """
    specs = knockout_structure['round_of_32']['matchups']
    ranked_thirds = list(best_thirds_sorted)
    ranked_groups = [t['group'] for t in ranked_thirds]
    rank_index = {g: i for i, g in enumerate(ranked_groups)}
    all_third_by_group = {t['group']: t['team'] for t in ranked_thirds}
    confirmed_overrides = confirmed_overrides or {}
    confirmed_pairs = confirmed_pairs or []
    confirmed_pair_keys = {
        tuple(sorted([normalize_team_name(p['team_left']), normalize_team_name(p['team_right'])]))
        for p in confirmed_pairs
    }

    parsed_specs = []
    for spec in specs:
        left, right = [x.strip() for x in spec.split('vs')]
        parsed_specs.append((left, right))

    def solve_for_selected_groups(selected_groups):
        selected_set = set(selected_groups)
        qualified_thirds = [t for t in ranked_thirds if t['group'] in selected_set]
        third_by_group = {g: all_third_by_group[g] for g in selected_set}
        third_group_by_team = {normalize_team_name(v): k for k, v in third_by_group.items()}

        third_slots = []
        forced_slot_group = {}

        for i, (left, right) in enumerate(parsed_specs):
            override = confirmed_overrides.get((left, right))
            if override is None:
                override = confirmed_overrides.get((right, left))
                if override:
                    override = {
                        'team_left': override.get('team_right'),
                        'team_right': override.get('team_left'),
                        'source': override.get('source', 'external'),
                    }

            for side, token in enumerate((left, right)):
                m3 = re.fullmatch(r'3\(([A-L](?:/[A-L])*)\)', token)
                if m3:
                    allowed_groups = set(m3.group(1).split('/')) & selected_set
                    if not allowed_groups:
                        return None
                    third_slots.append({'id': (i, side), 'allowed': allowed_groups})
                    if override is not None:
                        ov_team = override['team_left'] if side == 0 else override['team_right']
                        ov_group = third_group_by_team.get(normalize_team_name(ov_team))
                        if ov_group and ov_group in allowed_groups:
                            forced_slot_group[(i, side)] = ov_group

        assignment = {}

        def assignment_satisfies_confirmed_pairs():
            if not confirmed_pair_keys:
                return True

            tentative_pairs = set()
            for i, (left, right) in enumerate(parsed_specs):
                teams = []
                for side, token in enumerate((left, right)):
                    m3 = re.fullmatch(r'3\(([A-L](?:/[A-L])*)\)', token)
                    if m3:
                        g = assignment.get((i, side))
                        if g is None:
                            return False
                        teams.append(normalize_team_name(third_by_group[g]))
                    else:
                        teams.append(normalize_team_name(resolve_round_of_32_slot(token, qualified_teams)))
                tentative_pairs.add(tuple(sorted(teams)))

            return all(k in tentative_pairs for k in confirmed_pair_keys)

        def backtrack(remaining_groups):
            if len(assignment) == len(third_slots):
                return assignment_satisfies_confirmed_pairs()

            unassigned = [s for s in third_slots if s['id'] not in assignment]
            slot = min(unassigned, key=lambda s: len(s['allowed'] & remaining_groups))
            forced = forced_slot_group.get(slot['id'])
            if forced is not None:
                if forced in remaining_groups and forced in slot['allowed']:
                    candidates = [forced]
                else:
                    return False
            else:
                candidates = [
                    g for g in [t['group'] for t in qualified_thirds]
                    if g in remaining_groups and g in slot['allowed']
                ]

            for g in candidates:
                assignment[slot['id']] = g
                next_groups = set(remaining_groups)
                next_groups.remove(g)
                if backtrack(next_groups):
                    return True
                del assignment[slot['id']]

            return False

        if not backtrack(set(selected_set)):
            return None

        return {
            'assignment': assignment,
            'third_by_group': third_by_group,
        }

    selected_top8 = ranked_groups[:8]
    solved = solve_for_selected_groups(selected_top8)

    if solved is None:
        best_solution = None
        best_rank_sum = None
        for combo in combinations(ranked_groups, 8):
            trial = solve_for_selected_groups(combo)
            if trial is None:
                continue
            rank_sum = sum(rank_index[g] for g in combo)
            if best_solution is None or rank_sum < best_rank_sum:
                best_solution = trial
                best_rank_sum = rank_sum

        if best_solution is None:
            raise ValueError("Could not assign third-place groups to Round-of-32 slots with current standings")
        solved = best_solution

    assignment = solved['assignment']
    third_by_group = solved['third_by_group']

    matchups = []
    resolution_rows = []
    for i, (left, right) in enumerate(parsed_specs):
        teams = []
        third_groups = []
        for side, token in enumerate((left, right)):
            m3 = re.fullmatch(r'3\(([A-L](?:/[A-L])*)\)', token)
            if m3:
                g = assignment[(i, side)]
                teams.append(third_by_group[g])
                third_groups.append(g)
            else:
                teams.append(resolve_round_of_32_slot(token, qualified_teams))
                third_groups.append(None)
        matchups.append((teams[0], teams[1]))

        override = confirmed_overrides.get((left, right))
        if override is None:
            override = confirmed_overrides.get((right, left))
            if override:
                override = {
                    'team_left': override.get('team_right'),
                    'team_right': override.get('team_left'),
                    'source': override.get('source', 'external'),
                }

        concrete_key = tuple(sorted([normalize_team_name(teams[0]), normalize_team_name(teams[1])]))
        resolution_rows.append({
            'match_num': i + 1,
            'slot_left': left,
            'slot_right': right,
            'team_left': teams[0],
            'team_right': teams[1],
            'third_group_left': third_groups[0],
            'third_group_right': third_groups[1],
            'confirmed_override': bool(override is not None),
            'override_source': '' if override is None else override.get('source', 'external'),
            'confirmed_concrete_pair': bool(concrete_key in confirmed_pair_keys),
        })

    return matchups, resolution_rows


def get_country_code(team_name):
    """Get country code for team."""
    code = COUNTRY_CODES.get(team_name)
    if not code:
        code = COUNTRY_CODES.get(normalize_team_name(team_name), 'XXX')
    return code


def get_flag_url(team_name, size=32):
    """Generate flag URL (4:3 rectangular format using flagcdn.com)."""
    country_codes_iso2 = {
        'Argentina': 'ar', 'Brazil': 'br', 'Uruguay': 'uy', 'Chile': 'cl',
        'Colombia': 'co', 'Ecuador': 'ec', 'Paraguay': 'py', 'Peru': 'pe',
        'Venezuela': 've', 'Bolivia': 'bo', 'Mexico': 'mx', 'United States': 'us',
        'Canada': 'ca', 'Costa Rica': 'cr', 'Jamaica': 'jm', 'Panama': 'pa',
        'Honduras': 'hn', 'El Salvador': 'sv', 'Trinidad and Tobago': 'tt',
        'Curacao': 'cw', 'Guatemala': 'gt', 'Nicaragua': 'ni',
        'England': 'gb-eng', 'France': 'fr', 'Germany': 'de', 'Spain': 'es',
        'Italy': 'it', 'Netherlands': 'nl', 'Portugal': 'pt', 'Belgium': 'be',
        'Croatia': 'hr', 'Denmark': 'dk', 'Sweden': 'se', 'Switzerland': 'ch',
        'Poland': 'pl', 'Ukraine': 'ua', 'Austria': 'at', 'Czech Republic': 'cz',
        'Czechia': 'cz', 'Serbia': 'rs', 'Wales': 'gb-wls', 'Scotland': 'gb-sct',
        'Norway': 'no', 'Turkey': 'tr', 'Greece': 'gr', 'Romania': 'ro', 'Hungary': 'hu',
        'Russia': 'ru', 'Slovakia': 'sk', 'Republic of Ireland': 'ie',
        'Northern Ireland': 'gb-nir', 'Bosnia': 'ba', 'Bosnia & Herzegovina': 'ba', 'Bosnia and Herzegovina': 'ba',
        'Slovenia': 'si', 'Korea Republic': 'kr', 'Japan': 'jp', 'South Korea': 'kr',
        'Iran': 'ir', 'Australia': 'au', 'Saudi Arabia': 'sa', 'Qatar': 'qa', 'Iraq': 'iq',
        'UAE': 'ae', 'China': 'cn', 'Uzbekistan': 'uz', 'Thailand': 'th', 'Vietnam': 'vn',
        'Oman': 'om', 'Jordan': 'jo', 'Bahrain': 'bh', 'Palestine': 'ps',
        'Indonesia': 'id', 'Malaysia': 'my', 'Singapore': 'sg',
        'Morocco': 'ma', 'Senegal': 'sn', 'Tunisia': 'tn', 'Algeria': 'dz', 'Egypt': 'eg',
        'Nigeria': 'ng', 'Cameroon': 'cm', 'Ghana': 'gh', 'Ivory Coast': 'ci', 'Mali': 'ml',
        'Burkina Faso': 'bf', 'Guinea': 'gn', 'DR Congo': 'cd', 'South Africa': 'za',
        'Kenya': 'ke', 'Uganda': 'ug', 'Zambia': 'zm', 'Zimbabwe': 'zw', 'Angola': 'ao',
        'Mozambique': 'mz', 'Namibia': 'na', 'Botswana': 'bw', 'Tanzania': 'tz',
        'Ethiopia': 'et', 'Cape Verde': 'cv', 'New Zealand': 'nz', 'Fiji': 'fj', 'Haiti': 'ht'
    }
    code = country_codes_iso2.get(team_name, 'xx')
    return f"https://flagcdn.com/48x36/{code}.png"


def get_display_name(team_name):
    """Return the FIFA canonical team_name for rendering, with minor display corrections."""
    name_corrections = {
        'Turkey': 'Türkiye',
        'Ivory Coast': "Côte d'Ivoire",
        'Curacao': 'Curaçao',
        'Cape Verde': 'Cabo Verde',
        'Czech Republic': 'Czechia'
    }

    try:
        if not hasattr(get_display_name, 'canonical_names'):
            silver_files = sorted(Path('data/silver/teams').glob('team_features_*.parquet'))
            if silver_files:
                df = pd.read_parquet(silver_files[-1])
                canonical = list(df['team_name'].astype(str).unique())
            else:
                canonical = []
            get_display_name.canonical_map = {c.lower(): c for c in canonical}
            get_display_name.canonical_names = set(canonical)
    except Exception:
        get_display_name.canonical_map = {}
        get_display_name.canonical_names = set()

    if team_name in get_display_name.canonical_names:
        return name_corrections.get(team_name, team_name)

    norm = normalize_team_name(team_name)
    if norm in get_display_name.canonical_names:
        return name_corrections.get(norm, norm)

    cand = get_display_name.canonical_map.get(team_name.lower())
    if cand:
        return name_corrections.get(cand, cand)

    low = team_name.lower()
    for c in get_display_name.canonical_names:
        cl = c.lower()
        if low in cl or cl in low:
            return name_corrections.get(c, c)

    return name_corrections.get(team_name, team_name)


def get_prediction_explanation(service, team1, team2, prediction_result):
    """Generate detailed explanation for the prediction."""
    try:
        elo1 = service.predictor.country_elo.get(team1, 1500)
        elo2 = service.predictor.country_elo.get(team2, 1500)
        elo_diff = elo1 - elo2

        coach1 = service.team_features.get(team1, {}).get('coach_performance', 0)
        coach2 = service.team_features.get(team2, {}).get('coach_performance', 0)
        coach_diff = coach1 - coach2

        cohesion1 = service.team_features.get(team1, {}).get('team_cohesion_score', 0)
        cohesion2 = service.team_features.get(team2, {}).get('team_cohesion_score', 0)
        cohesion_diff = cohesion1 - cohesion2

        explanation = f"Elo: {elo1:.0f} vs {elo2:.0f} (Δ{elo_diff:+.0f})"
        if coach_diff != 0:
            explanation += f" | Coach: {coach_diff:+.2f}"
        if cohesion_diff != 0:
            explanation += f" | Cohesion: {cohesion_diff:+.2f}"

        if abs(elo_diff) > 100:
            stronger = team1 if elo_diff > 0 else team2
            explanation += f" | {stronger} has significant Elo advantage"
        elif prediction_result.get('draw_prob', 0) > 0.28:
            explanation += " | Closely matched teams, high draw probability"

        return explanation
    except Exception:
        return "Prediction based on statistical model (v5: Elo + Coach + Cohesion)"


def pick_outcome_from_probs(p1, pdraw, p2):
    """Choose outcome using existing draw-sensitivity rule and return (label, confidence)."""
    try:
        se = sqrt((p1 * (1 - p1)) / N_EFFECTIVE + (p2 * (1 - p2)) / N_EFFECTIVE)
    except Exception:
        se = 1.0

    if se > 0 and abs(p1 - p2) <= K_SD * se and pdraw >= MIN_DRAW_PROB:
        return 'draw', pdraw

    if p1 >= pdraw and p1 >= p2:
        return 'team1', p1
    if p2 >= pdraw and p2 > p1:
        return 'team2', p2
    return 'draw', pdraw


def extract_known_participants(knockout_feed_df, round_name):
    """Extract concrete team names present in a knockout round feed (ignores placeholders)."""
    if knockout_feed_df is None or knockout_feed_df.empty:
        return set()

    phase_df = knockout_feed_df[
        knockout_feed_df['round'].astype(str).str.lower() == str(round_name).lower()
    ].copy()
    if phase_df.empty:
        return set()

    tokens_to_skip = [
        'group ', 'third place', 'round of', 'quarterfinal', 'semifinal',
        'winner', 'loser', 'rd16', 'rd32', 'qf', 'sf'
    ]

    teams = set()
    for col in ['home_team', 'away_team']:
        if col not in phase_df.columns:
            continue
        for raw in phase_df[col].dropna().astype(str):
            team = normalize_team_name(raw.strip())
            if not team:
                continue
            low = team.lower()
            if any(tok in low for tok in tokens_to_skip):
                continue
            teams.add(team)
    return teams


def compute_advancement_accuracy(predicted_advanced, known_actual_advanced):
    """Return strict advancement accuracy against predicted slots plus known coverage context."""
    pred_set = set(predicted_advanced)
    known_set = set(known_actual_advanced)

    if not pred_set or not known_set:
        return None, 0, len(pred_set), len(known_set)

    hits = len(pred_set & known_set)
    strict_total = len(pred_set)
    return hits / strict_total, hits, strict_total, len(known_set)


def compute_actual_group_qualified_teams(groups_dict, actual_results_lookup):
    """Compute actual Round-of-32 qualifiers from completed group-stage results.

    Returns a set of 32 teams when all group fixtures are completed; otherwise empty set.
    """
    if not groups_dict or not actual_results_lookup:
        return set()

    qualified_actual = {}
    third_place_rows = []

    for group_id in sorted(groups_dict.keys()):
        teams = groups_dict[group_id]
        points = {t: 0 for t in teams}
        goal_diff = {t: 0 for t in teams}
        goals_for = {t: 0 for t in teams}

        # Each group has 6 fixtures (4 teams, round-robin once).
        for i, team1 in enumerate(teams):
            for j, team2 in enumerate(teams):
                if i >= j:
                    continue

                result = actual_results_lookup.get(_fixture_key(group_id, team1, team2))
                if not result:
                    return set()

                if (
                    result.get('status') != 'completed'
                    or result.get('team1_score') is None
                    or result.get('team2_score') is None
                ):
                    return set()

                r1 = normalize_team_name(str(result.get('team1', '')).strip())
                r2 = normalize_team_name(str(result.get('team2', '')).strip())
                s1 = int(result['team1_score'])
                s2 = int(result['team2_score'])

                # Align result scores to the (team1, team2) orientation.
                if r1 == team1 and r2 == team2:
                    pass
                elif r1 == team2 and r2 == team1:
                    s1, s2 = s2, s1
                else:
                    return set()

                goals_for[team1] += s1
                goals_for[team2] += s2
                goal_diff[team1] += s1 - s2
                goal_diff[team2] += s2 - s1

                if s1 > s2:
                    points[team1] += 3
                elif s2 > s1:
                    points[team2] += 3
                else:
                    points[team1] += 1
                    points[team2] += 1

        ordered = sorted(teams, key=lambda t: (points[t], goal_diff[t], goals_for[t]), reverse=True)
        qualified_actual[group_id] = {'first': ordered[0], 'second': ordered[1]}
        third = ordered[2]
        third_place_rows.append({
            'team': third,
            'group': group_id,
            'points': points[third],
            'goal_diff': goal_diff[third],
            'goals_for': goals_for[third],
        })

    third_place_df = pd.DataFrame(third_place_rows).sort_values(
        ['points', 'goal_diff', 'goals_for'], ascending=[False, False, False]
    ).reset_index(drop=True)

    if len(third_place_df) < 8:
        return set()

    out = set()
    for gid in sorted(qualified_actual.keys()):
        out.add(qualified_actual[gid]['first'])
        out.add(qualified_actual[gid]['second'])
    for _, row in third_place_df.head(8).iterrows():
        out.add(str(row['team']))

    return out


def compute_predicted_group_qualified_teams(groups_dict, all_group_matches):
    """Compute projected Round-of-32 qualifiers using model-predicted group scorelines only."""
    if not groups_dict or not all_group_matches:
        return set()

    match_lookup = {}
    for m in all_group_matches:
        key = _fixture_key(m['group'], m['team1'], m['team2'])
        match_lookup[key] = m

    qualified = {}
    third_rows = []

    for group_id in sorted(groups_dict.keys()):
        teams = groups_dict[group_id]
        points = {t: 0 for t in teams}
        goal_diff = {t: 0 for t in teams}
        goals_for = {t: 0 for t in teams}

        for i, team1 in enumerate(teams):
            for j, team2 in enumerate(teams):
                if i >= j:
                    continue

                match = match_lookup.get(_fixture_key(group_id, team1, team2))
                if not match:
                    continue

                s1 = int(match.get('pred_score1') if match.get('pred_score1') is not None else match.get('score1', 0))
                s2 = int(match.get('pred_score2') if match.get('pred_score2') is not None else match.get('score2', 0))

                goals_for[team1] += s1
                goals_for[team2] += s2
                goal_diff[team1] += s1 - s2
                goal_diff[team2] += s2 - s1

                if s1 > s2:
                    points[team1] += 3
                elif s2 > s1:
                    points[team2] += 3
                else:
                    points[team1] += 1
                    points[team2] += 1

        ordered = sorted(teams, key=lambda t: (points[t], goal_diff[t], goals_for[t]), reverse=True)
        qualified[group_id] = {'first': ordered[0], 'second': ordered[1]}
        third = ordered[2]
        third_rows.append({
            'team': third,
            'group': group_id,
            'points': points[third],
            'goal_diff': goal_diff[third],
            'goals_for': goals_for[third],
        })

    third_df = pd.DataFrame(third_rows).sort_values(
        ['points', 'goal_diff', 'goals_for'], ascending=[False, False, False]
    ).reset_index(drop=True)

    out = set()
    for gid in sorted(qualified.keys()):
        out.add(qualified[gid]['first'])
        out.add(qualified[gid]['second'])
    for _, row in third_df.head(8).iterrows():
        out.add(str(row['team']))
    return out


def build_phase_analysis_metrics(
    all_group_matches,
    groups_dict,
    qualified_teams,
    best_thirds_sorted,
    r32_results,
    r16_results,
    qf_results,
    sf_results,
    third_result,
    final_result,
    knockout_feed_df,
    actual_results_lookup_raw,
):
    """Build short analysis metrics per phase for HTML display."""
    metrics = {}

    completed_group = [
        m for m in all_group_matches
        if m.get('status') == 'completed' and m.get('actual_outcome') is not None
    ]

    group_result_acc = None
    group_score_l1 = None
    group_score_exact = None
    if completed_group:
        group_result_acc = float(np.mean([1.0 if m.get('is_correct') else 0.0 for m in completed_group]))
        score_err = [float(m.get('score_abs_error') or 0.0) for m in completed_group]
        exacts = [1.0 if m.get('exact_score') else 0.0 for m in completed_group]
        group_score_l1 = float(np.mean(score_err)) if score_err else None
        group_score_exact = float(np.mean(exacts)) if exacts else None

    predicted_group_advanced = compute_predicted_group_qualified_teams(groups_dict, all_group_matches)

    known_r32_teams = compute_actual_group_qualified_teams(groups_dict, actual_results_lookup_raw)
    if not known_r32_teams:
        known_r32_teams = extract_known_participants(knockout_feed_df, 'round_of_32')
    group_adv_acc, group_hits, group_total, group_known_total = compute_advancement_accuracy(
        predicted_group_advanced,
        known_r32_teams,
    )

    metrics['group'] = {
        'title': 'Group Stage',
        'result_accuracy': group_result_acc,
        'result_count': len(completed_group),
        'advance_accuracy': group_adv_acc,
        'advance_hits': group_hits,
        'advance_total': group_total,
        'advance_known_total': group_known_total,
        'score_l1': group_score_l1,
        'score_exact': group_score_exact,
        'score_count': len(completed_group),
    }

    phase_specs = [
        ('round_of_32', 'Round of 32', r32_results, 'round_of_16'),
        ('round_of_16', 'Round of 16', r16_results, 'quarter_finals'),
        ('quarter_finals', 'Quarter-Finals', qf_results, 'semi_finals'),
        ('semi_finals', 'Semi-Finals', sf_results, 'final'),
    ]

    for phase_key, phase_title, phase_results, next_round in phase_specs:
        pred_adv = {r['winner'] for r in phase_results}
        actual_adv = {r['actual_winner'] for r in phase_results if r.get('actual_winner')}
        if not actual_adv:
            actual_adv = extract_known_participants(knockout_feed_df, next_round)
        adv_acc, hits, total, known_total = compute_advancement_accuracy(pred_adv, actual_adv)

        completed = [r for r in phase_results if r.get('actual_winner')]
        if completed:
            result_hits = sum(1 for r in completed if r.get('winner') == r.get('actual_winner'))
            result_accuracy = result_hits / len(completed)
            score_err = []
            exact_hits = 0
            for r in completed:
                ps1 = int(r.get('pred_score1') if r.get('pred_score1') is not None else r.get('score1', 0))
                ps2 = int(r.get('pred_score2') if r.get('pred_score2') is not None else r.get('score2', 0))
                as1 = int(r.get('actual_score1') if r.get('actual_score1') is not None else r.get('score1', 0))
                as2 = int(r.get('actual_score2') if r.get('actual_score2') is not None else r.get('score2', 0))
                score_err.append(abs(ps1 - as1) + abs(ps2 - as2))
                if ps1 == as1 and ps2 == as2:
                    exact_hits += 1
            score_l1 = float(np.mean(score_err)) if score_err else None
            score_exact = (exact_hits / len(completed)) if completed else None
        else:
            result_accuracy = None
            score_l1 = None
            score_exact = None

        metrics[phase_key] = {
            'title': phase_title,
            'result_accuracy': result_accuracy,
            'result_count': len(completed),
            'advance_accuracy': adv_acc,
            'advance_hits': hits,
            'advance_total': total,
            'advance_known_total': known_total,
            'score_l1': score_l1,
            'score_exact': score_exact,
            'score_count': len(completed),
        }

    final_phase_rows = [r for r in [third_result, final_result] if r]
    final_completed = [r for r in final_phase_rows if r.get('actual_winner')]
    if final_completed:
        final_hits = sum(1 for r in final_completed if r.get('winner') == r.get('actual_winner'))
        final_result_acc = final_hits / len(final_completed)
        final_score_err = []
        final_exact_hits = 0
        for r in final_completed:
            ps1 = int(r.get('pred_score1') if r.get('pred_score1') is not None else r.get('score1', 0))
            ps2 = int(r.get('pred_score2') if r.get('pred_score2') is not None else r.get('score2', 0))
            as1 = int(r.get('actual_score1') if r.get('actual_score1') is not None else r.get('score1', 0))
            as2 = int(r.get('actual_score2') if r.get('actual_score2') is not None else r.get('score2', 0))
            final_score_err.append(abs(ps1 - as1) + abs(ps2 - as2))
            if ps1 == as1 and ps2 == as2:
                final_exact_hits += 1
        final_score_l1 = float(np.mean(final_score_err)) if final_score_err else None
        final_score_exact = (final_exact_hits / len(final_completed)) if final_completed else None
    else:
        final_result_acc = None
        final_score_l1 = None
        final_score_exact = None

    # Final phase is terminal, so advancement-to-next-phase is not defined.
    metrics['final'] = {
        'title': 'Final',
        'result_accuracy': final_result_acc,
        'result_count': len(final_completed),
        'advance_accuracy': None,
        'advance_hits': 0,
        'advance_total': 0,
        'advance_known_total': 0,
        'score_l1': final_score_l1,
        'score_exact': final_score_exact,
        'score_count': len(final_completed),
    }

    return metrics


def render_phase_analysis_html(metric):
    """Render compact per-phase analysis block."""
    if metric is None:
        return ''

    if metric['result_accuracy'] is None:
        result_text = 'N/A (no completed actual matches yet)'
    else:
        result_text = f"{metric['result_accuracy']:.1%} ({metric['result_count']} matches)"

    if metric['advance_accuracy'] is None:
        advance_text = 'N/A (next-phase actual participants unavailable)'
    else:
        advance_text = (
            f"{metric['advance_accuracy']:.1%} "
            f"({metric['advance_hits']}/{metric['advance_total']} predicted teams matched; "
            f"{metric.get('advance_known_total', 0)} known actual teams)"
        )

    if metric['score_l1'] is None:
        score_text = 'N/A (final scores unavailable)'
    else:
        score_text = (
            f"L1 MAE {metric['score_l1']:.2f} goals | "
            f"exact-score hit {metric['score_exact']:.1%} ({metric['score_count']} matches)"
        )

    return f"""
            <div class=\"phase-analysis\">
                <div class=\"phase-analysis-title\">{metric['title']} Analysis</div>
                <div class=\"phase-analysis-grid\">
                    <div class=\"phase-metric\"><span class=\"phase-metric-label\">1) Result Accuracy</span><span class=\"phase-metric-value\">{result_text}</span></div>
                    <div class=\"phase-metric\"><span class=\"phase-metric-label\">2) Teams Moving On Accuracy</span><span class=\"phase-metric-value\">{advance_text}</span></div>
                    <div class=\"phase-metric\"><span class=\"phase-metric-label\">3) Score Closeness</span><span class=\"phase-metric-value\">{score_text}</span></div>
                </div>
            </div>
"""


def render_tournament_summary_html(phase_metrics, current_phase):
    """Render a full tournament summary and all-up analysis block for the final tab."""
    phase_order = [
        'group',
        'round_of_32',
        'round_of_16',
        'quarter_finals',
        'semi_finals',
        'final',
    ]

    rows = []
    completed_phase_labels = []
    total_result_hits = 0.0
    total_result_matches = 0
    total_advance_hits = 0
    total_advance_teams = 0
    total_score_l1 = 0.0
    total_exact_hits = 0
    total_score_matches = 0

    best_phase = None
    worst_phase = None

    for key in phase_order:
        metric = phase_metrics.get(key)
        if metric is None:
            continue

        if metric['result_accuracy'] is None:
            result_text = 'N/A'
        else:
            result_text = f"{metric['result_accuracy']:.1%} ({metric['result_count']} matches)"
            completed_phase_labels.append(metric['title'])
            total_result_hits += metric['result_accuracy'] * metric['result_count']
            total_result_matches += metric['result_count']

            if best_phase is None or metric['result_accuracy'] > best_phase['result_accuracy']:
                best_phase = metric
            if worst_phase is None or metric['result_accuracy'] < worst_phase['result_accuracy']:
                worst_phase = metric

        if metric['advance_accuracy'] is None:
            advance_text = 'N/A'
        else:
            advance_text = (
                f"{metric['advance_accuracy']:.1%} "
                f"({metric['advance_hits']}/{metric['advance_total']})"
            )
            total_advance_hits += int(metric['advance_hits'])
            total_advance_teams += int(metric['advance_total'])

        if metric['score_l1'] is None:
            score_text = 'N/A'
        else:
            score_text = f"L1 {metric['score_l1']:.2f} | exact {metric['score_exact']:.1%}"
            total_score_l1 += metric['score_l1'] * metric['score_count']
            total_exact_hits += int(round(metric['score_exact'] * metric['score_count']))
            total_score_matches += metric['score_count']

        rows.append(
            f"<tr><td>{metric['title']}</td><td>{result_text}</td><td>{advance_text}</td><td>{score_text}</td></tr>"
        )

    overall_result_text = 'N/A'
    if total_result_matches:
        overall_result_pct = (total_result_hits / total_result_matches)
        overall_result_hits = int(round(total_result_hits))
        overall_result_text = (
            f"{overall_result_pct:.1%} ({overall_result_hits}/{total_result_matches}) "
            f"across {total_result_matches} completed matches"
        )

    overall_advance_text = 'N/A'
    if total_advance_teams:
        overall_advance_pct = (total_advance_hits / total_advance_teams)
        overall_advance_text = (
            f"{overall_advance_pct:.1%} ({total_advance_hits}/{total_advance_teams}) "
            f"across {total_advance_teams} advancement slots"
        )

    overall_score_text = 'N/A'
    if total_score_matches:
        overall_exact_pct = (total_exact_hits / total_score_matches)
        overall_score_text = (
            f"L1 MAE {(total_score_l1 / total_score_matches):.2f} goals | "
            f"exact-score hit {overall_exact_pct:.1%} ({total_exact_hits}/{total_score_matches})"
        )

    completed_text = ', '.join(completed_phase_labels) if completed_phase_labels else 'No completed phases yet'
    strongest_text = 'N/A'
    if best_phase is not None:
        strongest_text = f"{best_phase['title']} at {best_phase['result_accuracy']:.1%} result accuracy"
    weakest_text = 'N/A'
    if worst_phase is not None:
        weakest_text = f"{worst_phase['title']} at {worst_phase['result_accuracy']:.1%} result accuracy"

    summary_rows_html = ''.join(rows)

    return f"""
            <div class=\"phase-analysis tournament-summary\">
                <div class=\"phase-analysis-title\">Tournament Summary</div>
                <div class=\"phase-analysis-grid\">
                    <div class=\"phase-metric\"><span class=\"phase-metric-label\">Current Phase</span><span class=\"phase-metric-value\">{current_phase}</span></div>
                    <div class=\"phase-metric\"><span class=\"phase-metric-label\">Completed Phases</span><span class=\"phase-metric-value\">{completed_text}</span></div>
                    <div class=\"phase-metric\"><span class=\"phase-metric-label\">All-Up Result Accuracy</span><span class=\"phase-metric-value\">{overall_result_text}</span></div>
                    <div class=\"phase-metric\"><span class=\"phase-metric-label\">All-Up Teams Moving On Accuracy</span><span class=\"phase-metric-value\">{overall_advance_text}</span></div>
                    <div class=\"phase-metric\"><span class=\"phase-metric-label\">All-Up Score Closeness</span><span class=\"phase-metric-value\">{overall_score_text}</span></div>
                    <div class=\"phase-metric\"><span class=\"phase-metric-label\">Phase Spread</span><span class=\"phase-metric-value\">Best: {strongest_text}<br>Weakest: {weakest_text}</span></div>
                </div>
                <div class=\"summary-table-wrap\">
                    <table class=\"summary-table\">
                        <thead>
                            <tr>
                                <th>Phase</th>
                                <th>Result Accuracy</th>
                                <th>Teams Moving On Accuracy</th>
                                <th>Score Closeness</th>
                            </tr>
                        </thead>
                        <tbody>
                            {summary_rows_html}
                        </tbody>
                    </table>
                </div>
            </div>
"""


def render_knockout_match_card(result, original_names):
    """Render a knockout match using the same rich card style as group-stage cards."""
    team1 = result['team1']
    team2 = result['team2']
    disp1 = get_display_name(team1)
    disp2 = get_display_name(team2)
    orig1 = original_names.get(team1, team1)
    orig2 = original_names.get(team2, team2)

    p1 = float(result.get('win_prob') or 0.0)
    pd = float(result.get('draw_prob') or 0.0)
    p2 = float(result.get('loss_prob') or 0.0)
    picked, pred_conf = pick_outcome_from_probs(p1, pd, p2)
    pred_label = disp1 if picked == 'team1' else 'Draw' if picked == 'draw' else disp2
    pred_winner = result.get('winner')
    bracket_winner = result.get('winner_for_bracket') or pred_winner
    disp_pred_winner = get_display_name(pred_winner) if pred_winner else 'TBD'
    disp_bracket_winner = get_display_name(bracket_winner) if bracket_winner else 'TBD'

    actual_winner = result.get('actual_winner')
    is_completed = bool(actual_winner)
    is_correct = is_completed and (result.get('winner') == actual_winner)
    card_state = 'completed-correct' if is_completed and is_correct else 'completed-wrong' if is_completed else 'pending'

    actual_label = 'Pending'
    marker_left = None
    actual_prob = None
    if is_completed:
        if actual_winner == team1:
            actual_label = disp1
            actual_prob = p1
            marker_left = (p1 * 100.0) / 2.0
        elif actual_winner == team2:
            actual_label = disp2
            actual_prob = p2
            marker_left = ((p1 + pd) * 100.0) + ((p2 * 100.0) / 2.0)

    pred_s1 = int(result.get('pred_score1') if result.get('pred_score1') is not None else result.get('score1', 0))
    pred_s2 = int(result.get('pred_score2') if result.get('pred_score2') is not None else result.get('score2', 0))
    act_s1 = int(result.get('actual_score1') if result.get('actual_score1') is not None else result.get('score1', 0))
    act_s2 = int(result.get('actual_score2') if result.get('actual_score2') is not None else result.get('score2', 0))

    score_den = max(pred_s1, pred_s2, act_s1, act_s2, 1)
    pred_home_w = (pred_s1 / score_den) * 100.0
    pred_away_w = (pred_s2 / score_den) * 100.0
    act_home_w = (act_s1 / score_den) * 100.0 if is_completed else 0.0
    act_away_w = (act_s2 / score_den) * 100.0 if is_completed else 0.0

    actual_status = str(result.get('actual_status') or '')
    finish_tag = ''
    if 'FINAL_PEN' in actual_status:
        finish_tag = ' (PEN)'
    elif 'FINAL_AET' in actual_status:
        finish_tag = ' (AET)'
    elif is_completed and act_s1 == act_s2:
        finish_tag = ' (after tiebreak)'

    pred_finish_tag = ''
    if pred_s1 == pred_s2 and pred_winner:
        pred_finish_tag = f' (PEN: {disp_pred_winner})'

    outcome_chip = '<span class="metric-chip good">Outcome: Correct</span>' if is_completed and is_correct else '<span class="metric-chip bad">Outcome: Wrong</span>' if is_completed else '<span class="metric-chip warn">Outcome: Pending</span>'
    progression_chip = ''
    if result.get('winner_for_bracket') and result.get('winner_for_bracket') != result.get('winner'):
        progression_chip = '<span class="metric-chip warn">Bracket uses actual winner</span>'

    score_l1 = abs(pred_s1 - act_s1) + abs(pred_s2 - act_s2) if is_completed else None
    score_chip = f'<span class="metric-chip">Score L1: {score_l1}</span>' if score_l1 is not None else '<span class="metric-chip warn">Score quality: pending</span>'
    conf_chip = f'<span class="metric-chip">Confidence: {pred_conf:.1%}</span>'

    actual_marker_html = ''
    if marker_left is not None:
        actual_marker_html = f'<div class="actual-marker" style="left: {max(0.0, min(99.0, marker_left)):.2f}%;" title="Actual outcome marker"></div>'

    return f"""
                <div class="match-card {card_state}">
                    <div class="match-topline">
                        <div class="status-pill {'completed' if is_completed else 'pending'}">{'Completed' if is_completed else 'Pending'}</div>
                        <div class="chip-row">{outcome_chip}{conf_chip}{score_chip}{progression_chip}</div>
                    </div>
                    <div class="match-teams">
                        <div class="match-cell left">
                            <div class="team-box">
                                <img src="{get_flag_url(orig1)}" alt="{disp1}" class="team-flag" onerror="this.style.display='none'">
                                <span>{disp1}</span>
                            </div>
                        </div>
                        <div class="match-cell center">
                            <div class="center-score-stack">
                                <div class="center-score-line">
                                    <span class="label">Actual</span>
                                    <span class="score-badge">{f'{act_s1} &ndash; {act_s2}' if is_completed else 'TBD'}</span>
                                </div>
                                <div class="center-score-line">
                                    <span class="label">Predicted</span>
                                    <span class="score-badge predicted">{pred_s1} &ndash; {pred_s2}</span>
                                </div>
                            </div>
                        </div>
                        <div class="match-cell right">
                            <div class="team-box team-right">
                                <img src="{get_flag_url(orig2)}" alt="{disp2}" class="team-flag" onerror="this.style.display='none'">
                                <span>{disp2}</span>
                            </div>
                        </div>
                    </div>

                    <div class="compare-grid">
                        <div class="compare-lane">
                            <div class="compare-label">Prediction</div>
                            <div class="compare-score">Outcome: {pred_label} ({pred_conf:.1%}){pred_finish_tag}</div>
                            <div class="probability-rail">
                                <div class="rail-seg-home" style="width: {p1 * 100:.2f}%;"></div>
                                <div class="rail-seg-draw" style="width: {pd * 100:.2f}%;"></div>
                                <div class="rail-seg-away" style="width: {p2 * 100:.2f}%;"></div>
                                {actual_marker_html}
                            </div>
                            <div class="rail-legend">
                                <span>{disp1}: {p1:.1%}</span>
                                <span>Draw: {pd:.1%}</span>
                                <span>{disp2}: {p2:.1%}</span>
                            </div>
                        </div>

                        <div class="compare-lane">
                            <div class="compare-label">Actual</div>
                            <div class="compare-score">Outcome: {actual_label}{finish_tag}{f' ({actual_prob:.1%})' if is_completed and actual_prob is not None else ''}</div>
                            <div class="score-lens">
                                <div class="score-row actual-main">
                                    <span>Actual</span>
                                    <div class="score-track">
                                        <div class="score-bar-home" style="width: {act_home_w:.2f}%;"></div>
                                        <div class="score-bar-away" style="width: {act_away_w:.2f}%;"></div>
                                    </div>
                                    <span>{f'{act_s1}-{act_s2}' if is_completed else 'TBD'}</span>
                                </div>
                                <div class="score-row pred-main">
                                    <span>Pred</span>
                                    <div class="score-track">
                                        <div class="score-bar-home" style="width: {pred_home_w:.2f}%;"></div>
                                        <div class="score-bar-away" style="width: {pred_away_w:.2f}%;"></div>
                                    </div>
                                    <span>{pred_s1}-{pred_s2}{' PEN' if pred_finish_tag else ''}</span>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div class="match-footer">
                        <div class="match-explanation">🏁 Predicted to advance: {disp_pred_winner}</div>
                        <div class="match-explanation">➡️ Bracket advances: {disp_bracket_winner}</div>
                        <div class="match-explanation">💡 {result.get('explanation', '')}</div>
                    </div>
                </div>
"""

def get_match_datetime(group_id, team1, team2, schedule_lookup):
    """Get match date and time from official schedule feed."""
    key = _fixture_key(group_id, team1, team2)
    fixture = schedule_lookup.get(key)
    if fixture is None:
        raise ValueError(
            f"Missing schedule feed row for Group {group_id}: {team1} vs {team2}"
        )
    return fixture['datetime']

def simulate_single_knockout_match(service, team1, team2, stage):
    """Simulate a single knockout match and return winner with probabilities"""
    try:
        prediction = service.predict_knockout_match(team1, team2, stage=stage)
        probs = prediction['probabilities']
        
        # Determine whether to consult the tie-break model.
        # Only use the tie-break model when the 90-minute draw is the likeliest outcome
        # (i.e., draw_prob >= max(win_prob, loss_prob)). Otherwise, redistribute
        # the draw mass proportionally to the 90-minute win probabilities.
        p1 = probs['team1_win_90min']
        pdraw = probs['draw_90min']
        p2 = probs['team1_loss_90min']

        if pdraw >= max(p1, p2) and service.tiebreak_model is not None:
            # Use tie-break model to allocate draw mass
            try:
                tie_p1 = service.tiebreak_model.predict_tiebreak_probability(
                    team1, team2, service.predictor.country_elo, service.team_features
                )
            except Exception:
                tie_p1 = 0.5
            team1_advance = p1 + pdraw * tie_p1
        else:
            # Do not call tie-break model; split draw mass proportionally by 90-min win odds
            denom = p1 + p2
            if denom > 0:
                prop = p1 / denom
            else:
                prop = 0.5
            team1_advance = p1 + pdraw * prop

        if team1_advance > 0.5:
            winner = team1
            advance_prob = team1_advance
        else:
            winner = team2
            advance_prob = 1.0 - team1_advance
        
        # Create result dict with probabilities
        result = {
            'winner': winner,
            'advance_prob': advance_prob,
            'win_prob': probs['team1_win_90min'],
            'draw_prob': probs['draw_90min'],
            'loss_prob': probs['team1_loss_90min']
        }
        
        # Add prediction explanation
        result['explanation'] = get_prediction_explanation(service, team1, team2, result)
        
        # Return winner with all probabilities and explanation
        return result
    except Exception as e:
        print(f"    WARNING: Error predicting {team1} vs {team2}: {e}")
        print(f"    Falling back to Elo-based prediction...")
        elo1 = service.predictor.get_team_elo(team1)
        elo2 = service.predictor.get_team_elo(team2)
        if elo1 > elo2:
            prob = 0.5 + (elo1 - elo2) / 800.0
            prob = min(0.9, max(0.55, prob))
            return {
                'winner': team1,
                'advance_prob': prob,
                'win_prob': prob * 0.6,
                'draw_prob': 0.25,
                'loss_prob': 1 - (prob * 0.6 + 0.25),
                'explanation': f'Elo-based fallback: {elo1:.0f} vs {elo2:.0f}'
            }
        else:
            prob = 0.5 + (elo2 - elo1) / 800.0
            prob = min(0.9, max(0.55, prob))
            return {
                'winner': team2,
                'advance_prob': prob,
                'win_prob': 1 - (prob * 0.6 + 0.25),
                'draw_prob': 0.25,
                'loss_prob': prob * 0.6,
                'explanation': f'Elo-based fallback: {elo1:.0f} vs {elo2:.0f}'
            }

parser = argparse.ArgumentParser(
    description='Generate full-tournament WC2026 predictions with phase-gated score visibility.'
)
parser.add_argument(
    '--current-phase',
    default='round_of_32',
    help='Current tournament phase (group, round_of_32, round_of_16, quarter_finals, semi_finals, final)',
)
parser.add_argument(
    '--no-auto-refresh-group-results',
    action='store_true',
    help='Skip automatic refresh of group-stage actual results before generating predictions.',
)
parser.add_argument(
    '--show-actual-group-scores-in-group-phase',
    action='store_true',
    help='Show completed actual group scorelines in Group phase UI while keeping projections leak-free.',
)
args = parser.parse_args()
current_phase = normalize_phase_name(args.current_phase)

print("=" * 80)
print("FIFA WORLD CUP 2026 - COMPLETE TOURNAMENT PREDICTIONS")
print("=" * 80)
print(f"✓ Current phase context: {current_phase}")
auto_refresh_group_results_feed(enabled=not args.no_auto_refresh_group_results)

# Load official groups
with open('data/wc2026_official_groups.json', 'r') as f:
    tournament_data = json.load(f)

groups_dict = {}
original_names = {}
for group_id, group_info in tournament_data['groups'].items():
    for team in group_info['teams']:
        original_names[normalize_team_name(team)] = team
    teams = [normalize_team_name(team) for team in group_info['teams']]
    groups_dict[group_id] = teams

print(f"\n✓ Loaded {len(groups_dict)} groups with {sum(len(t) for t in groups_dict.values())} teams")

schedule_lookup = load_group_stage_schedule('data/wc2026_group_stage_matches.csv')
print(f"✓ Loaded official schedule feed: {len(schedule_lookup)} group fixtures")
actual_results_lookup_raw = load_group_stage_actual_results('data/raw/wc2026_group_stage_actual_results.csv')
use_group_scores_for_projection = phase_scores_available_for('group', current_phase)
show_group_scores_in_ui = bool(actual_results_lookup_raw)
actual_results_lookup = actual_results_lookup_raw if use_group_scores_for_projection else {}
actual_results_lookup_ui = actual_results_lookup_raw if show_group_scores_in_ui else {}

if actual_results_lookup and use_group_scores_for_projection:
    completed_matches = sum(
        1
        for v in actual_results_lookup.values()
        if v.get('status') == 'completed' and v.get('team1_score') is not None and v.get('team2_score') is not None
    )
    print(f"✓ Loaded actual group results feed: {completed_matches} completed fixtures")
else:
    if use_group_scores_for_projection:
        print("⚠️ No actual group results feed found. Using model projections for all group matches.")
    else:
        print("✓ Phase gate active for group projections (current phase is group).")

if args.show_actual_group_scores_in_group_phase and current_phase == 'group':
    if actual_results_lookup_ui:
        print("✓ Displaying actual completed group scorelines in UI (projection logic remains phase-gated).")
    else:
        print("⚠️ Requested UI score display, but no actual group results feed is available.")

confirmed_r32_overrides = load_confirmed_r32_overrides('data/wc2026_confirmed_r32_overrides.csv')
if confirmed_r32_overrides:
    print(f"✓ Loaded confirmed Round-of-32 overrides: {len(confirmed_r32_overrides)}")

confirmed_r32_pairs = load_confirmed_r32_pairs_from_feed('data/raw/wc2026_knockout_bracket_feed.csv')
if confirmed_r32_pairs:
    print(f"✓ Loaded confirmed Round-of-32 concrete pairs from feed: {len(confirmed_r32_pairs)}")
    # Prefer structured source-of-truth pair constraints over hand-maintained slot overrides.
    confirmed_r32_overrides = {}

if not phase_scores_available_for('group', current_phase):
    if confirmed_r32_pairs:
        print("✓ Ignoring concrete R32 pair constraints (current phase is group; no group outcomes may leak forward).")
    confirmed_r32_pairs = []

knockout_progression = load_knockout_progression('data/wc2026_knockout_progression.json')
print(f"✓ Loaded knockout progression mapping: {knockout_progression.get('source', 'unknown')}")

knockout_feed_df = load_knockout_feed('data/raw/wc2026_knockout_bracket_feed.csv')
if not knockout_feed_df.empty:
    print(f"✓ Loaded knockout feed rows: {len(knockout_feed_df)}")

knockout_actual_lookup = load_knockout_actual_results_from_feed(knockout_feed_df)
if knockout_actual_lookup:
    rounds_with_actuals = ', '.join(sorted(knockout_actual_lookup.keys()))
    print(f"✓ Loaded completed knockout actuals for rounds: {rounds_with_actuals}")

# Initialize prediction service
v5_models = sorted(Path('models/saved').glob('wc2026_predictor_v5_*.pkl'))
latest_v5 = str(v5_models[-1]) if v5_models else None

print(f"\n✓ Initializing prediction models...")
service = WC2026PredictionService(
    model_path=latest_v5,
    use_v5=True
)

# STEP 1: GROUP STAGE - Generate ALL match predictions
print("\n" + "=" * 80)
print("STEP 1: GROUP STAGE PREDICTIONS")
print("=" * 80)

group_predictions = service.predict_group_stage(groups_dict, validate_teams=False)
# Do NOT run Monte-Carlo simulation for standings here — standings are computed deterministically
# from the predicted match probabilities by taking the highest-probability outcome per match.

# Store all group match predictions
all_group_matches = []
for group_id in sorted(groups_dict.keys()):
    teams = groups_dict[group_id]
    print(f"\n{'='*80}")
    print(f"GROUP {group_id}")
    print(f"{'='*80}")
    
    match_num = 0
    # Generate all matches in the group
    for i, team1 in enumerate(teams):
        for j, team2 in enumerate(teams):
            if i < j:  # Each pair once
                match_num += 1
                orig1 = original_names.get(team1, team1)
                orig2 = original_names.get(team2, team2)
                
                # Get prediction
                pred = service.predictor.predict_match(team1, team2, 'group_stage', return_all=True)
                probs = pred['probabilities']
                
                # Generate full explanation with all features
                temp_result = {
                    'win_prob': probs['team1_win'],
                    'draw_prob': probs['draw'],
                    'loss_prob': probs['team1_loss']
                }
                explanation = get_prediction_explanation(service, team1, team2, temp_result)
                
                pred_s1, pred_s2 = simulate_score(probs['team1_win'], probs['draw'], probs['team1_loss'], team1, team2)
                s1, s2 = pred_s1, pred_s2
                actual_result_ui = get_oriented_actual_result(group_id, orig1, orig2, actual_results_lookup_ui) or {}
                is_completed_ui = (
                    actual_result_ui.get('status') == 'completed'
                    and actual_result_ui.get('team1_score') is not None
                    and actual_result_ui.get('team2_score') is not None
                )
                if is_completed_ui:
                    s1 = int(actual_result_ui['team1_score'])
                    s2 = int(actual_result_ui['team2_score'])

                actual_result_projection = get_oriented_actual_result(group_id, orig1, orig2, actual_results_lookup) or {}
                is_completed_for_projection = (
                    actual_result_projection.get('status') == 'completed'
                    and actual_result_projection.get('team1_score') is not None
                    and actual_result_projection.get('team2_score') is not None
                )

                pred_outcome, pred_conf = pick_outcome_from_probs(
                    probs['team1_win'], probs['draw'], probs['team1_loss']
                )
                actual_outcome = None
                is_correct = None
                actual_outcome_prob = None
                miss_gap_pp = None
                score_abs_error = None
                goal_diff_error = None
                exact_score = None
                if is_completed_ui:
                    if s1 > s2:
                        actual_outcome = 'team1'
                        actual_outcome_prob = probs['team1_win']
                    elif s2 > s1:
                        actual_outcome = 'team2'
                        actual_outcome_prob = probs['team1_loss']
                    else:
                        actual_outcome = 'draw'
                        actual_outcome_prob = probs['draw']
                    is_correct = (pred_outcome == actual_outcome)
                    miss_gap_pp = abs(float(pred_conf) - float(actual_outcome_prob)) * 100.0
                    score_abs_error = abs(int(pred_s1) - int(s1)) + abs(int(pred_s2) - int(s2))
                    goal_diff_error = abs((int(pred_s1) - int(pred_s2)) - (int(s1) - int(s2)))
                    exact_score = bool(int(pred_s1) == int(s1) and int(pred_s2) == int(s2))

                match_info = {
                    'group': group_id,
                    'match_num': match_num,
                    'team1': team1,
                    'team2': team2,
                    'orig1': orig1,
                    'orig2': orig2,
                    'win_prob': probs['team1_win'],
                    'draw_prob': probs['draw'],
                    'loss_prob': probs['team1_loss'],
                    'score1': s1,
                    'score2': s2,
                    'pred_score1': pred_s1,
                    'pred_score2': pred_s2,
                    'status': 'completed' if is_completed_ui else 'pending',
                    'projection_status': 'completed' if is_completed_for_projection else 'pending',
                    'predicted_outcome': pred_outcome,
                    'pred_confidence': float(pred_conf),
                    'actual_outcome': actual_outcome,
                    'is_correct': is_correct,
                    'actual_outcome_prob': actual_outcome_prob,
                    'miss_gap_pp': miss_gap_pp,
                    'score_abs_error': score_abs_error,
                    'goal_diff_error': goal_diff_error,
                    'exact_score': exact_score,
                    'venue': VENUES[group_id],
                    'datetime': get_match_datetime(group_id, team1, team2, schedule_lookup),
                    'explanation': explanation
                }
                all_group_matches.append(match_info)
                
                print(f"\nMatch {match_num}: {team1:20s} vs {team2:20s}")
                print(f"  Win: {probs['team1_win']:5.1%}  Draw: {probs['draw']:5.1%}  Loss: {probs['team1_loss']:5.1%}")
                print(f"  {match_info['datetime']} | {match_info['venue']}")

# Get qualified teams — compute realistic scores for each group match so that
# goal difference and goals scored are meaningful for ranking the 8 best thirds.
qualified_teams = {}
third_place_teams = []
group_table_results = {}

for group_id in sorted(groups_dict.keys()):
    teams = groups_dict[group_id]
    points = {t: 0 for t in teams}
    goal_diff = {t: 0 for t in teams}
    goals_for = {t: 0 for t in teams}

    group_matches = [m for m in all_group_matches if m['group'] == group_id]
    for m in group_matches:
        t1 = m['team1']
        t2 = m['team2']
        p1 = m.get('win_prob', 0.0)
        pdraw = m.get('draw_prob', 0.0)
        p2 = m.get('loss_prob', 0.0)  # team1_loss == team2 win

        try:
            se = sqrt((p1 * (1 - p1)) / N_EFFECTIVE + (p2 * (1 - p2)) / N_EFFECTIVE)
        except Exception:
            se = 1.0

        # Use real scores for completed fixtures; projections only for pending fixtures.
        if m.get('projection_status') == 'completed':
            s1, s2 = int(m['score1']), int(m['score2'])
        else:
            s1, s2 = simulate_score(p1, pdraw, p2, t1, t2)
        goals_for[t1] += s1
        goals_for[t2] += s2
        goal_diff[t1] += s1 - s2
        goal_diff[t2] += s2 - s1

        if m.get('projection_status') == 'completed':
            if s1 > s2:
                points[t1] += 3
            elif s2 > s1:
                points[t2] += 3
            else:
                points[t1] += 1
                points[t2] += 1
        else:
            if se > 0 and abs(p1 - p2) <= K_SD * se and pdraw >= MIN_DRAW_PROB:
                points[t1] += 1
                points[t2] += 1
            else:
                if p1 >= pdraw and p1 >= p2:
                    points[t1] += 3
                elif p2 >= pdraw and p2 > p1:
                    points[t2] += 3
                else:
                    points[t1] += 1
                    points[t2] += 1

    # Sort: points → goal diff → goals scored (FIFA standard criteria)
    ordered = sorted(teams, key=lambda t: (points[t], goal_diff[t], goals_for[t]), reverse=True)
    group_table_results[group_id] = {
        'ordered': ordered,
        'points': points.copy(),
        'goal_diff': goal_diff.copy(),
        'goals_for': goals_for.copy(),
    }

    top_2 = ordered[:2]
    third = ordered[2]

    qualified_teams[group_id] = {'first': top_2[0], 'second': top_2[1]}
    third_place_teams.append({
        'team': third,
        'group': group_id,
        'points': points[third],
        'goal_diff': goal_diff[third],
        'goals_for': goals_for[third],
    })

# Rank best thirds by FIFA criteria: points → GD → GF
third_place_df = pd.DataFrame(third_place_teams).sort_values(
    ['points', 'goal_diff', 'goals_for'], ascending=[False, False, False]
).reset_index(drop=True)
best_thirds_sorted = third_place_df.to_dict('records')  # all 12, ranked
best_third_place = [t['team'] for t in best_thirds_sorted[:8]]

print(f"\n\nBest 8 third-place teams (ranked by pts/GD/GF):")
for i, t in enumerate(best_thirds_sorted[:8], 1):
    print(f"  {i}. {t['team']:20s} (Group {t['group']}) {t['points']} pts, GD {t['goal_diff']:+d}, GF {t['goals_for']}")

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
live_output_dir = Path('outputs/live_updates')
live_output_dir.mkdir(parents=True, exist_ok=True)

group_df = pd.DataFrame(all_group_matches)
group_df.to_csv(live_output_dir / f'group_matches_mixed_{timestamp}.csv', index=False)
group_df[group_df['projection_status'] == 'completed'].to_csv(live_output_dir / f'group_matches_actual_{timestamp}.csv', index=False)
group_df[group_df['projection_status'] != 'completed'].to_csv(live_output_dir / f'group_matches_projected_{timestamp}.csv', index=False)

standings_rows = []
for gid, table in group_table_results.items():
    for idx, team in enumerate(table['ordered'], 1):
        standings_rows.append({
            'group': gid,
            'position': idx,
            'team': team,
            'points': table['points'][team],
            'goal_diff': table['goal_diff'][team],
            'goals_for': table['goals_for'][team],
        })
pd.DataFrame(standings_rows).to_csv(live_output_dir / f'group_standings_{timestamp}.csv', index=False)

pending_count = int((group_df['projection_status'] != 'completed').sum())
if pending_count > 0:
    print(f"\n⚠️ Using mixed actual+projected group outcomes ({pending_count} fixtures still pending).")

qualification_rows = []
for gid in sorted(qualified_teams.keys()):
    qualification_rows.append({'group': gid, 'slot': '1st', 'team': qualified_teams[gid]['first']})
    qualification_rows.append({'group': gid, 'slot': '2nd', 'team': qualified_teams[gid]['second']})
for rank, t in enumerate(best_thirds_sorted[:8], 1):
    qualification_rows.append({
        'group': t['group'],
        'slot': f'3rd-best-{rank}',
        'team': t['team'],
        'points': t['points'],
        'goal_diff': t['goal_diff'],
        'goals_for': t['goals_for'],
    })
pd.DataFrame(qualification_rows).to_csv(live_output_dir / f'knockout_qualification_snapshot_{timestamp}.csv', index=False)

standings_title = (
    f"Projected Group Standings (includes {pending_count} pending fixture(s))"
    if pending_count > 0 else
    "Final Group Standings (actual results)"
)
r32_title = (
    f"Provisional Round of 32 (built with {pending_count} pending fixture(s) projected)"
    if pending_count > 0 else
    "Round of 32 (fully resolved from actual group results)"
)

# Apply completed group results to Elo only after group-stage predictions are generated.
# This keeps group predictions phase-aware (no post-group leakage) while still using
# updated strength estimates for knockout rounds.
elo_updates = apply_completed_group_results_to_elo(service, actual_results_lookup)
if elo_updates > 0:
    print(f"✓ Applied Elo updates from completed group matches before knockout stages: {elo_updates}")

# STEP 2-6: KNOCKOUT STAGES (same as before)
print("\n" + "=" * 80)
print("STEP 2: ROUND OF 32 PREDICTIONS")
print("=" * 80)

r32_matchups_by_structure = None
r32_resolution_rows = []
slot_to_team = {}
try:
    r32_matchups_by_structure, r32_resolution_rows = build_round_of_32_matchups_from_structure(
        tournament_data['knockout_structure'],
        qualified_teams,
        best_thirds_sorted,
        confirmed_overrides=confirmed_r32_overrides,
        confirmed_pairs=confirmed_r32_pairs,
    )

    for row in r32_resolution_rows:
        slot_to_team[str(row['slot_left']).strip()] = row['team_left']
        slot_to_team[str(row['slot_right']).strip()] = row['team_right']
except ValueError as e:
    print(f"⚠️ R32 structural resolver failed ({e}); falling back to feed-ordered pairings.")

r32_feed_df = knockout_feed_df[knockout_feed_df['round'].astype(str).str.lower() == 'round_of_32'].copy()
if len(r32_feed_df) != 16:
    # Some feeds can include duplicate/future R32 blocks; normalize to the canonical 16 ties.
    if 'r32_index' in r32_feed_df.columns:
        r32_idx = pd.to_numeric(r32_feed_df['r32_index'], errors='coerce')
        normalized = r32_feed_df[r32_idx.between(1, 16)]
        if len(normalized) == 16:
            r32_feed_df = normalized

if len(r32_feed_df) != 16:
    deduped = (
        r32_feed_df.sort_values('event_date_utc')
        .drop_duplicates(subset=['home_team', 'away_team'], keep='last')
    )
    if len(deduped) >= 16:
        r32_feed_df = deduped.sort_values('event_date_utc').head(16)

if len(r32_feed_df) == 16:
    r32_matchups, r32_feed_resolution_rows = build_r32_matchups_from_feed_order(r32_feed_df, slot_to_team)
    pd.DataFrame(r32_feed_resolution_rows).to_csv(
        live_output_dir / f'round_of_32_feed_order_resolution_{timestamp}.csv', index=False
    )
else:
    if r32_matchups_by_structure is None:
        raise ValueError("Unable to derive Round-of-32 matchups from either structure or feed order")
    r32_matchups = r32_matchups_by_structure
pd.DataFrame(r32_resolution_rows).to_csv(live_output_dir / f'round_of_32_slot_resolution_{timestamp}.csv', index=False)

r32_event_rows = {}
for row in r32_feed_resolution_rows if 'r32_feed_resolution_rows' in locals() else []:
    try:
        idx = int(row.get('match_num'))
    except Exception:
        continue
    r32_event_rows[idx] = row

r32_winners = []
r32_results = []

for i, (team1, team2) in enumerate(r32_matchups, 1):
    result = simulate_single_knockout_match(service, team1, team2, 'round_of_32')
    actual_k = None
    if phase_scores_available_for('round_of_32', current_phase):
        actual_k = get_oriented_knockout_actual('round_of_32', team1, team2, knockout_actual_lookup)
        if actual_k is None and i in r32_event_rows:
            ev = r32_event_rows[i]
            actual_k = fetch_knockout_actual_from_event(
                ev.get('event_id'),
                ev.get('event_date_utc'),
                team1,
                team2,
            )

    pred_winner = result['winner']
    advance_prob = result['advance_prob']
    pred_s1, pred_s2 = simulate_score(result['win_prob'], result['draw_prob'], result['loss_prob'], team1, team2)
    if actual_k is not None:
        ks1, ks2 = int(actual_k['score1']), int(actual_k['score2'])
    else:
        ks1, ks2 = pred_s1, pred_s2

    winner_for_bracket = actual_k['winner'] if actual_k is not None else pred_winner

    r32_winners.append(winner_for_bracket)
    r32_results.append({
        'match_num': i,
        'team1': team1,
        'team2': team2,
        'winner': pred_winner,
        'winner_for_bracket': winner_for_bracket,
        'actual_winner': None if actual_k is None else actual_k['winner'],
        'actual_status': None if actual_k is None else actual_k.get('status', ''),
        'advance_prob': advance_prob,
        'win_prob': result['win_prob'],
        'draw_prob': result['draw_prob'],
        'loss_prob': result['loss_prob'],
        'pred_score1': pred_s1,
        'pred_score2': pred_s2,
        'actual_score1': None if actual_k is None else int(actual_k['score1']),
        'actual_score2': None if actual_k is None else int(actual_k['score2']),
        'score1': ks1,
        'score2': ks2,
        'explanation': result['explanation'],
        'forced_from_actual': bool(actual_k is not None),
    })
    print(f"  Match {i:2d}: {team1:20s} vs {team2:20s} → {pred_winner} ({advance_prob:.1%})")

pd.DataFrame(r32_results).to_csv(live_output_dir / f'round_of_32_predictions_{timestamp}.csv', index=False)

# ROUND OF 16
print("\n" + "=" * 80)
print("STEP 3: ROUND OF 16 PREDICTIONS")
print("=" * 80)

r16_matchups, r16_resolution_rows = build_stage_matchups_from_pairs(
    r32_winners,
    knockout_progression['round_of_16'],
    'R32',
)

r16_winners = []
r16_results = []

for i, (team1, team2) in enumerate(r16_matchups, 1):
    result = simulate_single_knockout_match(service, team1, team2, 'round_of_16')
    actual_k = None
    if phase_scores_available_for('round_of_16', current_phase):
        actual_k = get_oriented_knockout_actual('round_of_16', team1, team2, knockout_actual_lookup)

    pred_winner = result['winner']
    advance_prob = result['advance_prob']
    pred_s1, pred_s2 = simulate_score(result['win_prob'], result['draw_prob'], result['loss_prob'], team1, team2)
    if actual_k is not None:
        ks1, ks2 = int(actual_k['score1']), int(actual_k['score2'])
    else:
        ks1, ks2 = pred_s1, pred_s2

    winner_for_bracket = actual_k['winner'] if actual_k is not None else pred_winner

    r16_winners.append(winner_for_bracket)
    r16_results.append({
        'match_num': i,
        'team1': team1,
        'team2': team2,
        'winner': pred_winner,
        'winner_for_bracket': winner_for_bracket,
        'actual_winner': None if actual_k is None else actual_k['winner'],
        'actual_status': None if actual_k is None else actual_k.get('status', ''),
        'advance_prob': advance_prob,
        'win_prob': result['win_prob'],
        'draw_prob': result['draw_prob'],
        'loss_prob': result['loss_prob'],
        'pred_score1': pred_s1,
        'pred_score2': pred_s2,
        'actual_score1': None if actual_k is None else int(actual_k['score1']),
        'actual_score2': None if actual_k is None else int(actual_k['score2']),
        'score1': ks1,
        'score2': ks2,
        'explanation': result['explanation'],
        'forced_from_actual': bool(actual_k is not None),
    })
    print(f"  Match {i}: {team1:20s} vs {team2:20s} → {pred_winner} ({advance_prob:.1%})")

# QUARTER-FINALS
print("\n" + "=" * 80)
print("STEP 4: QUARTER-FINALS")
print("=" * 80)

qf_matchups, qf_resolution_rows = build_stage_matchups_from_pairs(
    r16_winners,
    knockout_progression['quarter_finals'],
    'R16',
)

qf_winners = []
qf_results = []

for i, (team1, team2) in enumerate(qf_matchups, 1):
    result = simulate_single_knockout_match(service, team1, team2, 'quarter_final')
    actual_k = None
    if phase_scores_available_for('quarter_finals', current_phase):
        actual_k = get_oriented_knockout_actual('quarter_finals', team1, team2, knockout_actual_lookup)

    pred_winner = result['winner']
    advance_prob = result['advance_prob']
    pred_s1, pred_s2 = simulate_score(result['win_prob'], result['draw_prob'], result['loss_prob'], team1, team2)
    if actual_k is not None:
        ks1, ks2 = int(actual_k['score1']), int(actual_k['score2'])
    else:
        ks1, ks2 = pred_s1, pred_s2

    winner_for_bracket = actual_k['winner'] if actual_k is not None else pred_winner

    qf_winners.append(winner_for_bracket)
    qf_results.append({
        'match_num': i,
        'team1': team1,
        'team2': team2,
        'winner': pred_winner,
        'winner_for_bracket': winner_for_bracket,
        'actual_winner': None if actual_k is None else actual_k['winner'],
        'actual_status': None if actual_k is None else actual_k.get('status', ''),
        'advance_prob': advance_prob,
        'win_prob': result['win_prob'],
        'draw_prob': result['draw_prob'],
        'loss_prob': result['loss_prob'],
        'pred_score1': pred_s1,
        'pred_score2': pred_s2,
        'actual_score1': None if actual_k is None else int(actual_k['score1']),
        'actual_score2': None if actual_k is None else int(actual_k['score2']),
        'score1': ks1,
        'score2': ks2,
        'explanation': result['explanation'],
        'forced_from_actual': bool(actual_k is not None),
    })
    print(f"  QF{i}: {team1:20s} vs {team2:20s} → {pred_winner} ({advance_prob:.1%})")

# SEMI-FINALS
print("\n" + "=" * 80)
print("STEP 5: SEMI-FINALS")
print("=" * 80)

sf_matchups, sf_resolution_rows = build_stage_matchups_from_pairs(
    qf_winners,
    knockout_progression['semi_finals'],
    'QF',
)
sf_winners = []
sf_losers = []
sf_results = []

for i, (team1, team2) in enumerate(sf_matchups, 1):
    result = simulate_single_knockout_match(service, team1, team2, 'semi_final')
    actual_k = None
    if phase_scores_available_for('semi_finals', current_phase):
        actual_k = get_oriented_knockout_actual('semi_finals', team1, team2, knockout_actual_lookup)

    pred_winner = result['winner']
    advance_prob = result['advance_prob']
    pred_s1, pred_s2 = simulate_score(result['win_prob'], result['draw_prob'], result['loss_prob'], team1, team2)
    if actual_k is not None:
        ks1, ks2 = int(actual_k['score1']), int(actual_k['score2'])
    else:
        ks1, ks2 = pred_s1, pred_s2

    winner_for_bracket = actual_k['winner'] if actual_k is not None else pred_winner

    loser = team2 if winner_for_bracket == team1 else team1
    sf_winners.append(winner_for_bracket)
    sf_losers.append(loser)
    sf_results.append({
        'match_num': i,
        'team1': team1,
        'team2': team2,
        'winner': pred_winner,
        'winner_for_bracket': winner_for_bracket,
        'actual_winner': None if actual_k is None else actual_k['winner'],
        'actual_status': None if actual_k is None else actual_k.get('status', ''),
        'advance_prob': advance_prob,
        'win_prob': result['win_prob'],
        'draw_prob': result['draw_prob'],
        'loss_prob': result['loss_prob'],
        'pred_score1': pred_s1,
        'pred_score2': pred_s2,
        'actual_score1': None if actual_k is None else int(actual_k['score1']),
        'actual_score2': None if actual_k is None else int(actual_k['score2']),
        'score1': ks1,
        'score2': ks2,
        'explanation': result['explanation'],
        'forced_from_actual': bool(actual_k is not None),
    })
    print(f"  SF{i}: {team1:20s} vs {team2:20s} -> {pred_winner} ({advance_prob:.1%})")

# FINAL & THIRD PLACE
print("\n" + "=" * 80)
print("STEP 6: THIRD PLACE MATCH & FINAL")
print("=" * 80)

third_pair = knockout_progression['third_place']
third_left_idx, third_right_idx = int(third_pair[0]), int(third_pair[1])
third_place_match = (sf_losers[third_left_idx - 1], sf_losers[third_right_idx - 1])
third_result = simulate_single_knockout_match(service, third_place_match[0], third_place_match[1], 'third_place')
actual_third = None
if current_phase == 'final':
    actual_third = get_oriented_knockout_actual('third_place', third_place_match[0], third_place_match[1], knockout_actual_lookup)

_ts1, _ts2 = simulate_score(
    third_result['win_prob'],
    third_result['draw_prob'],
    third_result['loss_prob'],
    third_place_match[0],
    third_place_match[1],
)
third_result['pred_score1'] = _ts1
third_result['pred_score2'] = _ts2
if actual_third is not None:
    third_result['score1'] = int(actual_third['score1'])
    third_result['score2'] = int(actual_third['score2'])
else:
    third_result['score1'] = _ts1
    third_result['score2'] = _ts2
third_result['actual_winner'] = None if actual_third is None else actual_third['winner']
third_result['actual_status'] = None if actual_third is None else actual_third.get('status', '')
third_result['actual_score1'] = None if actual_third is None else int(actual_third['score1'])
third_result['actual_score2'] = None if actual_third is None else int(actual_third['score2'])
third_result['winner_for_bracket'] = third_result['actual_winner'] if actual_third is not None else third_result['winner']

third_place_winner = third_result['winner_for_bracket']
print(f"  3rd Place: {third_place_match[0]:20s} vs {third_place_match[1]:20s} -> {third_place_winner} ({third_result['advance_prob']:.1%})")

final_pair = knockout_progression['final']
final_left_idx, final_right_idx = int(final_pair[0]), int(final_pair[1])
final_match = (sf_winners[final_left_idx - 1], sf_winners[final_right_idx - 1])
final_result = simulate_single_knockout_match(service, final_match[0], final_match[1], 'final')
actual_final = None
if current_phase == 'final':
    actual_final = get_oriented_knockout_actual('final', final_match[0], final_match[1], knockout_actual_lookup)

_fs1, _fs2 = simulate_score(
    final_result['win_prob'],
    final_result['draw_prob'],
    final_result['loss_prob'],
    final_match[0],
    final_match[1],
)
final_result['pred_score1'] = _fs1
final_result['pred_score2'] = _fs2
if actual_final is not None:
    final_result['score1'] = int(actual_final['score1'])
    final_result['score2'] = int(actual_final['score2'])
else:
    final_result['score1'] = _fs1
    final_result['score2'] = _fs2
final_result['actual_winner'] = None if actual_final is None else actual_final['winner']
final_result['actual_status'] = None if actual_final is None else actual_final.get('status', '')
final_result['actual_score1'] = None if actual_final is None else int(actual_final['score1'])
final_result['actual_score2'] = None if actual_final is None else int(actual_final['score2'])
final_result['winner_for_bracket'] = final_result['actual_winner'] if actual_final is not None else final_result['winner']

champion = final_result['winner_for_bracket']
runner_up = final_match[1] if champion == final_match[0] else final_match[0]

print(f"  FINAL: {final_match[0]:20s} vs {final_match[1]:20s}")
print(f"\n  🏆 CHAMPION: {champion} ({final_result['advance_prob']:.1%})")
print(f"  🥈 Runner-up: {runner_up}")
print(f"  🥉 Third place: {third_place_winner}")

progression_rows = []
for row in r16_resolution_rows:
    progression_rows.append({'stage': 'round_of_16', **row})
for row in qf_resolution_rows:
    progression_rows.append({'stage': 'quarter_finals', **row})
for row in sf_resolution_rows:
    progression_rows.append({'stage': 'semi_finals', **row})
progression_rows.append({
    'stage': 'third_place',
    'match_num': 1,
    'source_left': f'SF-{third_left_idx}L',
    'source_right': f'SF-{third_right_idx}L',
    'team_left': third_place_match[0],
    'team_right': third_place_match[1],
})
progression_rows.append({
    'stage': 'final',
    'match_num': 1,
    'source_left': f'SF-{final_left_idx}W',
    'source_right': f'SF-{final_right_idx}W',
    'team_left': final_match[0],
    'team_right': final_match[1],
})
pd.DataFrame(progression_rows).to_csv(live_output_dir / f'knockout_progression_resolution_{timestamp}.csv', index=False)

# ===================================================================
# GENERATE TABBED HTML OUTPUT WITH FIFA FLAGS
# ===================================================================
print("\n" + "=" * 80)
print("GENERATING TABBED HTML VISUALIZATION")
print("=" * 80)

phase_metrics = build_phase_analysis_metrics(
    all_group_matches=all_group_matches,
    groups_dict=groups_dict,
    qualified_teams=qualified_teams,
    best_thirds_sorted=best_thirds_sorted,
    r32_results=r32_results,
    r16_results=r16_results,
    qf_results=qf_results,
    sf_results=sf_results,
    third_result=third_result,
    final_result=final_result,
    knockout_feed_df=knockout_feed_df,
    actual_results_lookup_raw=actual_results_lookup_raw,
)

group_analysis_html = render_phase_analysis_html(phase_metrics.get('group'))
r32_analysis_html = render_phase_analysis_html(phase_metrics.get('round_of_32'))
r16_analysis_html = render_phase_analysis_html(phase_metrics.get('round_of_16'))
qf_analysis_html = render_phase_analysis_html(phase_metrics.get('quarter_finals'))
sf_analysis_html = render_phase_analysis_html(phase_metrics.get('semi_finals'))
final_analysis_html = render_phase_analysis_html(phase_metrics.get('final'))
tournament_summary_html = render_tournament_summary_html(phase_metrics, current_phase)

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FIFA World Cup 2026 - Complete Predictions</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
            color: #333;
        }}
        
        .container {{
            max-width: 1600px;
            margin: 0 auto;
        }}
        
        .header {{
            text-align: center;
            color: white;
            margin-bottom: 30px;
            padding: 30px;
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(15px);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.3);
            box-shadow: 0 15px 40px rgba(0,0,0,0.3);
        }}
        
        .header h1 {{
            font-size: 2.8em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.4);
            font-weight: 700;
        }}
        
        .header .subtitle {{
            font-size: 1.1em;
            opacity: 0.95;
        }}
        
        /* Tab Navigation */
        .tab-nav {{
            display: flex;
            gap: 10px;
            margin-bottom: 25px;
            flex-wrap: wrap;
            justify-content: center;
        }}
        
        .tab-button {{
            background: rgba(255, 255, 255, 0.2);
            color: white;
            border: 2px solid rgba(255, 255, 255, 0.3);
            padding: 12px 24px;
            border-radius: 10px;
            cursor: pointer;
            font-size: 1em;
            font-weight: 600;
            transition: all 0.3s;
            backdrop-filter: blur(10px);
        }}
        
        .tab-button:hover {{
            background: rgba(255, 255, 255, 0.3);
            transform: translateY(-2px);
        }}
        
        .tab-button.active {{
            background: white;
            color: #667eea;
            box-shadow: 0 5px 15px rgba(0,0,0,0.3);
        }}
        
        .tab-content {{
            display: none;
        }}
        
        .tab-content.active {{
            display: block;
            animation: fadeIn 0.4s;
        }}
        
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        
        /* Group Stage Match Cards */
        .group-section {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            margin-bottom: 25px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        }}
        
        .group-title {{
            font-size: 1.8em;
            font-weight: 700;
            color: #667eea;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 3px solid #667eea;
        }}

        .phase-analysis {{
            background: #ffffff;
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 18px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.16);
            border-left: 4px solid #3b82f6;
        }}

        .phase-analysis-title {{
            font-size: 1.1em;
            font-weight: 700;
            color: #1f2937;
            margin-bottom: 10px;
        }}

        .phase-analysis-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 10px;
        }}

        .phase-metric {{
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 10px;
            display: flex;
            flex-direction: column;
            gap: 6px;
        }}

        .phase-metric-label {{
            font-size: 0.78em;
            font-weight: 700;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}

        .phase-metric-value {{
            font-size: 0.96em;
            font-weight: 600;
            color: #0f172a;
        }}

        .tournament-summary {{
            margin-top: 20px;
        }}

        .summary-table-wrap {{
            margin-top: 16px;
            overflow-x: auto;
        }}

        .summary-table {{
            width: 100%;
            border-collapse: collapse;
            background: #ffffff;
            border-radius: 12px;
            overflow: hidden;
        }}

        .summary-table th,
        .summary-table td {{
            padding: 12px 14px;
            border-bottom: 1px solid #e2e8f0;
            text-align: left;
            vertical-align: top;
        }}

        .summary-table th {{
            background: #eff6ff;
            color: #1e3a8a;
            font-size: 0.82em;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}

        .summary-table tr:last-child td {{
            border-bottom: none;
        }}
        
        .match-card {{
            background: #f8f9fa;
            border-radius: 12px;
            padding: 18px;
            margin-bottom: 15px;
            border-left: 4px solid #667eea;
            transition: transform 0.2s;
        }}

        .match-card.completed-correct {{ border-left-color: #1f9d55; }}
        .match-card.completed-wrong {{ border-left-color: #d94841; }}
        .match-card.pending {{ border-left-color: #64748b; }}
        
        .match-card:hover {{
            transform: translateX(5px);
        }}

        .match-topline {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            gap: 10px;
        }}

        .status-pill {{
            font-size: 0.78em;
            font-weight: 700;
            border-radius: 999px;
            padding: 5px 10px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}

        .status-pill.completed {{ background: #dcfce7; color: #166534; }}
        .status-pill.pending {{ background: #e2e8f0; color: #334155; }}

        .chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }}

        .metric-chip {{
            font-size: 0.78em;
            font-weight: 700;
            border-radius: 8px;
            padding: 4px 8px;
            background: #e2e8f0;
            color: #1e293b;
        }}

        .metric-chip.good {{ background: #dcfce7; color: #166534; }}
        .metric-chip.bad {{ background: #fee2e2; color: #991b1b; }}
        .metric-chip.warn {{ background: #fef3c7; color: #92400e; }}

        .compare-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 12px;
            margin-top: 10px;
        }}

        .compare-lane {{
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 10px;
        }}

        .compare-label {{
            font-size: 0.74em;
            font-weight: 700;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }}

        .compare-score {{
            font-size: 1.2em;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 6px;
        }}

        .probability-rail {{
            display: flex;
            width: 100%;
            height: 14px;
            border-radius: 8px;
            overflow: hidden;
            background: #cbd5e1;
            position: relative;
            margin-bottom: 8px;
        }}

        .rail-seg-home {{ background: #2563eb; }}
        .rail-seg-draw {{ background: #f59e0b; }}
        .rail-seg-away {{ background: #64748b; }}

        .actual-marker {{
            position: absolute;
            top: -2px;
            width: 2px;
            height: 18px;
            background: #111827;
            box-shadow: 0 0 0 2px rgba(255,255,255,0.7);
        }}

        .rail-legend {{
            display: flex;
            justify-content: space-between;
            font-size: 0.75em;
            color: #475569;
            gap: 6px;
        }}

        .score-lens {{
            margin-top: 8px;
            display: grid;
            gap: 6px;
        }}

        .score-row {{
            display: grid;
            grid-template-columns: 52px 1fr 62px;
            align-items: center;
            gap: 8px;
            font-size: 0.82em;
            color: #334155;
        }}

        .score-row.actual-main {{
            font-weight: 700;
            color: #0f172a;
        }}

        .score-row.pred-main {{
            font-weight: 700;
            color: #1d4ed8;
        }}

        .score-track {{
            height: 8px;
            border-radius: 6px;
            background: #e2e8f0;
            overflow: hidden;
            display: flex;
        }}

        .score-bar-home {{ background: #2563eb; }}
        .score-bar-away {{ background: #94a3b8; }}

        .match-footer {{
            display: flex;
            flex-wrap: wrap;
            gap: 14px;
            margin-top: 10px;
            padding-top: 10px;
            border-top: 1px solid #e2e8f0;
            font-size: 0.85em;
            color: #475569;
        }}
        
        .match-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
        }}
        
        .match-teams {{
            display: table;
            width: 100%;
            table-layout: fixed;
            margin-bottom: 8px;
        }}

        .match-cell {{
            display: table-cell;
            vertical-align: middle;
        }}

        .match-cell.left {{ width: 40%; }}
        .match-cell.center {{ width: 20%; text-align: center; }}
        .match-cell.right {{ width: 40%; }}
        .match-cell.left .team-box {{ justify-content: flex-end; }}
        .match-cell.right .team-box {{ justify-content: flex-end; }}

        .score-header-stack {{
            display: none;
        }}

        .score-compare-header {{
            display: flex;
            align-items: center;
            justify-content: center;
        }}

        .score-badge-wrap {{
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 0.82em;
            font-weight: 700;
            color: #334155;
        }}

        .score-badge-wrap .label {{
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
            font-size: 0.75em;
        }}

        .score-badge.predicted {{
            background: #1d4ed8;
        }}

        .center-score-stack {{
            display: grid;
            gap: 6px;
            justify-items: center;
            min-width: 150px;
        }}

        .center-score-line {{
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
        }}

        .center-score-line .label {{
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
            font-size: 0.75em;
            font-weight: 700;
            min-width: 62px;
            text-align: right;
        }}
        
        .team-box {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 1.24em;
            font-weight: 600;
            width: 100%;
        }}
        
        .team-box.team-right {{
            flex-direction: row-reverse;
            text-align: right;
        }}
        
        .team-flag {{
            width: 32px;
            height: 24px;
            border-radius: 3px;
            object-fit: cover;
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }}
        
        .vs-divider {{
            color: #999;
            font-weight: 600;
            font-size: 0.85em;
            padding: 0 8px;
        }}
        
        .score-badge {{
            background: #222;
            color: #fff;
            font-size: 1.15em;
            font-weight: 700;
            padding: 4px 14px;
            border-radius: 8px;
            letter-spacing: 2px;
            min-width: 60px;
            text-align: center;
            box-shadow: 0 2px 6px rgba(0,0,0,0.25);
        }}
        
        .match-info {{
            display: flex;
            gap: 20px;
            margin-top: 10px;
            padding-top: 10px;
            border-top: 1px solid #dee2e6;
            font-size: 0.9em;
            color: #666;
        }}
        
        .match-venue {{
            display: flex;
            align-items: center;
            gap: 5px;
        }}
        
        .match-time {{
            display: flex;
            align-items: center;
            gap: 5px;
        }}
        
        .probabilities {{
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 0;
            margin: 8px auto;
            width: fit-content;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 6px rgba(0,0,0,0.15);
        }}
        
        .prob-item {{
            padding: 8px 16px;
            font-size: 0.9em;
            font-weight: 700;
            text-align: center;
            min-width: 70px;
            border-right: 2px solid rgba(255,255,255,0.3);
        }}
        
        .prob-item:last-child {{
            border-right: none;
        }}
        
        /* Default: muted/gray bars; only the picked result gets a highlight */
        .prob-item {{
            background: #e9ecef;
            color: #666;
        }}

        .prob-item.picked.prob-team1 {{
            background: linear-gradient(135deg, #0066cc 0%, #0052a3 100%);
            color: white;
        }}

        .prob-item.picked.prob-draw {{
            background: linear-gradient(135deg, #ffc107 0%, #ff9800 100%);
            color: white;
        }}

        .prob-item.picked.prob-team2 {{
            background: linear-gradient(135deg, #0066cc 0%, #0052a3 100%);
            color: white;
        }}
        
        /* Standings Table */
        .standings-container {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            margin-bottom: 25px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        }}
        
        .standings-title {{
            font-size: 1.6em;
            font-weight: 700;
            color: #667eea;
            margin-bottom: 15px;
        }}
        
        .standings-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
            gap: 20px;
        }}
        
        .group-standings {{
            background: #f8f9fa;
            border-radius: 10px;
            padding: 15px;
        }}
        
        .group-standings-title {{
            font-size: 1.2em;
            font-weight: 700;
            color: #667eea;
            margin-bottom: 10px;
            padding-bottom: 8px;
            border-bottom: 2px solid #667eea;
        }}
        
        .standings-team {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px;
            margin-bottom: 6px;
            background: white;
            border-radius: 8px;
            border-left: 4px solid #28a745;
        }}
        
        .standings-team.third {{ border-left-color: #ffc107; }}
        .standings-team.eliminated {{ border-left-color: #dc3545; opacity: 0.6; }}
        
        .team-info {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        
        .team-position {{
            font-weight: 700;
            color: #667eea;
            min-width: 25px;
            font-size: 1em;
        }}
        
        .advance-prob {{
            font-weight: 700;
            padding: 5px 12px;
            border-radius: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-size: 0.85em;
        }}
        
        /* Champion Banner */
        .champion-banner {{
            background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%);
            color: #333;
            padding: 30px;
            border-radius: 20px;
            margin-bottom: 30px;
            text-align: center;
            box-shadow: 0 15px 50px rgba(255, 215, 0, 0.4);
            border: 3px solid #FFD700;
        }}
        
        .champion-banner h2 {{
            font-size: 2.5em;
            margin-bottom: 15px;
            font-weight: 700;
        }}
        
        .champion-team {{
            font-size: 3.5em;
            margin: 15px 0;
            font-weight: 700;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 15px;
        }}
        
        .champion-flag {{
            width: 64px;
            height: 64px;
            border-radius: 8px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.3);
        }}
        
        .podium {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .podium-place {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .podium-place.first {{ border-top: 5px solid #FFD700; }}
        .podium-place.second {{ border-top: 5px solid #C0C0C0; }}
        .podium-place.third {{ border-top: 5px solid #CD7F32; }}
        
        .podium-medal {{
            font-size: 3.5em;
            margin-bottom: 10px;
        }}
        
        .podium-team {{
            font-size: 1.8em;
            font-weight: 600;
            margin: 10px 0;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
        }}
        
        .podium-flag {{
            width: 40px;
            height: 40px;
            border-radius: 6px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }}
        
        /* Knockout Stages */
        .section-header {{
            background: white;
            padding: 15px 25px;
            border-radius: 12px;
            margin: 20px 0 15px 0;
            box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        }}
        
        .section-header h2 {{
            color: #667eea;
            font-size: 1.8em;
            font-weight: 700;
        }}
        
        .knockout-stage {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            margin-bottom: 25px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        }}
        
        .knockout-matches {{
            display: grid;
            gap: 12px;
        }}
        
        .knockout-match {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 18px;
            background: #f8f9fa;
            border-radius: 10px;
            border-left: 4px solid #667eea;
            transition: transform 0.2s;
        }}
        
        .knockout-match:hover {{
            transform: translateX(5px);
        }}
        
        .knockout-match.final {{
            border-left-color: #FFD700;
            background: linear-gradient(to right, #FFF9E6, #f8f9fa);
        }}
        
        .knockout-teams {{
            display: flex;
            align-items: center;
            gap: 20px;
            flex: 1;
        }}
        
        .knockout-team {{
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.1em;
            font-weight: 500;
        }}
        
        .knockout-team.winner {{
            font-weight: 700;
            color: #28a745;
        }}
        
        .knockout-flag {{
            width: 32px;
            height: 32px;
            border-radius: 4px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }}
        
        .winner-indicator {{
            background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
            color: white;
            padding: 6px 18px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.85em;
        }}
        
        .model-info {{
            text-align: center;
            color: white;
            margin-top: 30px;
            padding: 20px;
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(15px);
            border-radius: 15px;
            border: 1px solid rgba(255, 255, 255, 0.3);
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>⚽ FIFA World Cup 2026</h1>
            <div class="subtitle">Complete Tournament Predictions</div>
            <div class="subtitle">© 2026 Paco Da Fieno</div>
            <div style="margin-top: 10px; opacity: 0.85;">Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p ET')}</div>
        </div>
        
        <!-- Tab Navigation -->
        <div class="tab-nav">
            <button class="tab-button active" onclick="showTab('group-stage')">📊 Group Stage</button>
            <button class="tab-button" onclick="showTab('group-standings')">📈 Standings</button>
            <button class="tab-button" onclick="showTab('round-32')">⚡ Round of 32</button>
            <button class="tab-button" onclick="showTab('round-16')">🔥 Round of 16</button>
            <button class="tab-button" onclick="showTab('quarterfinals')">🎯 Quarter-Finals</button>
            <button class="tab-button" onclick="showTab('semifinals')">⚡ Semi-Finals</button>
            <button class="tab-button" onclick="showTab('final')">🏆 Final</button>
        </div>
        
        <!-- GROUP STAGE MATCHES TAB -->
        <div id="group-stage" class="tab-content active">
    {group_analysis_html}
"""

# Generate group stage matches
for group_id in sorted(groups_dict.keys()):
    group_matches = [m for m in all_group_matches if m['group'] == group_id]
    
    html_content += f"""
            <div class="group-section">
                <div class="group-title">Group {group_id}</div>
"""
    
    for match in group_matches:
        disp_team1 = get_display_name(match['team1'])
        disp_team2 = get_display_name(match['team2'])
        
        # Determine picked outcome using shared draw-sensitivity rule.
        p1 = match['win_prob']
        pd = match['draw_prob']
        p2 = match['loss_prob']
        picked, _ = pick_outcome_from_probs(p1, pd, p2)

        is_completed = match.get('status') == 'completed'
        is_correct = bool(match.get('is_correct')) if is_completed else False
        card_state = 'completed-correct' if is_completed and is_correct else 'completed-wrong' if is_completed else 'pending'

        pred_label = disp_team1 if picked == 'team1' else 'Draw' if picked == 'draw' else disp_team2
        pred_conf = float(match.get('pred_confidence') or 0.0)
        if pred_conf >= 0.60:
            conf_bucket = 'High confidence'
        elif pred_conf >= 0.45:
            conf_bucket = 'Medium confidence'
        else:
            conf_bucket = 'Low confidence'

        actual_outcome = match.get('actual_outcome')
        actual_label = 'Pending'
        marker_left = None
        if actual_outcome == 'team1':
            actual_label = disp_team1
            marker_left = (p1 * 100.0) / 2.0
        elif actual_outcome == 'draw':
            actual_label = 'Draw'
            marker_left = (p1 * 100.0) + ((pd * 100.0) / 2.0)
        elif actual_outcome == 'team2':
            actual_label = disp_team2
            marker_left = ((p1 + pd) * 100.0) + ((p2 * 100.0) / 2.0)

        actual_outcome_prob = float(match.get('actual_outcome_prob') or 0.0)
        surprise_bits = None
        if is_completed and actual_outcome_prob > 0:
            surprise_bits = float(-np.log2(max(actual_outcome_prob, 1e-6)))

        pred_s1 = int(match.get('pred_score1') or 0)
        pred_s2 = int(match.get('pred_score2') or 0)
        act_s1 = int(match.get('score1') or 0)
        act_s2 = int(match.get('score2') or 0)
        score_den = max(pred_s1, pred_s2, act_s1, act_s2, 1)
        pred_home_w = (pred_s1 / score_den) * 100.0
        pred_away_w = (pred_s2 / score_den) * 100.0
        act_home_w = (act_s1 / score_den) * 100.0 if is_completed else 0.0
        act_away_w = (act_s2 / score_den) * 100.0 if is_completed else 0.0

        outcome_chip = '<span class="metric-chip good">Outcome: Correct</span>' if is_completed and is_correct else '<span class="metric-chip bad">Outcome: Wrong</span>' if is_completed else '<span class="metric-chip warn">Outcome: Pending</span>'
        confidence_chip = f'<span class="metric-chip">Confidence: {pred_conf:.1%} ({conf_bucket})</span>'
        if is_completed and surprise_bits is not None:
            surprise_chip = f'<span class="metric-chip">Surprise: {surprise_bits:.2f} bits</span>'
            score_chip = (
                f'<span class="metric-chip">Score L1: {int(match.get("score_abs_error") or 0)}</span>'
                f'<span class="metric-chip">GD error: {int(match.get("goal_diff_error") or 0)}</span>'
            )
        else:
            surprise_chip = '<span class="metric-chip warn">Surprise: pending</span>'
            score_chip = '<span class="metric-chip warn">Score quality: pending</span>'

        actual_marker_html = ''
        if marker_left is not None:
            actual_marker_html = f'<div class="actual-marker" style="left: {max(0.0, min(99.0, marker_left)):.2f}%;" title="Actual outcome marker"></div>'
        
        html_content += f"""
                <div class="match-card {card_state}">
                    <div class="match-topline">
                        <div class="status-pill {'completed' if is_completed else 'pending'}">{'Completed' if is_completed else 'Pending'}</div>
                        <div class="chip-row">{outcome_chip}{confidence_chip}{surprise_chip}{score_chip}</div>
                    </div>
                    <div class="match-teams">
                        <div class="match-cell left">
                            <div class="team-box">
                                <img src="{get_flag_url(match['orig1'])}" alt="{disp_team1}" class="team-flag" onerror="this.style.display='none'">
                                <span>{disp_team1}</span>
                            </div>
                        </div>
                        <div class="match-cell center">
                            <div class="center-score-stack">
                                <div class="center-score-line">
                                    <span class="label">Actual</span>
                                    <span class="score-badge">{f'{act_s1} &ndash; {act_s2}' if is_completed else 'TBD'}</span>
                                </div>
                                <div class="center-score-line">
                                    <span class="label">Predicted</span>
                                    <span class="score-badge predicted">{pred_s1} &ndash; {pred_s2}</span>
                                </div>
                            </div>
                        </div>
                        <div class="match-cell right">
                            <div class="team-box team-right">
                                <img src="{get_flag_url(match['orig2'])}" alt="{disp_team2}" class="team-flag" onerror="this.style.display='none'">
                                <span>{disp_team2}</span>
                            </div>
                        </div>
                    </div>

                    <div class="compare-grid">
                        <div class="compare-lane">
                            <div class="compare-label">Prediction</div>
                            <div class="compare-score">Outcome: {pred_label} ({pred_conf:.1%})</div>
                            <div class="probability-rail">
                                <div class="rail-seg-home" style="width: {p1 * 100:.2f}%;"></div>
                                <div class="rail-seg-draw" style="width: {pd * 100:.2f}%;"></div>
                                <div class="rail-seg-away" style="width: {p2 * 100:.2f}%;"></div>
                                {actual_marker_html}
                            </div>
                            <div class="rail-legend">
                                <span>{disp_team1}: {p1:.1%}</span>
                                <span>Draw: {pd:.1%}</span>
                                <span>{disp_team2}: {p2:.1%}</span>
                            </div>
                        </div>

                        <div class="compare-lane">
                            <div class="compare-label">Actual</div>
                            <div class="compare-score">Outcome: {actual_label}{f' ({actual_outcome_prob:.1%})' if is_completed else ''}</div>
                            <div class="score-lens">
                                <div class="score-row actual-main">
                                    <span>Actual</span>
                                    <div class="score-track">
                                        <div class="score-bar-home" style="width: {act_home_w:.2f}%;"></div>
                                        <div class="score-bar-away" style="width: {act_away_w:.2f}%;"></div>
                                    </div>
                                    <span>{f'{act_s1}-{act_s2}' if is_completed else 'TBD'}</span>
                                </div>
                                <div class="score-row pred-main">
                                    <span>Pred</span>
                                    <div class="score-track">
                                        <div class="score-bar-home" style="width: {pred_home_w:.2f}%;"></div>
                                        <div class="score-bar-away" style="width: {pred_away_w:.2f}%;"></div>
                                    </div>
                                    <span>{pred_s1}-{pred_s2}</span>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div class="match-footer">
                        <div class="match-time">⏰ {match['datetime']}</div>
                        <div class="match-venue">📍 {match['venue']}</div>
                        <div class="match-explanation">💡 {match['explanation']}</div>
                    </div>
                </div>
"""
    
    html_content += """
            </div>
"""

html_content += """
        </div>
        
        <!-- GROUP STANDINGS TAB -->
        <div id="group-standings" class="tab-content">
            <div class="standings-container">
                <div class="standings-title">""" + standings_title + """</div>
                <div class="standings-grid">
"""

# Generate standings for HTML display from the already computed table
# (actual completed matches + projected unresolved fixtures).
for group_id in sorted(groups_dict.keys()):
    table = group_table_results[group_id]
    ordered = table['ordered']
    points = table['points']
    goal_diff = table['goal_diff']
    goals_for = table['goals_for']

    html_content += f"""
                    <div class="group-standings">
                        <div class="group-standings-title">Group {group_id}</div>
"""

    for idx, team in enumerate(ordered, 1):
        orig_name = original_names.get(team, team)
        disp_team = get_display_name(team)
        pts = points[team]
        gd = goal_diff[team]
        gf = goals_for[team]
        border_class = "" if idx <= 2 else "third" if idx == 3 else "eliminated"

        html_content += f"""
                        <div class="standings-team {border_class}">
                            <div class="team-info">
                                <span class="team-position">{idx}</span>
                                <img src="{get_flag_url(orig_name)}" alt="{disp_team}" class="team-flag" onerror="this.style.display='none'">
                                <span>{disp_team}</span>
                            </div>
                            <div class="advance-prob">{pts} pts · GD: {gd:+d} · GF: {gf}</div>
                        </div>
"""

    html_content += """
                    </div>
"""

html_content += """
                </div>
            </div>
        </div>
        
        <!-- ROUND OF 32 TAB -->
        <div id="round-32" class="tab-content">
""" + r32_analysis_html + """
            <div class="knockout-stage">
                <div class="standings-title" style="margin-bottom: 18px;">""" + r32_title + """</div>
                <div class="knockout-matches">
"""

for result in r32_results:
    html_content += render_knockout_match_card(result, original_names)

html_content += """
                </div>
            </div>
        </div>
        
        <!-- ROUND OF 16 TAB -->
        <div id="round-16" class="tab-content">
            """ + r16_analysis_html + """
            <div class="knockout-stage">
                <div class="knockout-matches">
"""

for result in r16_results:
    html_content += render_knockout_match_card(result, original_names)

html_content += """
                </div>
            </div>
        </div>
        
        <!-- QUARTER-FINALS TAB -->
        <div id="quarterfinals" class="tab-content">
            """ + qf_analysis_html + """
            <div class="knockout-stage">
                <div class="knockout-matches">
"""

for result in qf_results:
    html_content += render_knockout_match_card(result, original_names)

html_content += """
                </div>
            </div>
        </div>
        
        <!-- SEMI-FINALS TAB -->
        <div id="semifinals" class="tab-content">
            """ + sf_analysis_html + """
            <div class="knockout-stage">
                <div class="knockout-matches">
"""

for result in sf_results:
    html_content += render_knockout_match_card(result, original_names)

html_content += """
                </div>
            </div>
        </div>
        
        <!-- FINAL TAB -->
        <div id="final" class="tab-content">
            """ + final_analysis_html + """
            <div class="champion-banner">
                <h2>🏆 Predicted Champion</h2>
                <div class="champion-team">
"""
orig_champion = original_names.get(champion, champion)
disp_champion_banner = get_display_name(champion)
html_content += f"""                    <img src="{get_flag_url(orig_champion)}" alt="{disp_champion_banner}" class="champion-flag" onerror="this.style.display='none'">
                    <span>{disp_champion_banner}</span>
                </div>
                <div style="font-size: 1.2em; opacity: 0.9;">Probability: {final_result['advance_prob']:.1%}</div>
            </div>
            
            <div class="podium">
                <div class="podium-place first">
                    <div class="podium-medal">🥇</div>
                    <div style="font-size: 1.2em; font-weight: 700; color: #FFD700;">Champion</div>
                    <div class="podium-team">
                        <img src="{get_flag_url(orig_champion)}" alt="{disp_champion_banner}" class="podium-flag" onerror="this.style.display='none'">
                        <span>{disp_champion_banner}</span>
                    </div>
                </div>
                <div class="podium-place second">
                    <div class="podium-medal">🥈</div>
                    <div style="font-size: 1.2em; font-weight: 700; color: #C0C0C0;">Runner-up</div>
                    <div class="podium-team">
"""
orig_runner = original_names.get(runner_up, runner_up)
disp_runner = get_display_name(runner_up)
html_content += f"""                        <img src="{get_flag_url(orig_runner)}" alt="{disp_runner}" class="podium-flag" onerror="this.style.display='none'">
                        <span>{disp_runner}</span>
                    </div>
                </div>
                <div class="podium-place third">
                    <div class="podium-medal">🥉</div>
                    <div style="font-size: 1.2em; font-weight: 700; color: #CD7F32;">Third Place</div>
                    <div class="podium-team">
"""
orig_third = original_names.get(third_place_winner, third_place_winner)
disp_third_podium = get_display_name(third_place_winner)
html_content += f"""                        <img src="{get_flag_url(orig_third)}" alt="{disp_third_podium}" class="podium-flag" onerror="this.style.display='none'">
                        <span>{disp_third_podium}</span>
                    </div>
                </div>
            </div>
            
            <div class="section-header">
                <h2>🏅 Final & Third Place Match</h2>
            </div>
            
            <div class="knockout-stage">
                <div class="knockout-matches">
                    <div class="knockout-match final">
                        <div class="knockout-teams">
                            <div class="knockout-team {'winner' if champion == final_match[0] else ''}">
"""
orig_f1 = original_names.get(final_match[0], final_match[0])
orig_f2 = original_names.get(final_match[1], final_match[1])
disp_f1 = get_display_name(final_match[0])
disp_f2 = get_display_name(final_match[1])
disp_champion = get_display_name(champion)

# Determine picked outcome for final using SD-based rule
pf1 = final_result['win_prob']
pdf = final_result['draw_prob']
pf2 = final_result['loss_prob']
from math import sqrt
se_f = sqrt((pf1 * (1 - pf1)) / N_EFFECTIVE + (pf2 * (1 - pf2)) / N_EFFECTIVE)
if se_f > 0 and abs(pf1 - pf2) <= K_SD * se_f and pdf >= MIN_DRAW_PROB:
    picked_f = 'draw'
else:
    if pf1 >= pdf and pf1 >= pf2:
        picked_f = 'team1'
    elif pf2 >= pdf and pf2 > pf1:
        picked_f = 'team2'
    else:
        picked_f = 'draw'

f_team1_cls = 'prob-item prob-team1' + (' picked' if picked_f == 'team1' else '')
f_draw_cls = 'prob-item prob-draw' + (' picked' if picked_f == 'draw' else '')
f_team2_cls = 'prob-item prob-team2' + (' picked' if picked_f == 'team2' else '')

html_content += f"""                                <img src="{get_flag_url(orig_f1)}" alt="{disp_f1}" class="knockout-flag" onerror="this.style.display='none'">
                                <span>{disp_f1}</span>
                            </div>
                            <span class="score-badge">{final_result['score1']} &ndash; {final_result['score2']}</span>
                            <div class="knockout-team {'winner' if champion == final_match[1] else ''}">
                                <img src="{get_flag_url(orig_f2)}" alt="{disp_f2}" class="knockout-flag" onerror="this.style.display='none'">
                                <span>{disp_f2}</span>
                            </div>
                        </div>
                        <div style="display: flex; flex-direction: column; gap: 8px; align-items: center;">
                            <div class="probabilities">
                                <span class="{f_team1_cls}"><strong>{disp_f1}:</strong> {final_result['win_prob']:.1%}</span>
                                <span class="{f_draw_cls}"><strong>Draw:</strong> {final_result['draw_prob']:.1%}</span>
                                <span class="{f_team2_cls}"><strong>{disp_f2}:</strong> {final_result['loss_prob']:.1%}</span>
                            </div>
                            <div class="match-explanation">🏁 Predicted result: {disp_f1} {final_result['pred_score1']} &ndash; {final_result['pred_score2']} {disp_f2} (winner: {get_display_name(final_result['winner'])})</div>
                            <div class="winner-indicator">🏆 Champion: {disp_champion} ({final_result['advance_prob']:.1%})</div>
                            <div class="match-explanation" style="font-size: 0.85em; opacity: 0.75;">💡 {final_result['explanation']}</div>
                        </div>
                    </div>
                    
                    <div class="knockout-match">
                        <div class="knockout-teams">
                            <div class="knockout-team {'winner' if third_place_winner == third_place_match[0] else ''}">
"""
orig_t1 = original_names.get(third_place_match[0], third_place_match[0])
orig_t2 = original_names.get(third_place_match[1], third_place_match[1])
disp_t1 = get_display_name(third_place_match[0])
disp_t2 = get_display_name(third_place_match[1])
disp_third = get_display_name(third_place_winner)

# Determine picked outcome for third-place using SD-based rule
pt1 = third_result['win_prob']
ptd = third_result['draw_prob']
pt2 = third_result['loss_prob']
se_t = sqrt((pt1 * (1 - pt1)) / N_EFFECTIVE + (pt2 * (1 - pt2)) / N_EFFECTIVE)
if se_t > 0 and abs(pt1 - pt2) <= K_SD * se_t and ptd >= MIN_DRAW_PROB:
    picked_t = 'draw'
else:
    if pt1 >= ptd and pt1 >= pt2:
        picked_t = 'team1'
    elif pt2 >= ptd and pt2 > pt1:
        picked_t = 'team2'
    else:
        picked_t = 'draw'

t_team1_cls = 'prob-item prob-team1' + (' picked' if picked_t == 'team1' else '')
t_draw_cls = 'prob-item prob-draw' + (' picked' if picked_t == 'draw' else '')
t_team2_cls = 'prob-item prob-team2' + (' picked' if picked_t == 'team2' else '')

html_content += f"""                                <img src="{get_flag_url(orig_t1)}" alt="{disp_t1}" class="knockout-flag" onerror="this.style.display='none'">
                                <span>{disp_t1}</span>
                            </div>
                            <span class="score-badge">{third_result['score1']} &ndash; {third_result['score2']}</span>
                            <div class="knockout-team {'winner' if third_place_winner == third_place_match[1] else ''}">
                                <img src="{get_flag_url(orig_t2)}" alt="{disp_t2}" class="knockout-flag" onerror="this.style.display='none'">
                                <span>{disp_t2}</span>
                            </div>
                        </div>
                        <div style="display: flex; flex-direction: column; gap: 8px; align-items: center;">
                            <div class="probabilities">
                                <span class="{t_team1_cls}"><strong>{disp_t1}:</strong> {third_result['win_prob']:.1%}</span>
                                <span class="{t_draw_cls}"><strong>Draw:</strong> {third_result['draw_prob']:.1%}</span>
                                <span class="{t_team2_cls}"><strong>{disp_t2}:</strong> {third_result['loss_prob']:.1%}</span>
                            </div>
                            <div class="match-explanation">🏁 Predicted result: {disp_t1} {third_result['pred_score1']} &ndash; {third_result['pred_score2']} {disp_t2} (winner: {get_display_name(third_result['winner'])})</div>
                            <div class="winner-indicator">🥉 Third Place: {disp_third} ({third_result['advance_prob']:.1%})</div>
                            <div class="match-explanation" style="font-size: 0.85em; opacity: 0.75;">💡 {third_result['explanation']}</div>
                        </div>
                    </div>
                </div>
            </div>
            {tournament_summary_html}
        </div>
        
        <div class="model-info">
            <h3>About These Predictions</h3>
            <p>Current phase context: {current_phase}</p>
            <p>Machine learning models trained on historical World Cup data</p>
            <p>v5 Model: FIFA Elo + Coach Performance + Team Cohesion</p>
            <p>Tie-break Model: 5 features including penalty shootout statistics</p>
            <p>Group standings use actual completed matches plus projections only for unresolved fixtures</p>
        </div>
    </div>
    
    <script>
        function showTab(tabId) {{
            // Hide all tabs
            const tabs = document.querySelectorAll('.tab-content');
            tabs.forEach(tab => tab.classList.remove('active'));
            
            // Remove active from all buttons
            const buttons = document.querySelectorAll('.tab-button');
            buttons.forEach(btn => btn.classList.remove('active'));
            
            // Show selected tab
            document.getElementById(tabId).classList.add('active');
            
            // Activate clicked button
            event.target.classList.add('active');
        }}
    </script>
</body>
</html>
"""

# Save HTML file
output_file = 'wc2026_complete_predictions.html'
with open(output_file, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"\n✓ Complete HTML visualization saved to: {output_file}")
print(f"✓ Separated live output files saved to: {live_output_dir}")
print("\n" + "=" * 80)
print("TOURNAMENT PREDICTION COMPLETE!")
print("=" * 80)
print(f"\n🏆 Champion: {champion}")
print(f"🥈 Runner-up: {runner_up}")
print(f"🥉 Third place: {third_place_winner}")
print(f"\nOpen {output_file} to explore all {len(all_group_matches)} group stage matches + knockouts!")
