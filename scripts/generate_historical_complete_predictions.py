"""
Generate WC2026-style complete prediction dashboards for tracked historical World Cups.

Outputs:
- wc<year>_complete_predictions.html (one file per tracked year)
- wc_historical_complete_predictions_index.html (root index)

This uses the same modeling core as historical backtests and supports live nowcasting
(online model refits during each tournament) for context-aware phase predictions.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.backtest_historical_world_cups import (
    _build_cohesion_lookup,
    _build_goal_stats_lookup,
    _evaluate_year,
    _prepare_matches,
)

STAGE_ORDER = [
    ("group", "Group Stage"),
    ("round_of_32", "Round of 32"),
    ("round_of_16", "Round of 16"),
    ("quarter_final", "Quarter-Finals"),
    ("semi_final", "Semi-Finals"),
    ("third_place", "Third Place"),
    ("final", "Final"),
]


def _infer_groups_from_group_matches(group_df: pd.DataFrame) -> Dict[str, Set[str]]:
    teams = sorted(set(group_df["team_1"]).union(set(group_df["team_2"])))
    adj: Dict[str, Set[str]] = {t: set() for t in teams}

    for _, r in group_df.iterrows():
        t1 = str(r["team_1"])
        t2 = str(r["team_2"])
        adj[t1].add(t2)
        adj[t2].add(t1)

    seen: Set[str] = set()
    comps: List[List[str]] = []
    for t in teams:
        if t in seen:
            continue
        stack = [t]
        comp: List[str] = []
        seen.add(t)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append(sorted(comp))

    comps = sorted(comps, key=lambda c: c[0] if c else "")
    labels = [chr(ord("A") + i) for i in range(len(comps))]
    return {lbl: set(comp) for lbl, comp in zip(labels, comps)}


def _standings_from_matches(
    matches_df: pd.DataFrame,
    group_map: Dict[str, Set[str]],
    use_predicted: bool,
) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}

    for g, teams in group_map.items():
        rows = {
            t: {"team": t, "pts": 0, "gf": 0, "ga": 0, "gd": 0, "wins": 0, "draws": 0, "losses": 0}
            for t in teams
        }

        gdf = matches_df[matches_df["team_1"].isin(teams) & matches_df["team_2"].isin(teams)].copy()
        for _, r in gdf.iterrows():
            t1 = str(r["team_1"])
            t2 = str(r["team_2"])

            if use_predicted and pd.notna(r.get("pred_score_1")) and pd.notna(r.get("pred_score_2")):
                s1 = int(r["pred_score_1"])
                s2 = int(r["pred_score_2"])
            else:
                s1 = int(r.get("actual_score_1", 0))
                s2 = int(r.get("actual_score_2", 0))

            rows[t1]["gf"] += s1
            rows[t1]["ga"] += s2
            rows[t2]["gf"] += s2
            rows[t2]["ga"] += s1

            if s1 > s2:
                rows[t1]["pts"] += 3
                rows[t1]["wins"] += 1
                rows[t2]["losses"] += 1
            elif s1 < s2:
                rows[t2]["pts"] += 3
                rows[t2]["wins"] += 1
                rows[t1]["losses"] += 1
            else:
                rows[t1]["pts"] += 1
                rows[t2]["pts"] += 1
                rows[t1]["draws"] += 1
                rows[t2]["draws"] += 1

        sdf = pd.DataFrame(list(rows.values()))
        sdf["gd"] = sdf["gf"] - sdf["ga"]
        sdf = sdf.sort_values(["pts", "gd", "gf", "team"], ascending=[False, False, False, True]).reset_index(drop=True)
        sdf["pos"] = np.arange(1, len(sdf) + 1)
        out[g] = sdf

    return out


def _compute_group_advancement_accuracy(details_df: pd.DataFrame) -> Tuple[str, Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    gdf = details_df[details_df["stage"] == "group"].copy()
    if gdf.empty:
        return "N/A (no group matches)", {}, {}

    group_map = _infer_groups_from_group_matches(gdf)
    actual_tables = _standings_from_matches(gdf, group_map, use_predicted=False)
    pred_tables = _standings_from_matches(gdf, group_map, use_predicted=True)

    actual_top2: Set[str] = set()
    pred_top2: Set[str] = set()
    for g in group_map:
        actual_top2.update(actual_tables[g].head(2)["team"].tolist())
        pred_top2.update(pred_tables[g].head(2)["team"].tolist())

    matched = len(actual_top2.intersection(pred_top2))
    denom = len(actual_top2) if actual_top2 else 1
    txt = f"{matched / denom:.1%} ({matched}/{denom} predicted teams matched actual qualifiers)"
    return txt, actual_tables, pred_tables


def _infer_actual_advancer(row: pd.Series, stage_team_sets: Dict[str, Set[str]]) -> Optional[str]:
    t1 = str(row["team_1"])
    t2 = str(row["team_2"])
    actual = str(row.get("actual", ""))
    stage = str(row.get("stage", ""))

    if actual == "Win":
        return t1
    if actual == "Loss":
        return t2

    # Knockout draw: infer winner from next phase participants when possible.
    next_stage_map = {
        "round_of_32": "round_of_16",
        "round_of_16": "quarter_final",
        "quarter_final": "semi_final",
    }

    if stage in next_stage_map:
        next_teams = stage_team_sets.get(next_stage_map[stage], set())
        t1_in = t1 in next_teams
        t2_in = t2 in next_teams
        if t1_in and not t2_in:
            return t1
        if t2_in and not t1_in:
            return t2

    if stage == "semi_final":
        finalists = stage_team_sets.get("final", set())
        if t1 in finalists and t2 not in finalists:
            return t1
        if t2 in finalists and t1 not in finalists:
            return t2

    return None


def _predicted_advancer_with_tiebreak(row: pd.Series) -> str:
    t1 = str(row["team_1"])
    t2 = str(row["team_2"])
    pred = str(row.get("predicted", ""))
    stage = str(row.get("stage", ""))
    knockout = stage != "group"

    if pred == "Win":
        return t1
    if pred == "Loss":
        return t2

    # For knockout draws, resolve as a tie-break proxy using decisive-probability share.
    if knockout:
        p1 = float(row.get("p_win", 0.5))
        p2 = float(row.get("p_loss", 0.5))
        return t1 if p1 >= p2 else t2

    return t1 if float(row.get("p_win", 0.5)) >= float(row.get("p_loss", 0.5)) else t2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate complete per-tournament historical prediction dashboards."
    )
    parser.add_argument("--mode", choices=["rolling", "loto"], default="loto")
    parser.add_argument("--years", nargs="*", type=int, default=None)
    parser.add_argument(
        "--team-features-file",
        default="data/silver/teams/team_features_historical_backfill_20260713_095547.parquet",
    )
    parser.add_argument(
        "--nowcast-retrain",
        action="store_true",
        help="Enable live nowcasting (online refit) during each tournament.",
    )
    parser.add_argument(
        "--nowcast-retrain-every",
        type=int,
        default=1,
        help="Refit cadence for nowcasting mode.",
    )
    parser.add_argument(
        "--output-prefix",
        default="wc",
        help="Prefix for generated per-year HTML files. Example: 'wc' => wc2010_complete_predictions.html",
    )
    parser.add_argument(
        "--index-output",
        default="wc_historical_complete_predictions_index.html",
        help="Output path for index HTML.",
    )
    return parser.parse_args()


def _stage_label(stage: str) -> str:
    mapping = {
        "group": "Group Stage",
        "round_of_32": "Round of 32",
        "round_of_16": "Round of 16",
        "quarter_final": "Quarter-Finals",
        "semi_final": "Semi-Finals",
        "third_place": "Third Place",
        "final": "Final",
    }
    return mapping.get(stage, stage.replace("_", " ").title())


def _predicted_advancer(row: pd.Series) -> str:
    if row["predicted"] == "Win":
        return str(row["team_1"])
    if row["predicted"] == "Loss":
        return str(row["team_2"])
    return str(row["team_1"]) if float(row["p_win"]) >= float(row["p_loss"]) else str(row["team_2"])


def _actual_advancer(row: pd.Series) -> str:
    if row["actual"] == "Win":
        return str(row["team_1"])
    if row["actual"] == "Loss":
        return str(row["team_2"])
    return str(row["team_1"]) if float(row.get("actual_score_1", 0)) >= float(row.get("actual_score_2", 0)) else str(row["team_2"])


def _phase_metrics(
    phase_df: pd.DataFrame,
    phase_key: str,
    group_advancement_text: str,
    stage_team_sets: Dict[str, Set[str]],
) -> Tuple[str, str, str]:
    if phase_df.empty:
        return (
            "N/A (no matches in this phase)",
            "N/A",
            "N/A",
        )

    acc = float(phase_df["correct"].mean())
    result_text = f"{acc:.1%} ({len(phase_df)} matches)"

    if phase_key == "group":
        moving_on_text = group_advancement_text
    else:
        tmp = phase_df.copy()
        tmp["pred_adv"] = tmp.apply(_predicted_advancer_with_tiebreak, axis=1)
        tmp["actual_adv"] = tmp.apply(lambda r: _infer_actual_advancer(r, stage_team_sets), axis=1)
        eval_df = tmp[tmp["actual_adv"].notna()].copy()
        if eval_df.empty:
            moving_on_text = "N/A (advancer inference unavailable)"
        else:
            adv_acc = float((eval_df["pred_adv"] == eval_df["actual_adv"]).mean())
            moving_on_text = (
                f"{adv_acc:.1%} ({int((eval_df['pred_adv'] == eval_df['actual_adv']).sum())}/{len(eval_df)} predicted teams matched; "
                f"{len(phase_df) - len(eval_df)} unresolved)"
            )

    l1 = pd.to_numeric(phase_df.get("score_l1"), errors="coerce")
    l1_valid = l1.notna()
    if l1_valid.any():
        l1_mae = float(l1[l1_valid].mean())
        exact = float((l1[l1_valid] == 0).mean())
        score_text = f"L1 MAE {l1_mae:.2f} goals | exact-score hit {exact:.1%} ({int(l1_valid.sum())} matches)"
    else:
        score_text = "N/A (score diagnostics unavailable)"

    return result_text, moving_on_text, score_text


def _render_match_card(row: pd.Series, stage_team_sets: Dict[str, Set[str]]) -> str:
    result_correct = int(row.get("correct", 0)) == 1
    cls = "completed-correct" if result_correct else "completed-wrong"
    confidence = float(max(row["p_loss"], row["p_draw"], row["p_win"]))

    actual_key = "p_draw"
    if row["actual"] == "Loss":
        actual_key = "p_loss"
    elif row["actual"] == "Win":
        actual_key = "p_win"

    surprise = -np.log2(max(1e-9, float(row[actual_key])))

    pred_score = "-"
    actual_score = "-"
    score_l1 = "-"
    pred_score_is_draw = False
    if pd.notna(row.get("pred_score_1")) and pd.notna(row.get("pred_score_2")):
        pred_score = f"{int(row['pred_score_1'])}-{int(row['pred_score_2'])}"
        pred_score_is_draw = int(row["pred_score_1"]) == int(row["pred_score_2"])
    if pd.notna(row.get("actual_score_1")) and pd.notna(row.get("actual_score_2")):
        actual_score = f"{int(row['actual_score_1'])}-{int(row['actual_score_2'])}"
    if pd.notna(row.get("score_l1")):
        score_l1 = str(int(row["score_l1"]))

    stage = str(row.get("stage", ""))
    is_knockout_draw = (stage != "group") and (str(row.get("actual", "")) == "Draw")
    tiebreak_chip = "<span class=\"metric-chip warn\">Knockout draw: advancer inferred from next phase</span>" if is_knockout_draw else ""

    pred_adv = _predicted_advancer_with_tiebreak(row)
    actual_adv = _infer_actual_advancer(row, stage_team_sets) if stage != "group" else None

    result_chip = (
        "<span class=\"metric-chip good\">Result: Correct</span>"
        if result_correct
        else "<span class=\"metric-chip bad\">Result: Wrong</span>"
    )

    advancement_chip = ""
    bracket_adv_display = pred_adv
    if stage != "group":
        if actual_adv is None:
            advancement_chip = "<span class=\"metric-chip warn\">Advancement: Unresolved</span>"
        else:
            adv_correct = pred_adv == actual_adv
            advancement_chip = (
                "<span class=\"metric-chip good\">Advancement: Correct</span>"
                if adv_correct
                else "<span class=\"metric-chip bad\">Advancement: Wrong</span>"
            )
            bracket_adv_display = actual_adv

    pred_outcome_raw = str(row.get("predicted", ""))
    pred_outcome_label = (
        str(row.get("team_1")) if pred_outcome_raw == "Win"
        else str(row.get("team_2")) if pred_outcome_raw == "Loss"
        else "Draw"
    )

    outcome_score_disagree = (
        (pred_outcome_raw == "Draw" and not pred_score_is_draw)
        or (pred_outcome_raw in {"Win", "Loss"} and pred_score_is_draw)
    )
    disagree_chip = (
        "<span class=\"metric-chip warn\">Outcome vs score model disagree</span>"
        if outcome_score_disagree
        else ""
    )

    outcome_actual_label = str(row.get("actual", ""))
    if is_knockout_draw and actual_adv is not None:
        outcome_actual_label = f"Draw (adv: {actual_adv})"

    explanation = f"P(loss/draw/win): {row['p_loss']:.3f}/{row['p_draw']:.3f}/{row['p_win']:.3f}"

    return f"""
                <div class="match-card {cls}">
                    <div class="match-topline">
                        <div class="status-pill completed">Completed</div>
                        <div class="chip-row">
                            {result_chip}
                            {advancement_chip}
                            <span class="metric-chip">Confidence: {confidence:.1%}</span>
                            <span class="metric-chip">Surprise: {surprise:.2f} bits</span>
                            <span class="metric-chip">Score L1: {score_l1}</span>
                            {tiebreak_chip}
                            {disagree_chip}
                        </div>
                    </div>
                    <div class="match-teams">
                        <div class="match-team">{row['team_1']}</div>
                        <div class="match-score">Pred {pred_score} | Actual {actual_score}</div>
                        <div class="match-team">{row['team_2']}</div>
                    </div>
                    <div class="prob-row">
                        <span>Pred Outcome: {pred_outcome_label}</span>
                        <span>Actual Outcome: {outcome_actual_label}</span>
                        <span>P(L): {row['p_loss']:.3f}</span>
                        <span>P(D): {row['p_draw']:.3f}</span>
                        <span>P(W): {row['p_win']:.3f}</span>
                    </div>
                    <div class="match-footer">
                        <div>📅 {row['date']}</div>
                        <div>🏁 Predicted to advance: {pred_adv}</div>
                        <div>➡️ Bracket advances: {bracket_adv_display}</div>
                        <div>💡 {explanation}</div>
                    </div>
                </div>
    """


def _render_tournament_html(
    year: int,
    details_df: pd.DataFrame,
    metrics: dict,
    mode: str,
    nowcast_retrain: bool,
    nowcast_retrain_every: int,
) -> str:
    group_adv_text, group_actual_tables, group_pred_tables = _compute_group_advancement_accuracy(details_df)

    stage_team_sets: Dict[str, Set[str]] = {}
    for stage_key, _ in STAGE_ORDER:
        sdf = details_df[details_df["stage"] == stage_key]
        stage_team_sets[stage_key] = set(sdf["team_1"]).union(set(sdf["team_2"])) if not sdf.empty else set()

    phase_buttons = []
    phase_tabs = []

    if group_actual_tables:
        phase_buttons.append(
            f"<button class=\"tab-button active\" onclick=\"showTab('group-standings-{year}', this)\">Standings</button>"
        )

        standings_cards = ""
        for g in sorted(group_actual_tables.keys()):
            adf = group_actual_tables[g]
            pdf = group_pred_tables[g]

            pred_rank = {r["team"]: int(r["pos"]) for _, r in pdf.iterrows()}

            rows_html = ""
            for _, r in adf.iterrows():
                cls = ""
                if int(r["pos"]) <= 2:
                    cls = "qualified"
                elif int(r["pos"]) == 3:
                    cls = "third"
                else:
                    cls = "eliminated"

                rows_html += (
                    f"<tr class='{cls}'>"
                    f"<td>{int(r['pos'])}</td>"
                    f"<td>{r['team']}</td>"
                    f"<td>{int(r['pts'])}</td>"
                    f"<td>{int(r['gd'])}</td>"
                    f"<td>{int(r['gf'])}</td>"
                    f"<td>{pred_rank.get(r['team'], '-')}</td>"
                    "</tr>"
                )

            standings_cards += f"""
            <div class="group-standings">
                <h3>Group {g}</h3>
                <table>
                    <tr><th>Pos</th><th>Team</th><th>Pts</th><th>GD</th><th>GF</th><th>Pred Pos</th></tr>
                    {rows_html}
                </table>
            </div>
            """

        phase_tabs.append(
            f"""
        <div id="group-standings-{year}" class="tab-content active">
            <div class="phase-analysis">
                <div class="phase-analysis-title">Group Standings Analysis</div>
                <div class="phase-analysis-grid">
                    <div class="phase-metric"><span class="phase-metric-label">Teams Moving On Accuracy</span><span class="phase-metric-value">{group_adv_text}</span></div>
                    <div class="phase-metric"><span class="phase-metric-label">Rule</span><span class="phase-metric-value">Top 2 inferred qualifiers per group</span></div>
                </div>
            </div>
            <div class="standings-grid">{standings_cards}</div>
        </div>
        """
        )

    for i, (phase_key, phase_label) in enumerate(STAGE_ORDER):
        phase_df = details_df[details_df["stage"] == phase_key].copy()
        if phase_df.empty:
            continue

        tab_id = f"{phase_key}-{year}"
        active = "" if phase_buttons else "active"
        phase_buttons.append(
            f"<button class=\"tab-button {active}\" onclick=\"showTab('{tab_id}', this)\">{phase_label}</button>"
        )

        result_text, moving_on_text, score_text = _phase_metrics(
            phase_df,
            phase_key,
            group_advancement_text=group_adv_text,
            stage_team_sets=stage_team_sets,
        )
        cards = "\n".join(
            _render_match_card(r, stage_team_sets=stage_team_sets)
            for _, r in phase_df.sort_values("date").iterrows()
        )

        phase_tabs.append(
            f"""
        <div id="{tab_id}" class="tab-content {active}">
            <div class="phase-analysis">
                <div class="phase-analysis-title">{phase_label} Analysis</div>
                <div class="phase-analysis-grid">
                    <div class="phase-metric"><span class="phase-metric-label">1) Result Accuracy</span><span class="phase-metric-value">{result_text}</span></div>
                    <div class="phase-metric"><span class="phase-metric-label">2) Teams Moving On Accuracy</span><span class="phase-metric-value">{moving_on_text}</span></div>
                    <div class="phase-metric"><span class="phase-metric-label">3) Score Closeness</span><span class="phase-metric-value">{score_text}</span></div>
                </div>
            </div>
            <div class="phase-section">
                {cards}
            </div>
        </div>
        """
        )

    summary_text = (
        f"Accuracy {metrics['accuracy']:.1%} | Log Loss {metrics['log_loss']:.3f} | "
        f"Draw Recall {metrics['draw_recall']:.3f} | Score L1 {metrics['score_l1']:.2f}"
    )

    nowcast_text = "enabled" if nowcast_retrain else "disabled"
    nowcast_extra = f" (every {max(1, int(nowcast_retrain_every))} match)" if nowcast_retrain else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FIFA World Cup {year} - Complete Predictions</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: linear-gradient(135deg, #5f7ae6 0%, #5f4bb1 100%); min-height: 100vh; padding: 20px; color: #1f2937; }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        .header {{ text-align: center; color: white; margin-bottom: 24px; padding: 24px; background: rgba(255,255,255,0.15); backdrop-filter: blur(12px); border-radius: 16px; border: 1px solid rgba(255,255,255,0.3); }}
        .header h1 {{ font-size: 2.2em; margin-bottom: 8px; }}
        .header .subtitle {{ opacity: 0.95; }}
        .tab-nav {{ display: flex; gap: 10px; flex-wrap: wrap; justify-content: center; margin-bottom: 20px; }}
        .tab-button {{ background: rgba(255,255,255,0.2); color: white; border: 2px solid rgba(255,255,255,0.3); padding: 10px 16px; border-radius: 10px; cursor: pointer; font-weight: 600; }}
        .tab-button.active {{ background: white; color: #5f7ae6; }}
        .tab-content {{ display: none; }}
        .tab-content.active {{ display: block; }}
        .phase-analysis {{ background: #fff; border-radius: 12px; padding: 14px; margin-bottom: 14px; box-shadow: 0 6px 18px rgba(0,0,0,0.16); }}
        .phase-analysis-title {{ font-size: 1.1em; font-weight: 700; margin-bottom: 10px; color: #0f172a; }}
        .phase-analysis-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }}
        .phase-metric {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px; }}
        .phase-metric-label {{ display: block; font-size: 0.76em; font-weight: 700; color: #64748b; text-transform: uppercase; }}
        .phase-metric-value {{ font-size: 0.96em; font-weight: 600; color: #0f172a; }}
        .phase-section {{ display: grid; gap: 12px; }}
        .standings-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }}
        .group-standings {{ background:#fff; border-radius:12px; padding:12px; box-shadow: 0 6px 16px rgba(0,0,0,0.14); }}
        .group-standings h3 {{ margin-bottom:8px; color:#334155; }}
        .group-standings table {{ width:100%; border-collapse: collapse; }}
        .group-standings th, .group-standings td {{ border:1px solid #e2e8f0; padding:6px 8px; font-size:0.86em; text-align:left; }}
        .group-standings th {{ background:#eff6ff; color:#1e3a8a; }}
        .group-standings tr.qualified td {{ background:#dcfce7; }}
        .group-standings tr.third td {{ background:#fef3c7; }}
        .group-standings tr.eliminated td {{ background:#fee2e2; }}
        .match-card {{ background: #fff; border-radius: 12px; padding: 12px; box-shadow: 0 6px 16px rgba(0,0,0,0.14); border-left: 4px solid #64748b; }}
        .match-card.completed-correct {{ border-left-color: #16a34a; }}
        .match-card.completed-wrong {{ border-left-color: #dc2626; }}
        .match-topline {{ display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }}
        .status-pill {{ font-size: 0.76em; font-weight: 700; border-radius: 999px; padding: 4px 10px; text-transform: uppercase; background: #dcfce7; color: #166534; }}
        .chip-row {{ display: flex; gap: 6px; flex-wrap: wrap; }}
        .metric-chip {{ font-size: 0.74em; font-weight: 700; border-radius: 8px; padding: 4px 8px; background: #e2e8f0; color: #1e293b; }}
        .metric-chip.good {{ background: #dcfce7; color: #166534; }}
        .metric-chip.bad {{ background: #fee2e2; color: #991b1b; }}
        .metric-chip.warn {{ background: #fef3c7; color: #92400e; }}
        .match-teams {{ display: grid; grid-template-columns: 1fr auto 1fr; gap: 8px; align-items: center; margin-bottom: 8px; }}
        .match-team {{ font-weight: 700; }}
        .match-score {{ font-size: 0.9em; font-weight: 700; color: #1d4ed8; }}
        .prob-row {{ display: flex; gap: 10px; font-size: 0.85em; color: #334155; margin-bottom: 8px; }}
        .match-footer {{ display: flex; gap: 14px; flex-wrap: wrap; border-top: 1px solid #e2e8f0; padding-top: 8px; font-size: 0.82em; color: #475569; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>FIFA World Cup {year}</h1>
            <div class="subtitle">Complete Historical Predictions</div>
            <div class="subtitle">Mode: {mode} | Nowcasting: {nowcast_text}{nowcast_extra}</div>
            <div class="subtitle" style="margin-top:8px;">{summary_text}</div>
            <div class="subtitle" style="margin-top:8px;">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
        </div>

        <div class="tab-nav">
            {''.join(phase_buttons)}
        </div>

        {''.join(phase_tabs)}
    </div>

    <script>
        function showTab(tabId, buttonEl) {{
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-button').forEach(b => b.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            if (buttonEl) buttonEl.classList.add('active');
        }}
    </script>
</body>
</html>
"""


def _render_index(index_rows: List[Tuple[int, Path, dict]]) -> str:
    rows = ""
    for year, html_path, m in sorted(index_rows, key=lambda x: x[0]):
        rows += (
            "<tr>"
            f"<td>{year}</td>"
            f"<td><a href=\"{html_path.name}\">{html_path.name}</a></td>"
            f"<td>{m['accuracy']:.3f}</td>"
            f"<td>{m['log_loss']:.3f}</td>"
            f"<td>{m['draw_recall']:.3f}</td>"
            f"<td>{m['score_l1']:.3f}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Historical Complete Predictions Index</title>
  <style>
    body {{ margin:0; padding:24px; font-family: Cambria, Georgia, serif; background:#f7f9fc; color:#10253d; }}
    .card {{ max-width:1000px; margin:0 auto; background:#fff; border:1px solid #d7dfec; border-radius:12px; padding:16px; }}
    table {{ width:100%; border-collapse:collapse; }}
    th, td {{ border:1px solid #d7dfec; padding:8px; text-align:left; }}
    th {{ background:#eef3fb; }}
    a {{ color:#0b63a5; text-decoration:none; }}
    a:hover {{ text-decoration:underline; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Historical Complete Predictions Index</h1>
    <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <table>
      <tr><th>Year</th><th>Dashboard</th><th>Accuracy</th><th>Log Loss</th><th>Draw Recall</th><th>Score L1</th></tr>
      {rows}
    </table>
  </div>
</body>
</html>
"""


def main() -> None:
    args = parse_args()

    bronze_files = sorted(Path("data/bronze").glob("match_results/wc_historical_results_*.parquet"))
    if not bronze_files:
        raise FileNotFoundError("No historical WC results found in data/bronze/match_results")

    team_file = Path(args.team_features_file)
    if not team_file.exists():
        raise FileNotFoundError(f"Team features file not found: {team_file}")

    matches_df = pd.read_parquet(bronze_files[-1])
    prepared = _prepare_matches(matches_df, group_only=False)

    teams_df = pd.read_parquet(team_file)
    cohesion_lookup = _build_cohesion_lookup(teams_df)
    goal_stats_lookup = _build_goal_stats_lookup(teams_df)

    available_years = sorted(int(y) for y in prepared["year"].unique())
    selected_years = args.years if args.years else available_years
    selected_years = [y for y in selected_years if y in available_years]

    if args.mode == "rolling":
        selected_years = [y for y in selected_years if y > min(available_years)]

    if not selected_years:
        raise ValueError(f"No valid years selected. Available: {available_years}")

    print("=" * 90)
    print("GENERATE HISTORICAL COMPLETE PREDICTION DASHBOARDS")
    print("=" * 90)
    print(f"Mode: {args.mode}")
    print(f"Years: {selected_years}")
    print(f"Nowcast retrain: {args.nowcast_retrain} (every {max(1, int(args.nowcast_retrain_every))} match)")

    index_rows: List[Tuple[int, Path, dict]] = []

    for year in selected_years:
        print(f"\n--- Building dashboard for {year} ---")
        metrics, details_df = _evaluate_year(
            prepared,
            cohesion_lookup,
            goal_stats_lookup,
            test_year=year,
            mode=args.mode,
            use_fold_safe_cohesion=False,
            nowcast_retrain=args.nowcast_retrain,
            nowcast_retrain_every=max(1, int(args.nowcast_retrain_every)),
        )

        html = _render_tournament_html(
            year=year,
            details_df=details_df,
            metrics=metrics,
            mode=args.mode,
            nowcast_retrain=args.nowcast_retrain,
            nowcast_retrain_every=max(1, int(args.nowcast_retrain_every)),
        )

        out_path = Path(f"{args.output_prefix}{year}_complete_predictions.html")
        out_path.write_text(html, encoding="utf-8")

        print(
            f"{year}: accuracy={metrics['accuracy']:.3f}, log_loss={metrics['log_loss']:.3f}, "
            f"draw_recall={metrics['draw_recall']:.3f}, score_l1={metrics['score_l1']:.3f}"
        )
        print(f"  HTML: {out_path}")

        index_rows.append((year, out_path, metrics))

    index_html = _render_index(index_rows)
    index_path = Path(args.index_output)
    index_path.write_text(index_html, encoding="utf-8")

    print("\n" + "=" * 90)
    print("COMPLETE PREDICTION DASHBOARDS GENERATED")
    print("=" * 90)
    print(f"Index: {index_path}")


if __name__ == "__main__":
    main()
