"""
Evaluate WC2026 group-stage predictions against actual completed matches.

Input:
- data/raw/wc2026_group_stage_actual_results.csv

Outputs:
- Console metrics summary
- docs/WC2026_Group_Stage_Actual_Evaluation_20260627.md
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from math import exp, sqrt

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix

# Add project root for direct script execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.wc2026_predictions import WC2026PredictionService

ACTUALS_CSV = Path("data/raw/wc2026_group_stage_actual_results.csv")
REPORT_MD = Path("docs/WC2026_Group_Stage_Actual_Evaluation_20260627.md")

TEAM_NAME_MAP = {
    "Korea Republic": "South Korea",
    "South Korea": "South Korea",
    "Czechia": "Czech Republic",
    "Czech Republic": "Czech Republic",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "USA": "United States",
    "Curaçao": "Curacao",
}

N_EFFECTIVE = 50.0
K_SD = 1.0
MIN_DRAW_PROB = 0.18
WC_AVG_GF = 1.335


def load_team_goal_stats() -> dict[str, dict[str, float]]:
    silver_dir = Path("data/silver/teams")
    files = sorted(silver_dir.glob("team_features_*.parquet"))
    if not files:
        return {}
    tf = pd.read_parquet(files[-1], columns=["team_name", "avg_goals_for", "avg_goals_against"])
    return {
        str(row["team_name"]): {
            "gf": float(row["avg_goals_for"]),
            "ga": float(row["avg_goals_against"]),
        }
        for _, row in tf.iterrows()
    }


def simulate_score(p1: float, pdraw: float, p2: float, team1: str, team2: str, team_goal_stats: dict[str, dict[str, float]]) -> tuple[int, int]:
    s1_stats = team_goal_stats.get(team1, {})
    s2_stats = team_goal_stats.get(team2, {})
    gf1 = float(s1_stats.get("gf", WC_AVG_GF))
    ga1 = float(s1_stats.get("ga", WC_AVG_GF))
    gf2 = float(s2_stats.get("gf", WC_AVG_GF))
    ga2 = float(s2_stats.get("ga", WC_AVG_GF))

    lam1_base = gf1 * (ga2 / WC_AVG_GF)
    lam2_base = gf2 * (ga1 / WC_AVG_GF)

    advantage = p1 - p2
    lam1 = lam1_base * exp(0.5 * advantage)
    lam2 = lam2_base * exp(-0.5 * advantage)

    try:
        se = sqrt((p1 * (1 - p1)) / N_EFFECTIVE + (p2 * (1 - p2)) / N_EFFECTIVE)
    except Exception:
        se = 1.0

    is_draw = (se > 0 and abs(p1 - p2) <= K_SD * se and pdraw >= MIN_DRAW_PROB)
    if is_draw:
        s = max(0, round((lam1 + lam2) / 2))
        return int(s), int(s)
    if p1 >= pdraw and p1 >= p2:
        s2 = max(0, round(lam2))
        s1 = max(s2 + 1, round(lam1))
        return int(s1), int(s2)
    s1 = max(0, round(lam1))
    s2 = max(s1 + 1, round(lam2))
    return int(s1), int(s2)


# Outcome encoding from team1 perspective: Loss=0, Draw=1, Win=2
def outcome_from_score(s1: int, s2: int) -> int:
    if s1 > s2:
        return 2
    if s1 < s2:
        return 0
    return 1


def normalize_team_name(name: str) -> str:
    return TEAM_NAME_MAP.get(name, name)


def one_hot(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    out = np.zeros((len(y), n_classes), dtype=float)
    out[np.arange(len(y)), y] = 1.0
    return out


def brier_multiclass(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_oh = one_hot(y_true, n_classes=y_prob.shape[1])
    return float(np.mean(np.sum((y_prob - y_oh) ** 2, axis=1)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WC2026 group-stage predictions against completed actuals.")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Explicit model path to evaluate. If omitted, selects latest non-ondemand v5 model by default.",
    )
    parser.add_argument(
        "--allow-ondemand-model",
        action="store_true",
        help="Allow auto-selecting an on-demand model if no non-ondemand model exists.",
    )
    args = parser.parse_args()

    if not ACTUALS_CSV.exists():
        raise FileNotFoundError(f"Actuals file not found: {ACTUALS_CSV}")

    df = pd.read_csv(ACTUALS_CSV)
    completed = df[
        (df["status"].astype(str).str.lower() == "completed")
        & (df["team1_score"].notna())
        & (df["team2_score"].notna())
    ].copy()

    if completed.empty:
        raise ValueError("No completed matches found in actuals file")

    latest_v5 = None
    selected_ondemand = False

    if args.model_path:
        latest_v5 = str(Path(args.model_path))
        selected_ondemand = "_ondemand_" in Path(latest_v5).name
    else:
        v5_models = sorted(Path("models/saved").glob("wc2026_predictor_v5_*.pkl"))
        if v5_models:
            non_ondemand = [p for p in v5_models if "_ondemand_" not in p.name]
            if non_ondemand:
                latest_v5 = str(non_ondemand[-1])
            elif args.allow_ondemand_model:
                latest_v5 = str(v5_models[-1])
                selected_ondemand = True

    if latest_v5 is None:
        raise FileNotFoundError(
            "No suitable v5 model found. Provide --model-path or add a non-ondemand model, "
            "or pass --allow-ondemand-model to evaluate on-demand models."
        )

    selected_ondemand = selected_ondemand or ("_ondemand_" in Path(latest_v5).name)

    service = WC2026PredictionService(model_path=latest_v5, use_v5=True)

    y_true = []
    y_pred = []
    y_prob = []

    y_pred_elo = []
    score_rows = []
    team_goal_stats = load_team_goal_stats()

    for _, row in completed.iterrows():
        t1_raw = str(row["team1"]).strip()
        t2_raw = str(row["team2"]).strip()
        t1 = normalize_team_name(t1_raw)
        t2 = normalize_team_name(t2_raw)

        s1 = int(row["team1_score"])
        s2 = int(row["team2_score"])
        truth = outcome_from_score(s1, s2)

        pred = service.predictor.predict_match(t1, t2, "group_stage", return_all=True)
        probs = pred["probabilities"]

        # Order: [loss, draw, win] from team1 perspective
        p = np.array([
            float(probs["team1_loss"]),
            float(probs["draw"]),
            float(probs["team1_win"]),
        ], dtype=float)
        p = np.clip(p, 1e-9, 1.0)
        p = p / p.sum()

        y_true.append(truth)
        y_prob.append(p)
        y_pred.append(int(np.argmax(p)))

        pred_s1, pred_s2 = simulate_score(
            float(probs["team1_win"]),
            float(probs["draw"]),
            float(probs["team1_loss"]),
            t1,
            t2,
            team_goal_stats,
        )
        score_rows.append({
            "group": str(row["group"]),
            "team1": t1,
            "team2": t2,
            "actual_s1": s1,
            "actual_s2": s2,
            "pred_s1": pred_s1,
            "pred_s2": pred_s2,
            "l1_error": abs(pred_s1 - s1) + abs(pred_s2 - s2),
            "gd_error": abs((pred_s1 - pred_s2) - (s1 - s2)),
            "exact_score": int(pred_s1 == s1 and pred_s2 == s2),
            "outcome_correct": int(int(np.argmax(p)) == truth),
        })

        elo_diff = float(service.predictor.get_team_elo(t1) - service.predictor.get_team_elo(t2))
        if abs(elo_diff) <= 25:
            elo_pick = 1
        elif elo_diff > 0:
            elo_pick = 2
        else:
            elo_pick = 0
        y_pred_elo.append(elo_pick)

    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)
    y_prob = np.array(y_prob, dtype=float)
    y_pred_elo = np.array(y_pred_elo, dtype=int)

    majority_class = int(pd.Series(y_true).value_counts().idxmax())
    y_pred_majority = np.full_like(y_true, fill_value=majority_class)

    acc_model = float(accuracy_score(y_true, y_pred))
    ll_model = float(log_loss(y_true, y_prob, labels=[0, 1, 2]))
    brier_model = brier_multiclass(y_true, y_prob)

    acc_elo = float(accuracy_score(y_true, y_pred_elo))
    acc_majority = float(accuracy_score(y_true, y_pred_majority))

    score_df = pd.DataFrame(score_rows)
    exact_score_rate = float(score_df["exact_score"].mean())
    l1_mae = float(score_df["l1_error"].mean())
    gd_mae = float(score_df["gd_error"].mean())
    one_goal_rate = float((score_df["l1_error"] <= 1).mean())
    worst_score_rows = score_df.sort_values(["l1_error", "gd_error"], ascending=[False, False]).head(10)

    draw_mask = y_true == 1
    draw_recall = float(np.mean(y_pred[draw_mask] == 1)) if np.any(draw_mask) else 0.0
    pred_draw_mask = y_pred == 1
    draw_precision = float(np.mean(y_true[pred_draw_mask] == 1)) if np.any(pred_draw_mask) else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    report_lines = [
        "# WC2026 Group Stage Actual Evaluation (as of 2026-06-27)",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model: {Path(latest_v5).name}",
        f"On-demand model selected: {selected_ondemand}",
        f"Completed matches evaluated: {len(y_true)}",
        "",
        "## Metrics",
        "",
        f"- Model accuracy: {acc_model:.3f}",
        f"- Model log loss: {ll_model:.3f}",
        f"- Model multiclass Brier: {brier_model:.3f}",
        f"- Elo baseline accuracy: {acc_elo:.3f}",
        f"- Majority baseline accuracy: {acc_majority:.3f}",
        f"- Draw recall: {draw_recall:.3f}",
        f"- Draw precision: {draw_precision:.3f}",
        "",
        "## Score Proximity",
        "",
        f"- Exact score accuracy: {exact_score_rate:.3f}",
        f"- Match score L1 MAE: {l1_mae:.3f}",
        f"- Goal-difference MAE: {gd_mae:.3f}",
        f"- Within 1-goal total error rate: {one_goal_rate:.3f}",
        "",
        "## Confusion Matrix (rows=actual [Loss,Draw,Win], cols=predicted [Loss,Draw,Win])",
        "",
        "```",
        np.array2string(cm),
        "```",
        "",
        "## Worst Score Misses (Top 10 by L1 Error)",
        "",
        "| Group | Match | Actual | Pred | Outcome Correct | L1 Error | GD Error |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for _, r in worst_score_rows.iterrows():
        report_lines.append(
            f"| {r['group']} | {r['team1']} vs {r['team2']} | {int(r['actual_s1'])}-{int(r['actual_s2'])} | {int(r['pred_s1'])}-{int(r['pred_s2'])} | {int(r['outcome_correct'])} | {int(r['l1_error'])} | {int(r['gd_error'])} |"
        )

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Completed matches evaluated: {len(y_true)}")
    print(f"Model used: {Path(latest_v5).name}")
    print(f"On-demand model selected: {selected_ondemand}")
    print(f"Model accuracy: {acc_model:.3f}")
    print(f"Model log loss: {ll_model:.3f}")
    print(f"Model multiclass Brier: {brier_model:.3f}")
    print(f"Elo baseline accuracy: {acc_elo:.3f}")
    print(f"Majority baseline accuracy: {acc_majority:.3f}")
    print(f"Draw recall: {draw_recall:.3f}")
    print(f"Draw precision: {draw_precision:.3f}")
    print(f"Exact score accuracy: {exact_score_rate:.3f}")
    print(f"Match score L1 MAE: {l1_mae:.3f}")
    print(f"Goal-difference MAE: {gd_mae:.3f}")
    print(f"Within 1-goal total error rate: {one_goal_rate:.3f}")
    print(f"Saved report: {REPORT_MD}")


if __name__ == "__main__":
    main()
