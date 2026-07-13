"""
Historical World Cup Backtest Runner

Evaluates generalization on prior World Cups and writes separate HTML reports
for each tournament plus an aggregate summary report.

Two backtest modes:
1. rolling: train on years < test_year (realistic forward-looking test)
2. loto: train on all years except test_year (leave-one-tournament-out)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from math import exp, sqrt
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, classification_report, confusion_matrix, log_loss
from sklearn.preprocessing import StandardScaler


OUTCOME_TO_NUM = {"Loss": 0, "Draw": 1, "Win": 2}
NUM_TO_OUTCOME = {0: "Loss", 1: "Draw", 2: "Win"}

STAGE_WEIGHTS = {
    "group": 1.25,
    "round_of_32": 1.40,
    "round_of_16": 1.50,
    "quarter_final": 1.75,
    "semi_final": 2.00,
    "third_place": 1.50,
    "final": 2.50,
}

# Score model constants (aligned with WC2026 generation logic)
WC_AVG_GF = 1.335
N_EFFECTIVE = 50.0
K_SD = 1.0
MIN_DRAW_PROB = 0.18

SNAPSHOT_REQUIRED_COLUMNS = [
    "team_name",
    "snapshot_year",
    "snapshot_cutoff_date",
    "imputed_flag",
    "data_confidence_score",
]


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_snapshot_file(path: Path, min_cov: float, max_imp: float) -> List[str]:
    errors: List[str] = []
    df = pd.read_parquet(path)

    for col in SNAPSHOT_REQUIRED_COLUMNS:
        if col not in df.columns:
            errors.append(f"{path.name}: missing required column {col}")

    if errors:
        return errors

    n_rows = len(df)
    n_unique = df["team_name"].nunique(dropna=True)
    coverage = (n_unique / n_rows) if n_rows else 1.0
    if coverage < min_cov:
        errors.append(f"{path.name}: low team coverage {coverage:.3f} < {min_cov:.3f}")

    imputed_pct = float(df["imputed_flag"].fillna(1).astype(float).mean()) if n_rows else 0.0
    if imputed_pct > max_imp:
        errors.append(f"{path.name}: imputed ratio {imputed_pct:.3f} > {max_imp:.3f}")

    if "max_observation_date" in df.columns:
        cutoff = pd.to_datetime(df["snapshot_cutoff_date"], errors="coerce")
        observed = pd.to_datetime(df["max_observation_date"], errors="coerce")
        bad = (observed.notna()) & (cutoff.notna()) & (observed > cutoff)
        if bad.any():
            errors.append(
                f"{path.name}: leakage check failed for {int(bad.sum())} rows "
                "(max_observation_date > snapshot_cutoff_date)"
            )

    conf = pd.to_numeric(df["data_confidence_score"], errors="coerce")
    if conf.isna().any():
        errors.append(f"{path.name}: data_confidence_score contains NaN")
    else:
        out_of_range = ((conf < 0.0) | (conf > 1.0)).sum()
        if out_of_range:
            errors.append(f"{path.name}: data_confidence_score out of [0,1] for {int(out_of_range)} rows")

    return errors


def _safe_stage_weight(stage: str) -> float:
    if not isinstance(stage, str):
        return 1.0
    return STAGE_WEIGHTS.get(stage, 1.0)


def _expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def _outcome_score(outcome_team1: str) -> Tuple[float, float]:
    if outcome_team1 == "Win":
        return 1.0, 0.0
    if outcome_team1 == "Loss":
        return 0.0, 1.0
    return 0.5, 0.5


def _update_elo(
    elo_ratings: Dict[str, float],
    team1: str,
    team2: str,
    outcome_team1: str,
    match_stage: str,
    base_k: float = 32.0,
    initial_rating: float = 1500.0,
) -> None:
    if team1 not in elo_ratings:
        elo_ratings[team1] = initial_rating
    if team2 not in elo_ratings:
        elo_ratings[team2] = initial_rating

    r1 = elo_ratings[team1]
    r2 = elo_ratings[team2]

    e1 = _expected_score(r1, r2)
    e2 = _expected_score(r2, r1)
    s1, s2 = _outcome_score(outcome_team1)

    k_factor = base_k * _safe_stage_weight(match_stage)
    elo_ratings[team1] = r1 + k_factor * (s1 - e1)
    elo_ratings[team2] = r2 + k_factor * (s2 - e2)


def _prepare_matches(matches_df: pd.DataFrame, group_only: bool) -> pd.DataFrame:
    df = matches_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    if group_only:
        df = df[df["match_stage"] == "group"].copy()
    df = df.sort_values(["year", "date"]).reset_index(drop=True)
    df["outcome_numeric"] = df["outcome_team1"].map(OUTCOME_TO_NUM)
    return df


def _build_cohesion_lookup(teams_df: pd.DataFrame) -> Dict[str, float]:
    if "team_name" not in teams_df.columns:
        return {}
    if "team_cohesion_score" not in teams_df.columns:
        return {}
    lookup = teams_df.set_index("team_name")["team_cohesion_score"].to_dict()
    return {k: float(v) if pd.notna(v) else 0.5 for k, v in lookup.items()}


def _build_fold_safe_cohesion_lookup(
    train_df: pd.DataFrame,
    fallback_lookup: Dict[str, float],
) -> Dict[str, float]:
    """
    Build cohesion scores from training-period-only match outcomes.

    This avoids using a static modern cohesion snapshot for historical folds.
    cohesion = clip(0.25 + 0.55*points_per_game_norm + 0.20*draw_rate, 0.20, 0.95)
    """
    teams = sorted(set(train_df["team_1"]).union(set(train_df["team_2"])))
    rows = []

    for team in teams:
        t1 = train_df[train_df["team_1"] == team]
        t2 = train_df[train_df["team_2"] == team]
        mp = len(t1) + len(t2)
        if mp == 0:
            continue

        wins = int((t1["outcome_team1"] == "Win").sum() + (t2["outcome_team1"] == "Loss").sum())
        draws = int((t1["outcome_team1"] == "Draw").sum() + (t2["outcome_team1"] == "Draw").sum())
        points = wins * 3 + draws
        ppg = points / mp
        draw_rate = draws / mp

        rows.append({"team_name": team, "ppg": float(ppg), "draw_rate": float(draw_rate)})

    if not rows:
        return fallback_lookup.copy()

    stats = pd.DataFrame(rows)
    ppg_min = float(stats["ppg"].min())
    ppg_max = float(stats["ppg"].max())
    denom = (ppg_max - ppg_min) if (ppg_max - ppg_min) > 1e-9 else 1.0
    stats["ppg_norm"] = (stats["ppg"] - ppg_min) / denom
    stats["cohesion"] = (0.25 + 0.55 * stats["ppg_norm"] + 0.20 * stats["draw_rate"]).clip(0.20, 0.95)

    fold_lookup = fallback_lookup.copy()
    for _, row in stats.iterrows():
        fold_lookup[row["team_name"]] = float(row["cohesion"])

    return fold_lookup


def _build_goal_stats_lookup(teams_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    required = {"team_name", "avg_goals_for", "avg_goals_against"}
    if not required.issubset(teams_df.columns):
        return {}

    out: Dict[str, Dict[str, float]] = {}
    for _, row in teams_df[["team_name", "avg_goals_for", "avg_goals_against"]].iterrows():
        out[row["team_name"]] = {
            "gf": float(row["avg_goals_for"]) if pd.notna(row["avg_goals_for"]) else WC_AVG_GF,
            "ga": float(row["avg_goals_against"]) if pd.notna(row["avg_goals_against"]) else WC_AVG_GF,
        }
    return out


def _simulate_scoreline(
    p1: float,
    pdraw: float,
    p2: float,
    team1: str,
    team2: str,
    goal_stats_lookup: Dict[str, Dict[str, float]],
) -> Tuple[int, int]:
    s1_stats = goal_stats_lookup.get(team1, {})
    s2_stats = goal_stats_lookup.get(team2, {})
    gf1 = s1_stats.get("gf", WC_AVG_GF)
    ga1 = s1_stats.get("ga", WC_AVG_GF)
    gf2 = s2_stats.get("gf", WC_AVG_GF)
    ga2 = s2_stats.get("ga", WC_AVG_GF)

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
        return s, s

    if p1 >= pdraw and p1 >= p2:
        s2 = max(0, round(lam2))
        s1 = max(s2 + 1, round(lam1))
        return s1, s2

    s1 = max(0, round(lam1))
    s2 = max(s1 + 1, round(lam2))
    return s1, s2


def _extract_train_features(
    train_df: pd.DataFrame,
    cohesion_lookup: Dict[str, float],
    initial_rating: float = 1500.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    elo_ratings: Dict[str, float] = {}
    feature_rows: List[List[float]] = []
    labels: List[int] = []

    for _, row in train_df.iterrows():
        team1 = row["team_1"]
        team2 = row["team_2"]

        r1 = elo_ratings.get(team1, initial_rating)
        r2 = elo_ratings.get(team2, initial_rating)
        elo_diff = r1 - r2

        c1 = cohesion_lookup.get(team1, 0.5)
        c2 = cohesion_lookup.get(team2, 0.5)
        cohesion_diff = c1 - c2

        feature_rows.append([elo_diff, cohesion_diff])
        labels.append(int(row["outcome_numeric"]))

        _update_elo(
            elo_ratings=elo_ratings,
            team1=team1,
            team2=team2,
            outcome_team1=row["outcome_team1"],
            match_stage=row.get("match_stage", "group"),
            initial_rating=initial_rating,
        )

    return np.array(feature_rows), np.array(labels), elo_ratings


def _evaluate_year(
    all_matches_df: pd.DataFrame,
    cohesion_lookup: Dict[str, float],
    goal_stats_lookup: Dict[str, Dict[str, float]],
    test_year: int,
    mode: str,
    use_fold_safe_cohesion: bool = False,
    nowcast_retrain: bool = False,
    nowcast_retrain_every: int = 1,
) -> Tuple[dict, pd.DataFrame]:
    if mode == "rolling":
        train_df = all_matches_df[all_matches_df["year"] < test_year].copy()
    else:
        train_df = all_matches_df[all_matches_df["year"] != test_year].copy()

    test_df = all_matches_df[all_matches_df["year"] == test_year].copy()

    if train_df.empty:
        raise ValueError(f"No training data available for year {test_year} in mode '{mode}'")
    if test_df.empty:
        raise ValueError(f"No test matches found for year {test_year}")

    fold_cohesion_lookup = (
        _build_fold_safe_cohesion_lookup(train_df, cohesion_lookup)
        if use_fold_safe_cohesion
        else cohesion_lookup
    )

    x_train, y_train, elo_state = _extract_train_features(train_df, fold_cohesion_lookup)

    def _fit_model(x_fit: np.ndarray, y_fit: np.ndarray) -> Tuple[StandardScaler, CalibratedClassifierCV]:
        scaler_fit = StandardScaler()
        x_scaled = scaler_fit.fit_transform(x_fit)

        base_model_fit = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        )
        model_fit = CalibratedClassifierCV(base_model_fit, method="sigmoid", cv=3)
        model_fit.fit(x_scaled, y_fit)
        return scaler_fit, model_fit

    scaler, model = _fit_model(x_train, y_train)
    online_x = x_train.copy()
    online_y = y_train.copy()
    observed_since_refit = 0

    rows = []
    proba_rows: List[np.ndarray] = []
    y_true: List[int] = []
    y_pred: List[int] = []
    score_l1_sum = 0.0
    score_exact_hits = 0
    score_count = 0

    for _, row in test_df.sort_values("date").iterrows():
        team1 = row["team_1"]
        team2 = row["team_2"]
        r1 = elo_state.get(team1, 1500.0)
        r2 = elo_state.get(team2, 1500.0)
        elo_diff = r1 - r2

        c1 = fold_cohesion_lookup.get(team1, 0.5)
        c2 = fold_cohesion_lookup.get(team2, 0.5)
        cohesion_diff = c1 - c2

        x_test = np.array([[elo_diff, cohesion_diff]])
        proba = model.predict_proba(scaler.transform(x_test))[0]
        pred = int(np.argmax(proba))
        actual = int(row["outcome_numeric"])

        proba_rows.append(proba)
        y_true.append(actual)
        y_pred.append(pred)

        rows.append(
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "stage": row.get("match_stage", "group"),
                "team_1": team1,
                "team_2": team2,
                "actual": NUM_TO_OUTCOME[actual],
                "predicted": NUM_TO_OUTCOME[pred],
                "p_loss": float(proba[0]),
                "p_draw": float(proba[1]),
                "p_win": float(proba[2]),
                "correct": int(pred == actual),
            }
        )

        # Scoreline diagnostics when actual score columns are available.
        actual_s1 = row.get("team_1_score")
        actual_s2 = row.get("team_2_score")
        if pd.notna(actual_s1) and pd.notna(actual_s2):
            pred_s1, pred_s2 = _simulate_scoreline(
                p1=float(proba[2]),
                pdraw=float(proba[1]),
                p2=float(proba[0]),
                team1=team1,
                team2=team2,
                goal_stats_lookup=goal_stats_lookup,
            )

            actual_s1 = int(actual_s1)
            actual_s2 = int(actual_s2)
            l1 = abs(pred_s1 - actual_s1) + abs(pred_s2 - actual_s2)

            rows[-1]["pred_score_1"] = pred_s1
            rows[-1]["pred_score_2"] = pred_s2
            rows[-1]["actual_score_1"] = actual_s1
            rows[-1]["actual_score_2"] = actual_s2
            rows[-1]["score_l1"] = l1

            score_l1_sum += float(l1)
            score_exact_hits += int(pred_s1 == actual_s1 and pred_s2 == actual_s2)
            score_count += 1

        # Online Elo update after observing the real result.
        _update_elo(
            elo_ratings=elo_state,
            team1=team1,
            team2=team2,
            outcome_team1=row["outcome_team1"],
            match_stage=row.get("match_stage", "group"),
        )

        # Online model nowcasting: expand training with observed match and refit.
        if nowcast_retrain:
            online_x = np.vstack([online_x, np.array([[elo_diff, cohesion_diff]])])
            online_y = np.append(online_y, actual)
            observed_since_refit += 1

            if observed_since_refit >= max(1, int(nowcast_retrain_every)):
                scaler, model = _fit_model(online_x, online_y)
                observed_since_refit = 0

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    y_proba_arr = np.array(proba_rows)

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        output_dict=True,
        zero_division=0,
    )

    brier_scores = []
    for class_idx in [0, 1, 2]:
        true_bin = (y_true_arr == class_idx).astype(int)
        brier_scores.append(brier_score_loss(true_bin, y_proba_arr[:, class_idx]))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1, 2])

    metrics = {
        "year": int(test_year),
        "mode": mode,
        "cohesion_mode": "fold_safe" if use_fold_safe_cohesion else "static",
        "nowcast_retrain": bool(nowcast_retrain),
        "nowcast_retrain_every": int(max(1, int(nowcast_retrain_every))),
        "n_matches": int(len(test_df)),
        "train_matches": int(len(train_df)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "log_loss": float(log_loss(y_true_arr, y_proba_arr, labels=[0, 1, 2])),
        "brier": float(np.mean(brier_scores)),
        "draw_recall": float(report.get("1", {}).get("recall", 0.0)),
        "draw_precision": float(report.get("1", {}).get("precision", 0.0)),
        "confusion_matrix": cm.tolist(),
        "score_l1": float(score_l1_sum / score_count) if score_count else np.nan,
        "score_exact": float(score_exact_hits / score_count) if score_count else np.nan,
        "score_count": int(score_count),
    }

    details_df = pd.DataFrame(rows)
    return metrics, details_df


def _render_year_html(metrics: dict, details_df: pd.DataFrame) -> str:
    score_l1_text = f"{metrics['score_l1']:.3f}" if pd.notna(metrics.get("score_l1")) else "N/A"
    score_exact_text = f"{metrics['score_exact']:.1%}" if pd.notna(metrics.get("score_exact")) else "N/A"
    score_count_text = str(metrics.get("score_count", 0))

    summary_rows = "".join(
        [
            f"<tr><td>Mode</td><td>{metrics['mode']}</td></tr>",
            f"<tr><td>Cohesion Mode</td><td>{metrics.get('cohesion_mode', 'static')}</td></tr>",
            f"<tr><td>Nowcast Model Update</td><td>{'enabled' if metrics.get('nowcast_retrain') else 'disabled'}"
            + (
                f" (every {int(metrics.get('nowcast_retrain_every', 1))} match)"
                if metrics.get('nowcast_retrain')
                else ""
            )
            + "</td></tr>",
            f"<tr><td>Train Matches</td><td>{metrics['train_matches']}</td></tr>",
            f"<tr><td>Test Matches</td><td>{metrics['n_matches']}</td></tr>",
            f"<tr><td>Accuracy</td><td>{metrics['accuracy']:.3f}</td></tr>",
            f"<tr><td>Log Loss</td><td>{metrics['log_loss']:.3f}</td></tr>",
            f"<tr><td>Brier</td><td>{metrics['brier']:.3f}</td></tr>",
            f"<tr><td>Draw Precision</td><td>{metrics['draw_precision']:.3f}</td></tr>",
            f"<tr><td>Draw Recall</td><td>{metrics['draw_recall']:.3f}</td></tr>",
            f"<tr><td>Score L1 MAE</td><td>{score_l1_text} goals</td></tr>",
            f"<tr><td>Exact Score Hit</td><td>{score_exact_text} ({score_count_text} matches)</td></tr>",
        ]
    )

    cm = metrics["confusion_matrix"]
    cm_html = ""
    labels = ["Loss", "Draw", "Win"]
    for r, row in enumerate(cm):
        cm_html += "<tr>" + "".join([f"<th>{labels[r]}</th>"] + [f"<td>{v}</td>" for v in row]) + "</tr>"

    matches_html = ""
    for _, row in details_df.iterrows():
        row_class = "ok" if row["correct"] else "bad"
        pred_score = "-"
        actual_score = "-"
        score_l1 = "-"
        if pd.notna(row.get("pred_score_1")) and pd.notna(row.get("pred_score_2")):
            pred_score = f"{int(row['pred_score_1'])}-{int(row['pred_score_2'])}"
        if pd.notna(row.get("actual_score_1")) and pd.notna(row.get("actual_score_2")):
            actual_score = f"{int(row['actual_score_1'])}-{int(row['actual_score_2'])}"
        if pd.notna(row.get("score_l1")):
            score_l1 = f"{float(row['score_l1']):.3f}"

        matches_html += (
            f"<tr class='{row_class}'>"
            f"<td>{row['date']}</td>"
            f"<td>{row['stage']}</td>"
            f"<td>{row['team_1']}</td>"
            f"<td>{row['team_2']}</td>"
            f"<td>{row['actual']}</td>"
            f"<td>{row['predicted']}</td>"
            f"<td>{row['p_loss']:.3f}</td>"
            f"<td>{row['p_draw']:.3f}</td>"
            f"<td>{row['p_win']:.3f}</td>"
            f"<td>{pred_score}</td>"
            f"<td>{actual_score}</td>"
            f"<td>{score_l1}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>WC Backtest {metrics['year']}</title>
  <style>
    :root {{
      --bg: #f7f5ee;
      --ink: #1d232f;
      --card: #fffdf6;
      --line: #d9d3c3;
      --good: #e8f7ec;
      --bad: #fdecec;
      --accent: #0c6c56;
    }}
    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      color: var(--ink);
      background: radial-gradient(circle at 10% 20%, #fff 0%, var(--bg) 55%);
      padding: 20px;
    }}
    h1 {{ margin: 0 0 4px 0; }}
    .sub {{ margin: 0 0 18px 0; color: #49566a; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
      margin-bottom: 16px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 12px;
      overflow-x: auto;
    }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border: 1px solid var(--line); padding: 6px 8px; font-size: 14px; text-align: left; }}
    th {{ background: #efe9d7; }}
    .ok {{ background: var(--good); }}
    .bad {{ background: var(--bad); }}
    .accent {{ color: var(--accent); font-weight: bold; }}
  </style>
</head>
<body>
  <h1>Historical Backtest: {metrics['year']}</h1>
  <p class=\"sub\">Generalization check using <span class=\"accent\">{metrics['mode']}</span> training split.</p>

  <div class=\"grid\">
    <div class=\"card\">
      <h3>Metrics</h3>
      <table>
        {summary_rows}
      </table>
    </div>
    <div class=\"card\">
      <h3>Confusion Matrix (Actual rows, Predicted cols)</h3>
      <table>
        <tr><th></th><th>Loss</th><th>Draw</th><th>Win</th></tr>
        {cm_html}
      </table>
    </div>
  </div>

  <div class=\"card\">
    <h3>Match-by-Match Predictions</h3>
    <table>
      <tr>
        <th>Date</th><th>Stage</th><th>Team 1</th><th>Team 2</th>
                <th>Actual</th><th>Predicted</th><th>P(Loss)</th><th>P(Draw)</th><th>P(Win)</th><th>Pred Score</th><th>Actual Score</th><th>Score L1</th>
      </tr>
      {matches_html}
    </table>
  </div>
</body>
</html>
"""


def _render_summary_html(summary_df: pd.DataFrame, mode: str) -> str:
    rows = ""
    for _, row in summary_df.sort_values("year").iterrows():
        rows += (
            "<tr>"
            f"<td>{int(row['year'])}</td>"
            f"<td>{int(row['train_matches'])}</td>"
            f"<td>{int(row['n_matches'])}</td>"
            f"<td>{row['accuracy']:.3f}</td>"
            f"<td>{row['log_loss']:.3f}</td>"
            f"<td>{row['brier']:.3f}</td>"
            f"<td>{row['draw_precision']:.3f}</td>"
            f"<td>{row['draw_recall']:.3f}</td>"
            f"<td>{row['score_l1']:.3f}</td>"
            f"<td>{row['score_exact']:.1%}</td>"
            "</tr>"
        )

    avg_accuracy = summary_df["accuracy"].mean()
    avg_log_loss = summary_df["log_loss"].mean()

    return f"""<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>Historical WC Backtest Summary</title>
  <style>
    body {{
      margin: 0;
      padding: 24px;
      font-family: Cambria, Georgia, serif;
      background: linear-gradient(120deg, #fef7e8 0%, #f3f8ff 100%);
      color: #13203a;
    }}
    .card {{
      max-width: 1100px;
      margin: 0 auto;
      background: #ffffff;
      border-radius: 12px;
      box-shadow: 0 12px 24px rgba(10, 30, 70, 0.12);
      padding: 18px;
      overflow-x: auto;
    }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border: 1px solid #dde3ef; padding: 8px; text-align: left; }}
    th {{ background: #edf2fb; }}
    .meta {{ color: #42516c; }}
    .kpi {{ font-size: 18px; font-weight: 600; }}
  </style>
</head>
<body>
  <div class=\"card\">
    <h1>Historical World Cup Generalization Summary</h1>
    <p class=\"meta\">Mode: {mode}</p>
    <p class=\"kpi\">Average Accuracy: {avg_accuracy:.3f} | Average Log Loss: {avg_log_loss:.3f}</p>
    <table>
      <tr>
        <th>Year</th><th>Train Matches</th><th>Test Matches</th><th>Accuracy</th>
                <th>Log Loss</th><th>Brier</th><th>Draw Precision</th><th>Draw Recall</th><th>Score L1 MAE</th><th>Exact Score Hit</th>
      </tr>
      {rows}
    </table>
  </div>
</body>
</html>
"""


def _render_combined_html(
    summary_df: pd.DataFrame,
    mode: str,
    year_results: Dict[int, Tuple[dict, pd.DataFrame]],
    team_file: Path,
    generated_at: str,
) -> str:
    cohesion_mode = summary_df["cohesion_mode"].iloc[0] if "cohesion_mode" in summary_df.columns else "static"
    nowcast_mode = (
        "online_retrain"
        if ("nowcast_retrain" in summary_df.columns and bool(summary_df["nowcast_retrain"].iloc[0]))
        else "fixed_model"
    )

    summary_rows = ""
    for _, row in summary_df.sort_values("year").iterrows():
        summary_rows += (
            "<tr>"
            f"<td>{int(row['year'])}</td>"
            f"<td>{int(row['train_matches'])}</td>"
            f"<td>{int(row['n_matches'])}</td>"
            f"<td>{row['accuracy']:.3f}</td>"
            f"<td>{row['log_loss']:.3f}</td>"
            f"<td>{row['brier']:.3f}</td>"
            f"<td>{row['draw_recall']:.3f}</td>"
            f"<td>{row['score_l1']:.3f}</td>"
            f"<td>{row['score_exact']:.1%}</td>"
            "</tr>"
        )

    year_tabs = ""
    year_panels = ""

    for year in sorted(year_results):
        metrics, details_df = year_results[year]
        tab_id = f"year-{year}"
        year_tabs += f"<button class='tab-btn' onclick=\"openTab('{tab_id}')\">{year}</button>"

        cm = metrics["confusion_matrix"]
        labels = ["Loss", "Draw", "Win"]
        cm_rows = ""
        for i, row in enumerate(cm):
            cm_rows += "<tr>" + f"<th>{labels[i]}</th>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"

        match_rows = ""
        for _, r in details_df.iterrows():
            pred_score = "-"
            actual_score = "-"
            score_l1 = "-"
            if pd.notna(r.get("pred_score_1")) and pd.notna(r.get("pred_score_2")):
                pred_score = f"{int(r['pred_score_1'])}-{int(r['pred_score_2'])}"
            if pd.notna(r.get("actual_score_1")) and pd.notna(r.get("actual_score_2")):
                actual_score = f"{int(r['actual_score_1'])}-{int(r['actual_score_2'])}"
            if pd.notna(r.get("score_l1")):
                score_l1 = f"{float(r['score_l1']):.3f}"
            row_class = "ok" if int(r.get("correct", 0)) == 1 else "bad"
            match_rows += (
                f"<tr class='{row_class}'>"
                f"<td>{r['date']}</td>"
                f"<td>{r['stage']}</td>"
                f"<td>{r['team_1']}</td>"
                f"<td>{r['team_2']}</td>"
                f"<td>{r['actual']}</td>"
                f"<td>{r['predicted']}</td>"
                f"<td>{r['p_loss']:.3f}</td>"
                f"<td>{r['p_draw']:.3f}</td>"
                f"<td>{r['p_win']:.3f}</td>"
                f"<td>{pred_score}</td>"
                f"<td>{actual_score}</td>"
                f"<td>{score_l1}</td>"
                "</tr>"
            )

        year_panels += f"""
                <section id=\"{tab_id}\" class=\"tab-panel\">
                    <div class=\"cards\">
                        <div class=\"card\">
                            <h3>{year} Metrics</h3>
                            <table>
                                <tr><td>Mode</td><td>{metrics['mode']}</td></tr>
                                <tr><td>Train Matches</td><td>{metrics['train_matches']}</td></tr>
                                <tr><td>Test Matches</td><td>{metrics['n_matches']}</td></tr>
                                <tr><td>Accuracy</td><td>{metrics['accuracy']:.3f}</td></tr>
                                <tr><td>Log Loss</td><td>{metrics['log_loss']:.3f}</td></tr>
                                <tr><td>Brier</td><td>{metrics['brier']:.3f}</td></tr>
                                <tr><td>Draw Recall</td><td>{metrics['draw_recall']:.3f}</td></tr>
                                <tr><td>Score L1 MAE</td><td>{metrics['score_l1']:.3f}</td></tr>
                                <tr><td>Exact Score Hit</td><td>{metrics['score_exact']:.1%}</td></tr>
                            </table>
                        </div>
                        <div class=\"card\">
                            <h3>Confusion Matrix</h3>
                            <table>
                                <tr><th></th><th>Loss</th><th>Draw</th><th>Win</th></tr>
                                {cm_rows}
                            </table>
                        </div>
                    </div>

                    <div class=\"card\">
                        <h3>{year} Match-by-Match</h3>
                        <table>
                            <tr>
                                <th>Date</th><th>Stage</th><th>Team 1</th><th>Team 2</th>
                                <th>Actual</th><th>Predicted</th><th>P(Loss)</th><th>P(Draw)</th><th>P(Win)</th>
                                <th>Pred Score</th><th>Actual Score</th><th>Score L1</th>
                            </tr>
                            {match_rows}
                        </table>
                    </div>
                </section>
                """

    return f"""<!DOCTYPE html>
<html lang=\"en\">
<head>
    <meta charset=\"UTF-8\" />
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
    <title>Historical World Cups - Combined Backtest</title>
    <style>
        :root {{
            --bg: #f6f8fb;
            --ink: #15233a;
            --line: #d7deea;
            --card: #ffffff;
            --ok: #e8f6ec;
            --bad: #fdecec;
            --accent: #0f6e8c;
        }}
        body {{
            margin: 0;
            background: radial-gradient(circle at 0% 0%, #fff 0%, var(--bg) 55%);
            color: var(--ink);
            font-family: Cambria, Georgia, serif;
            padding: 18px;
        }}
        h1 {{ margin: 0; }}
        .meta {{ color: #42516c; margin: 8px 0 14px 0; }}
        .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0 16px 0; }}
        .tab-btn {{ border: 1px solid var(--line); background: #fff; border-radius: 999px; padding: 8px 14px; cursor: pointer; }}
        .tab-btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
        .tab-panel {{ display: none; }}
        .tab-panel.active {{ display: block; }}
        .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; margin-bottom: 14px; }}
        .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px; overflow-x: auto; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ border: 1px solid var(--line); padding: 6px 8px; font-size: 13px; text-align: left; }}
        th {{ background: #edf3fb; }}
        .ok {{ background: var(--ok); }}
        .bad {{ background: var(--bad); }}
    </style>
</head>
<body>
    <h1>Historical World Cups - Combined Backtest Dashboard</h1>
    <div class=\"meta\">
        Mode: {mode} | Cohesion: {cohesion_mode} | Nowcast: {nowcast_mode} | Generated: {generated_at} | Team Features: {team_file.name}
    </div>

    <div class=\"tabs\">
        <button class=\"tab-btn active\" onclick=\"openTab('summary')\">Summary</button>
        {year_tabs}
    </div>

    <section id=\"summary\" class=\"tab-panel active\">
        <div class=\"card\">
            <h3>All Tournaments Summary</h3>
            <table>
                <tr>
                    <th>Year</th><th>Train Matches</th><th>Test Matches</th><th>Accuracy</th>
                    <th>Log Loss</th><th>Brier</th><th>Draw Recall</th><th>Score L1 MAE</th><th>Exact Score Hit</th>
                </tr>
                {summary_rows}
            </table>
        </div>
    </section>

    {year_panels}

    <script>
        function openTab(id) {{
            const panels = document.querySelectorAll('.tab-panel');
            const buttons = document.querySelectorAll('.tab-btn');
            panels.forEach(p => p.classList.remove('active'));
            buttons.forEach(b => b.classList.remove('active'));
            document.getElementById(id).classList.add('active');
            const btn = Array.from(buttons).find(x => x.getAttribute('onclick') && x.getAttribute('onclick').includes("'" + id + "'"));
            if (btn) btn.classList.add('active');
        }}
    </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest model generalization on historical World Cups with separate HTML outputs."
    )
    parser.add_argument(
        "--mode",
        choices=["rolling", "loto"],
        default="rolling",
        help="rolling=train on prior years only, loto=train on all years except test year",
    )
    parser.add_argument(
        "--years",
        nargs="*",
        type=int,
        default=None,
        help="Specific test years, e.g. --years 2014 2018 2022",
    )
    parser.add_argument(
        "--all-stages",
        action="store_true",
        help="Include knockout stages as well (default is group-stage only)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/historical_backtests",
        help="Directory for HTML/CSV artifacts",
    )
    parser.add_argument(
        "--team-features-file",
        default=None,
        help="Optional path to a specific team-features parquet file. If omitted, latest team_features_*.parquet is used.",
    )
    parser.add_argument(
        "--snapshot-dir",
        default=None,
        help="Optional directory containing team_features_snapshot_<year>_*.parquet files to use per test year.",
    )
    parser.add_argument(
        "--require-valid-snapshots",
        action="store_true",
        help="Fail run if selected per-year snapshot does not pass leakage/coverage validation.",
    )
    parser.add_argument(
        "--snapshot-min-team-coverage",
        type=float,
        default=0.98,
        help="Minimum team coverage threshold used when --require-valid-snapshots is enabled.",
    )
    parser.add_argument(
        "--snapshot-max-imputed-pct",
        type=float,
        default=0.30,
        help="Maximum imputed ratio threshold used when --require-valid-snapshots is enabled.",
    )
    parser.add_argument(
        "--fold-safe-cohesion",
        action="store_true",
        help="Use fold-safe cohesion computed from training-period-only match history for each test year.",
    )
    parser.add_argument(
        "--root-html-output",
        default="wc_historical_backtests.html",
        help="Root-level combined dashboard HTML output path.",
    )
    parser.add_argument(
        "--nowcast-retrain",
        action="store_true",
        help="Enable live tournament nowcasting by refitting the classifier during each test tournament using observed results.",
    )
    parser.add_argument(
        "--nowcast-retrain-every",
        type=int,
        default=1,
        help="Refit cadence for --nowcast-retrain, in observed matches (default: 1 = after every match).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    bronze_files = sorted(Path("data/bronze").glob("match_results/wc_historical_results_*.parquet"))
    if not bronze_files:
        raise FileNotFoundError("No historical WC results found in data/bronze/match_results")

    if args.team_features_file:
        team_file = Path(args.team_features_file)
        if not team_file.exists():
            raise FileNotFoundError(f"Specified team features file not found: {team_file}")
    else:
        team_files = sorted(Path("data/silver/teams").glob("team_features_*.parquet"))
        if not team_files:
            raise FileNotFoundError("No team features found in data/silver/teams")
        team_file = team_files[-1]

    matches_df = pd.read_parquet(bronze_files[-1])
    teams_df = pd.read_parquet(team_file)
    default_cohesion_lookup = _build_cohesion_lookup(teams_df)
    default_goal_stats_lookup = _build_goal_stats_lookup(teams_df)

    prepared = _prepare_matches(matches_df, group_only=(not args.all_stages))
    available_years = sorted(int(y) for y in prepared["year"].unique())

    selected_years = args.years if args.years else available_years
    selected_years = [y for y in selected_years if y in available_years]
    if not selected_years:
        raise ValueError(f"No valid test years selected. Available years: {available_years}")

    if args.mode == "rolling":
        selected_years = [y for y in selected_years if y > min(available_years)]
        if not selected_years:
            raise ValueError(
                "Rolling mode requires at least one year with prior data. "
                f"Available years: {available_years}"
            )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"run_{timestamp}_{args.mode}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("HISTORICAL WORLD CUP BACKTEST")
    print("=" * 90)
    print(f"Mode: {args.mode}")
    print(f"Stages: {'all' if args.all_stages else 'group only'}")
    print(f"Years: {selected_years}")
    print(f"Cohesion mode: {'fold_safe' if args.fold_safe_cohesion else 'static'}")
    print(
        "Nowcast model update: "
        + (
            f"enabled (every {max(1, int(args.nowcast_retrain_every))} match)"
            if args.nowcast_retrain
            else "disabled"
        )
    )
    print(f"Team features file: {team_file}")
    if args.snapshot_dir:
        print(f"Snapshot dir: {args.snapshot_dir}")
        print(f"Require valid snapshots: {args.require_valid_snapshots}")
        if args.require_valid_snapshots:
            print(
                "Snapshot thresholds: "
                f"coverage>={args.snapshot_min_team_coverage:.2f}, "
                f"imputed<={args.snapshot_max_imputed_pct:.2f}"
            )
    print(f"Output dir: {output_dir}")

    all_metrics: List[dict] = []
    year_results: Dict[int, Tuple[dict, pd.DataFrame]] = {}
    selected_snapshot_files: Dict[int, str] = {}

    for year in selected_years:
        print(f"\n--- Evaluating {year} ---")

        cohesion_lookup = default_cohesion_lookup
        goal_stats_lookup = default_goal_stats_lookup

        if args.snapshot_dir:
            snapshot_files = sorted(Path(args.snapshot_dir).glob(f"team_features_snapshot_{year}_*.parquet"))
            if snapshot_files:
                chosen_snapshot = snapshot_files[-1]
                selected_snapshot_files[year] = str(chosen_snapshot)

                if args.require_valid_snapshots:
                    snapshot_errors = _validate_snapshot_file(
                        chosen_snapshot,
                        min_cov=args.snapshot_min_team_coverage,
                        max_imp=args.snapshot_max_imputed_pct,
                    )
                    if snapshot_errors:
                        raise ValueError(
                            "Snapshot validation failed for "
                            f"{chosen_snapshot.name}: " + " | ".join(snapshot_errors)
                        )

                snap_df = pd.read_parquet(chosen_snapshot)
                cohesion_lookup = _build_cohesion_lookup(snap_df)
                goal_stats_lookup = _build_goal_stats_lookup(snap_df)
                print(f"  Using snapshot: {chosen_snapshot.name}")
            else:
                print(f"  ⚠ No snapshot found for {year}; falling back to base team features")

        metrics, details_df = _evaluate_year(
            prepared,
            cohesion_lookup,
            goal_stats_lookup,
            test_year=year,
            mode=args.mode,
            use_fold_safe_cohesion=args.fold_safe_cohesion,
            nowcast_retrain=args.nowcast_retrain,
            nowcast_retrain_every=args.nowcast_retrain_every,
        )
        all_metrics.append(metrics)
        year_results[year] = (metrics, details_df)

        year_html = _render_year_html(metrics, details_df)
        year_path = output_dir / f"wc_backtest_{year}.html"
        year_path.write_text(year_html, encoding="utf-8")

        details_path = output_dir / f"wc_backtest_{year}_matches.csv"
        details_df.to_csv(details_path, index=False)

        print(
            f"{year}: accuracy={metrics['accuracy']:.3f}, log_loss={metrics['log_loss']:.3f}, "
            f"draw_recall={metrics['draw_recall']:.3f}, "
            f"score_l1={metrics['score_l1']:.3f}, exact_score={metrics['score_exact']:.1%}"
        )
        print(f"  HTML: {year_path}")

    summary_df = pd.DataFrame(all_metrics).sort_values("year")
    summary_html = _render_summary_html(summary_df, mode=args.mode)
    summary_path = output_dir / "wc_backtest_summary.html"
    summary_path.write_text(summary_html, encoding="utf-8")

    summary_csv_path = output_dir / "wc_backtest_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    combined_html = _render_combined_html(
        summary_df=summary_df,
        mode=args.mode,
        year_results=year_results,
        team_file=team_file,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    combined_run_path = output_dir / "wc_backtest_all_tournaments.html"
    combined_run_path.write_text(combined_html, encoding="utf-8")

    root_combined_path = Path(args.root_html_output)
    root_combined_path.write_text(combined_html, encoding="utf-8")

    # Persist run manifest for reproducibility and git-traceable audits.
    manifest = {
        "created_at": datetime.now().isoformat(),
        "script": "scripts/backtest_historical_world_cups.py",
        "params": {
            "mode": args.mode,
            "years": selected_years,
            "all_stages": args.all_stages,
            "team_features_file": str(team_file),
            "snapshot_dir": args.snapshot_dir,
            "require_valid_snapshots": args.require_valid_snapshots,
            "snapshot_min_team_coverage": args.snapshot_min_team_coverage,
            "snapshot_max_imputed_pct": args.snapshot_max_imputed_pct,
            "fold_safe_cohesion": args.fold_safe_cohesion,
            "nowcast_retrain": args.nowcast_retrain,
            "nowcast_retrain_every": args.nowcast_retrain_every,
            "root_html_output": str(root_combined_path),
        },
        "inputs": {
            "historical_matches_file": str(bronze_files[-1]),
            "historical_matches_sha256": _sha256_file(bronze_files[-1]),
            "team_features_file": str(team_file),
            "team_features_sha256": _sha256_file(team_file),
            "selected_snapshot_files": selected_snapshot_files,
            "selected_snapshot_sha256": {
                str(year): _sha256_file(Path(path)) for year, path in selected_snapshot_files.items()
            },
        },
        "outputs": {
            "summary_html": str(summary_path),
            "summary_csv": str(summary_csv_path),
            "combined_html_run": str(combined_run_path),
            "combined_html_root": str(root_combined_path),
        },
    }

    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print("BACKTEST COMPLETE")
    print("=" * 90)
    print(f"Summary HTML: {summary_path}")
    print(f"Summary CSV:  {summary_csv_path}")
    print(f"Combined HTML (run): {combined_run_path}")
    print(f"Combined HTML (root): {root_combined_path}")
    print(f"Run manifest: {manifest_path}")


if __name__ == "__main__":
    main()
