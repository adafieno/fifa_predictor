# FIFA World Cup 2026 Predictor

A compact forecasting and simulation project for FIFA World Cup 2026. The repo now focuses on a small canonical doc set, runnable scripts under `scripts/`, and model code under `models/`.

## Model Purpose

The FIFA World Cup 2026 Predictor is a machine learning system designed to forecast match outcomes for international football tournaments. It combines **Elo-based team strength ratings** with **machine learning** to predict:

- **Match Results**: Probability of win/loss/draw for each match
- **Group Stage Outcomes**: Team standing predictions and qualification probabilities
- **Tournament Progression**: Knockout bracket simulation and champion probability distributions
- **Real-Time Adjustments**: On-demand retraining with completed match data during the tournament

The model is built for both **analysis** (understanding team dynamics) and **simulation** (Monte Carlo tournament outcomes).

## Goals & Objectives

### Primary Goals
1. **Accurate Match Prediction**: Achieve >55% accuracy on group-stage matches and calibrated probability estimates
2. **Robust Tournament Simulation**: Model group-stage chaos and knockout-stage elimination dynamics separately
3. **Live Tournament Forecasting**: Support real-time predictions as tournament progresses with newly completed matches
4. **Data-Driven Team Analytics**: Quantify the impact of team strength, cohesion, match importance, and tactical factors

### Design Philosophy
- **Simplicity Over Complexity**: Prefer interpretable models over black-box ensembles
- **Stability Across Tournaments**: Avoid overfitting to any single World Cup cycle
- **Feature Quality Over Quantity**: Carefully selected features that generalize across years
- **Explainability**: Use Elo ratings and SHAP analysis to understand prediction drivers

## Methodology Overview

### Core Prediction Model
The production model uses a **two-feature logistic regression classifier**:
- **Feature 1**: `elo_diff` — Difference in Elo ratings between teams
- **Feature 2**: `team_cohesion_score_diff` — Difference in team cohesion (squad harmony and stability)

This simplicity was discovered through extensive testing of 54 features across multiple decomposition and feature-engineering approaches. Complex alternatives (time-decayed Elo, offensive/defensive decomposition, multi-dimensional ratings) all underperformed.

### Elo Rating System
Teams are assigned dynamic Elo ratings that evolve from historical match results:
- **Base K-Factor**: 32 (gains/losses per match)
- **Match Importance Weighting**: Higher K multipliers (1.25–2.5×) for knockout stages to reflect higher stakes
- **Reversion**: Gradual pull toward the mean to account for tournament surprises
- **Update Rule**: `new_rating = old_rating + K × importance × (actual - expected)`

### Feature Engineering Pipeline
- **Data Sources**: 17+ connectors (FBRef, Transfermarkt, API-Football, World Bank, FIFA rankings, etc.)
- **Bronze Layer**: Raw ingestion from APIs and web sources
- **Silver Layer**: Temporal aggregations, rolling averages, per-90 normalization, quality adjustments
- **Gold Layer**: Match-ready datasets with aligned features and target labels

### Cross-Validation Strategy
- **Leave-One-Tournament-Out (LOTO)**: Each tournament (2010–2022) is held out as test set while others train
- **Rationale**: Reflects real-world scenario where new tournaments have different characteristics
- **Result**: Average log loss 0.955, accuracy 56.8% across all tournaments

### Modeling Approach
1. **Stage-Specific Analysis**: Recognize that group stage (draws possible, defensive tactics) and knockout stage (elimination, sudden-death) have different dynamics
2. **Calibration**: Use sigmoid calibration to ensure predicted probabilities reflect true outcome frequencies
3. **Simulation**: Monte Carlo tournament simulation for group advancement and knockout bracket progression
4. **Live Retraining**: Augment base model with newly completed matches during the tournament to improve forward predictions

### Key Findings
- **Simple Beats Complex**: Standard Elo + cohesion outperforms all decomposed or enriched variants
- **Tournament Variance**: Performance varies year-to-year (2022 was harder to predict than 2014)
- **Cohesion Signal**: Team cohesion consistently contributes ~1% accuracy improvement
- **Match Context**: Weighting predictions by match stage (group vs. knockout) is critical

## Repository Layout

```text
fifa_predictor/
  connectors/          Data connectors and ingestion helpers
  data/                Raw and processed data layers
  docs/                Canonical documentation only
  models/              Model code and saved artifacts
  scripts/             All runnable entrypoints
  tests/               Automated tests
  transformations/     Feature engineering pipeline
  README.md
  requirements.txt
```

## Quick Start

### Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Refresh feeds

```powershell
python scripts/fetch_wc2026_group_schedule_feed.py
python scripts/fetch_wc2026_group_results_feed.py
```

### Generate tournament predictions

```powershell
python scripts/generate_full_tournament_with_matches.py --current-phase round_of_32
```

### Backtest on prior World Cups (generalization check)

Run a historical backtest that writes separate HTML reports per tournament year plus a summary HTML:

```powershell
python scripts/backtest_historical_world_cups.py --mode rolling
```

Useful options:

```powershell
# Leave-one-tournament-out instead of prior-years-only
python scripts/backtest_historical_world_cups.py --mode loto

# Test specific years and include knockout stages
python scripts/backtest_historical_world_cups.py --mode rolling --years 2018 2022 --all-stages

# Live tournament nowcasting (online model refit during each tournament)
python scripts/backtest_historical_world_cups.py --mode loto --nowcast-retrain --nowcast-retrain-every 1

# WC2026-style complete dashboards for all tracked historical World Cups
python scripts/generate_historical_complete_predictions.py --mode loto --nowcast-retrain
```

Artifacts are written to `outputs/historical_backtests/run_<timestamp>_<mode>/`:
- `wc_backtest_<year>.html` (one file per year)
- `wc_backtest_<year>_matches.csv`
- `wc_backtest_summary.html`
- `wc_backtest_summary.csv`

### One-command historical quality pipeline

Builds snapshots, validates quality gates, runs baseline variants, and writes a comparison report:

```powershell
python scripts/run_historical_quality_pipeline.py --mode loto
```

International fallback priors are enabled by default and will auto-fetch full historical intl results when needed to improve pre-2010 coverage.

To disable that behavior:

```powershell
python scripts/run_historical_quality_pipeline.py --mode loto --no-auto-fetch-intl-history
```

Notes:
- Snapshot validation now uses latest snapshot per tournament year (`--latest-per-year`) to avoid stale-file false failures.
- Snapshot builder supports international fallback priors (`stats_source=intl_fallback`) when pre-cutoff WC matches are missing.

Outputs include:
- `comparison_summary.csv`
- `comparison_summary.json`
- `comparison_summary.html`
- `pipeline_manifest.json`

Group-phase display mode:

```powershell
python scripts/generate_full_tournament_with_matches.py --current-phase group --show-actual-group-scores-in-group-phase
```

## ESPN Actual Results (All Knockout Phases)

The knockout actual-results pipeline is fed from ESPN scoreboard JSON and is phase-aware.

### Refresh knockout artifacts

```powershell
python scripts/update_knockout_progression_from_espn.py
```

This updates:
- `data/raw/wc2026_knockout_bracket_feed.csv`
- `data/wc2026_knockout_progression.json`

### Phase mapping used in ingestion

The updater assigns phases directly from ESPN/FIFA knockout match numbers:

- `73-88` -> `round_of_32`
- `89-96` -> `round_of_16`
- `97-100` -> `quarter_finals`
- `101-102` -> `semi_finals`
- `103` -> `third_place`
- `104` -> `final`

If ESPN omits slot references for a phase (common for Round of 16 with concrete team names), progression extraction falls back to the canonical bracket mapping so downstream simulation still resolves all phases correctly.

During prediction generation, completed actuals are applied phase-by-phase from ESPN event IDs/status/winner fields, including `STATUS_FULL_TIME`, `STATUS_FINAL_AET`, and `STATUS_FINAL_PEN`.

## Canonical Documentation

Core docs:
- [docs/Production_Model_Documentation.md](docs/Production_Model_Documentation.md)
- [docs/WC2026_DataPipeline_Architecture.md](docs/WC2026_DataPipeline_Architecture.md)
- [docs/FeatureEngineering.md](docs/FeatureEngineering.md)
- [docs/WC2026_Silver_Layer_Features.md](docs/WC2026_Silver_Layer_Features.md)

## Core Scripts

### Prediction and simulation
- [scripts/generate_full_tournament_with_matches.py](scripts/generate_full_tournament_with_matches.py)
- [scripts/generate_full_tournament.py](scripts/generate_full_tournament.py)
- [scripts/generate_full_tournament_tabbed.py](scripts/generate_full_tournament_tabbed.py)
- [scripts/generate_wc2026_predictions.py](scripts/generate_wc2026_predictions.py)

### Training and retraining
- [scripts/train_v5_model.py](scripts/train_v5_model.py)
- [scripts/train_v4_model.py](scripts/train_v4_model.py)
- [scripts/retrain_with_qualifiers.py](scripts/retrain_with_qualifiers.py)
- [scripts/retrain_with_all_competitive.py](scripts/retrain_with_all_competitive.py)
- [scripts/retrain_on_demand_with_actuals.py](scripts/retrain_on_demand_with_actuals.py)

### Data and operations
- [scripts/run_pipeline.py](scripts/run_pipeline.py)
- [scripts/run_connectors.py](scripts/run_connectors.py)
- [scripts/update_goalkeeper_penalty_stats.py](scripts/update_goalkeeper_penalty_stats.py)
- [scripts/evaluate_wc2026_group_actuals.py](scripts/evaluate_wc2026_group_actuals.py)
- [scripts/backtest_historical_world_cups.py](scripts/backtest_historical_world_cups.py)

## Model CLI

```powershell
python models/predict_cli.py info
python models/predict_cli.py rankings -n 20
python models/predict_cli.py predict Brazil Germany --stage quarter_final
```

## Notes on Generated Artifacts

Generated runtime outputs should not be committed:
- virtual environments (`.venv/`)
- logs and temporary outputs
- run-specific HTML/CSV snapshots

The current `.gitignore` already excludes the common generated paths.

## API-Football Access Notes

This project uses API-Football through RapidAPI for live football data ingestion.

References:
- https://www.api-football.com/
- https://rapidapi.com/collection/football-soccer-apis

Practical notes:
- The repo currently uses the API-Football RapidAPI host configured in `.env` / `.env.example`.
- If you are on a free RapidAPI plan, request limits and availability are plan-dependent.
- Check the current provider terms before using API responses in production, especially if you intend to redistribute raw data or automate higher-volume polling.

## Maintenance

When you add or change a public-facing workflow, update the relevant canonical doc first and then link it from this README.

## License

MIT
