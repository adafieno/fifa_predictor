# Model Improvement TODO

This file tracks implementation status for model-quality upgrades.

## P0 Data Reliability
- [x] Build tournament cutoff snapshots (2010, 2014, 2018, 2022) with pre-tournament-only data.
- [ ] Add provenance fields for all snapshot features (`source`, `observation_date`, `snapshot_cutoff`, `imputed_flag`, `confidence_score`).
- [ ] Add leakage gate that blocks runs when feature observation exceeds cutoff.
- [ ] Replace static cohesion with train-period cohesion for historical folds.
- [ ] Recompute historical form/goal features from pre-cutoff windows.
- [ ] Add historical FIFA ranking timeline ingestion (monthly snapshots).
- [ ] Add historical squad-value snapshots near each tournament start.
- [x] Enforce minimum coverage and max-imputation thresholds.

## P0 Backtest Correctness
- [ ] Freeze a canonical historical backtest config and version it.
- [ ] Keep both rolling and LOTO evaluation modes in CI.
- [ ] Ensure fold-safe generation for all dynamic features.
- [x] Emit run manifest with input paths + hashes + params.
- [ ] Add baseline pack (Elo-only, Elo+cohesion, production).
- [x] Emit data quality report before each run.
- [ ] Enforce deterministic seeds.
- [x] Prevent dashboard publish when leakage checks fail.

## P1 Feature Engineering
- [ ] Rebuild `strength_composite` and `team_tier` by year snapshot.
- [ ] Add squad continuity features.
- [ ] Add coach continuity features.
- [ ] Add uncertainty features (imputation and confidence counts).
- [ ] Add opponent-adjusted form.
- [ ] Add year-specific confederation priors.
- [ ] Add historical injury availability proxies.
- [ ] Prune unstable feature families.

## P1 Calibration and Probability Quality
- [ ] Optimize by log loss first.
- [ ] Add reliability curves by year and class.
- [ ] Compare Platt vs isotonic by fold.
- [ ] Add draw-specific calibration.
- [ ] Add ECE tracking.
- [ ] Add confidence-bucket diagnostics.
- [ ] Add calibration report artifact.
- [ ] Track class-probability drift by year.

## P1 Score Model
- [ ] Train score parameters on pre-cutoff data only.
- [ ] Compare Dixon-Coles vs Poisson variants under same folds.
- [ ] Add score objective suite (L1, exact-hit, GD MAE).
- [ ] Add phase-specific score calibration.
- [ ] Add score residual diagnostics by team/year.
- [ ] Tie score confidence to feature confidence.

## P2 Robustness and Operations
- [ ] Add automated ablation matrix runs.
- [ ] Add temporal stress tests and source-outage tests.
- [ ] Add subgroup diagnostics (confederation, draw-prone fixtures).
- [ ] Add CI historical health workflow.
- [ ] Add bronze data contracts with freshness checks.
- [ ] Add artifact retention and run-index metadata.

## Current In-Progress Items
- [x] Combined all-years historical dashboard generated at repo root.
- [x] Full historical-team coverage backfill file created.
- [x] Fold-safe cohesion mode added.
- [x] Snapshot builder script and validator integration.
- [x] Backtest wiring for per-year snapshot features.

## Implemented This Session
- [x] Added `scripts/build_historical_feature_snapshots.py`.
- [x] Added `scripts/validate_historical_feature_snapshots.py`.
- [x] Added `--snapshot-dir` support in `scripts/backtest_historical_world_cups.py`.
- [x] Added strict snapshot quality-gating flags in backtest (`--require-valid-snapshots`, threshold args).
- [x] Added reproducibility manifest output (`run_manifest.json`) to each backtest run.
- [x] Added one-command orchestrator `scripts/run_historical_quality_pipeline.py` (snapshot build + validate + baselines + comparison report).
- [x] Added international-match fallback priors in `scripts/build_historical_feature_snapshots.py` with optional full-history auto-fetch.
- [x] Added `--latest-per-year` validation mode to avoid stale snapshot files causing false failures.
- [x] Added root combined dashboard variants:
: `wc_historical_backtests_static.html`, `wc_historical_backtests_foldsafe.html`, `wc_historical_backtests_snapshots.html`.

## Current Blockers (From Validator)
- [x] 2010 snapshot imputation reduced via international fallback priors (latest run: 3.1%).
- [x] 2018 snapshot imputation now within threshold in latest-per-year run.
- [ ] Historical WC-only source still starts in 2010; strict reliability depends on international fallback unless additional pre-2010 WC-like sources are added.
