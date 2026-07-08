# Benchmark Run Notes

Generated: 2026-07-07T22:17:57

## Coverage
- Match-level metrics for Group and Round of 32 (our model + Elo baselines)
- Knockout advancement metrics for Round of 32 (our model + Elo baseline)
- All-phase snapshot from report metrics

## Missing for full spec compliance in this run
- Market-implied benchmarks (odds columns not present)
- FIFA rank/points baselines (columns not present in these exports)
- Round of 16+ per-match benchmark table (only phase-level aggregate metrics available)

## Elo baseline parameters used
- draw_threshold=25.0
- draw_base=0.28
- draw_scale=220.0