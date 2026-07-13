# WC2026 Group Stage Actual Evaluation (as of 2026-06-27)

Generated: 2026-07-13 11:13:03
Model: wc2026_predictor_v5_20260606_210002.pkl
On-demand model selected: False
Completed matches evaluated: 72

## Metrics

- Model accuracy: 0.556
- Model log loss: 0.953
- Model multiclass Brier: 0.565
- Elo baseline accuracy: 0.625
- Majority baseline accuracy: 0.472
- Draw recall: 0.000
- Draw precision: 0.000

## Score Proximity

- Exact score accuracy: 0.097
- Match score L1 MAE: 2.028
- Goal-difference MAE: 1.472
- Within 1-goal total error rate: 0.333

## Confusion Matrix (rows=actual [Loss,Draw,Win], cols=predicted [Loss,Draw,Win])

```
[[17  0  1]
 [10  0 10]
 [11  0 23]]
```

## Worst Score Misses (Top 10 by L1 Error)

| Group | Match | Actual | Pred | Outcome Correct | L1 Error | GD Error |
|---|---|---:|---:|---:|---:|---:|
| F | Sweden vs Tunisia | 5-1 | 1-2 | 0 | 5 | 5 |
| K | Colombia vs Portugal | 0-0 | 2-3 | 0 | 5 | 1 |
| B | Qatar vs Switzerland | 1-1 | 0-4 | 0 | 4 | 4 |
| B | Canada vs Qatar | 6-0 | 2-0 | 1 | 4 | 4 |
| K | Portugal vs Uzbekistan | 5-0 | 2-1 | 1 | 4 | 4 |
| I | Senegal vs Iraq | 5-0 | 2-1 | 1 | 4 | 4 |
| H | Spain vs Cape Verde | 0-0 | 3-1 | 0 | 4 | 2 |
| L | England vs Croatia | 4-2 | 1-1 | 1 | 4 | 2 |
| K | DR Congo vs Uzbekistan | 3-1 | 0-0 | 0 | 4 | 2 |
| C | Morocco vs Haiti | 4-2 | 2-0 | 1 | 4 | 0 |