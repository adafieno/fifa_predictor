# World Cup Prediction Model Benchmarking Spec

Use this file as a Copilot-ready implementation brief for comparing your World Cup predictive model against market probabilities, Elo/FIFA baselines, and top academic probabilistic model families.

## 1. Objective

Evaluate whether the current World Cup simulation model adds predictive value beyond:

1. **Elo baseline**
2. **FIFA ranking / FIFA points baseline**
3. **Market-implied probabilities from bookmaker odds**
4. **Academic probabilistic models**, especially Elo + Poisson / bivariate Poisson / ordered-logit / SDR-Elo-history models
5. **Simple bracket heuristics**, such as picking the stronger-ranked or higher-seeded team

The comparison should be performed at three levels:

- **Match-level result prediction**: win / draw / loss
- **Knockout advancement prediction**: team 1 advances / team 2 advances
- **Tournament-progression prediction**: reaches Round of 32, Round of 16, quarterfinal, semifinal, final, champion

The purpose is not just to ask whether the model picked the right winner, but whether it assigned better probabilities than the baselines.

---

## 2. Current model results to benchmark

Current simulation results supplied by the project:

| Phase | Result accuracy | Teams moving on accuracy | Score closeness |
|---|---:|---:|---:|
| Group Stage | 65.3% over 72 matches | 93.8%, 30/32 teams | L1 MAE 1.97 goals; exact-score hit 6.9% |
| Round of 32 | 68.8% over 16 matches | 68.8%, 11/16 teams | L1 MAE 1.50 goals; exact-score hit 18.8% |
| Round of 16 | 62.5% over 8 matches | 62.5%, 5/8 teams | L1 MAE 2.75 goals; exact-score hit 0.0% |

Initial interpretation:

- Strong as a **tournament-progression model**, especially group-stage qualification.
- Good early knockout performance.
- Weaker as an exact-score model, which is normal for football forecasting.
- Needs benchmark comparison against Elo, FIFA, market, and academic probabilistic approaches.

---

## 3. Known benchmark context gathered from public sources

### 3.1 Robberechts & Davis: Elo / ordered logit / bivariate Poisson / bookmakers

Paper: **Forecasting the FIFA World Cup – Combining result- and goal-based team ability parameters** by Pieter Robberechts and Jesse Davis.

Relevant benchmark information:

- Compares result-based Elo ratings and goal-based offensive/defensive models.
- Uses ordered logit regression and bivariate Poisson models.
- Evaluates on FIFA World Cup games from 2002–2014 to forecast 2018.
- Publicly reported hard-pick accuracy values include approximately:
  - Elo ordered-logit model: **~59.38%**
  - Elo bivariate Poisson model: **~58.98%**
  - Bookmakers: **~52.40%**

Source:
https://lirias.kuleuven.be/server/api/core/bitstreams/7527e8cb-f047-4ef5-8395-89edd5ddc792/content

How to use this benchmark:

- Treat these as historical reference points, not direct apples-to-apples 2026 numbers.
- Your current group-stage result accuracy of **65.3%** is above these reported historical hard-pick references.
- However, market/bookmaker models should ideally be compared by **probability scoring metrics**, not only hard-pick accuracy.

---

### 3.2 Rezaei & Samadi 2026: Elo history + SDR + Poisson

Paper: **Predicting the 2026 FIFA World Cup with Sufficient Dimension Reduction of Elo Rating Histories** by Mina Rezaei and S. Yaser Samadi.

Relevant benchmark information:

- Designed for the 2026 FIFA World Cup, including the 48-team format and Round of 32.
- Uses recent Elo rating history, not only current Elo difference.
- Applies sufficient dimension reduction, including SIR and SAVE variants.
- Uses Poisson double-regression models to generate goal and outcome probabilities.
- Compares eleven models including logistic regression, standard Poisson regression, ARIMA, neural-network forecasts of Elo series, gradient boosting, ensemble models, and categorical SDR variants.
- Evaluates out of sample on 2018 and 2022 World Cups using Ranked Probability Score.
- Main conclusion: recent Elo history contains useful signal beyond current Elo difference.

Source:
https://arxiv.org/abs/2606.24171

How to use this benchmark:

- Implement a local approximation using your available Elo history:
  - current Elo difference
  - average Elo difference over prior N matches
  - recent Elo momentum
  - Elo volatility
  - one-month-ahead Elo projection if available
- Compare using RPS, log loss, Brier score, and accuracy.
- Do not compare only on hard-pick accuracy.

---

### 3.3 Zeileis et al. 2026 hybrid model / probabilistic simulation

Public model: **Football meets machine learning: Forecasting the 2026 FIFA World Cup**.

Relevant benchmark information:

- Uses probabilistic forecasts for the 2026 World Cup.
- Described as a hybrid model combining data, expert insights, and advanced statistical models.
- Produces tournament probabilities for teams.
- Useful as a benchmark family, even if full match-level probabilities are not easily available.

Source:
https://www.zeileis.org/news/fifa2026/

How to use this benchmark:

- Compare at the tournament-progression level if published probabilities are available:
  - champion probability
  - final probability
  - semifinal probability
  - quarterfinal probability
  - Round of 16 / Round of 32 probabilities
- If match-level probabilities are not available, use only as a qualitative reference.

---

### 3.4 FiveThirtyEight / SPI-style probabilistic models

FiveThirtyEight World Cup models have historically been probabilistic simulation systems, not simple hard-pick systems.

Relevant concepts:

- Team strength rating, such as SPI.
- Match probabilities for win/draw/loss.
- Tournament simulations based on match probabilities.
- Advancement probabilities for each stage.

Source for 2022 methodology:
https://fivethirtyeight.com/features/how-our-2022-world-cup-predictions-work/

Additional data reference:
https://www.kaggle.com/datasets/kutlukatalay/2022-fifa-world-cup-predictions

How to use this benchmark:

- If historical SPI match probabilities are available, compare your historical backtests to SPI probabilities using log loss, Brier score, and RPS.
- For 2026, FiveThirtyEight-style model should be treated as a model family unless exact current probabilities are available.

---

### 3.5 Probability scoring literature

Paper: **Evaluating probabilistic forecasts of football matches: The case against the Ranked Probability Score** by Edward Wheatcroft.

Relevant benchmark information:

- RPS is commonly used for football forecast evaluation, but the paper argues it may not be the best scoring rule.
- Log score / ignorance score may be preferable in some contexts.
- Brier score and log loss should be included alongside RPS.

Source:
https://arxiv.org/abs/1908.08980

Paper: **More on verification of probability forecasts for football outcomes** by Jean-Louis Foulley.

Relevant benchmark information:

- Discusses Brier, Ranked Probability, Logarithmic, and Zero-One scores.
- Emphasizes reliability and discrimination analysis, not just average scores.
- Useful for calibration curves and reliability diagnostics.

Source:
https://arxiv.org/abs/2106.14345

---

## 4. Required input data schema

Create one row per match.

Minimum schema:

```csv
match_id,phase,date,team1,team2,neutral_site,host_team,actual_team1_goals,actual_team2_goals,actual_result_90,actual_advancing_team,model_p_team1_win_90,model_p_draw_90,model_p_team2_win_90,model_p_team1_advance,model_p_team2_advance,model_pred_team1_goals,model_pred_team2_goals,elo_team1,elo_team2,fifa_rank_team1,fifa_rank_team2,fifa_points_team1,fifa_points_team2,market_odds_team1_win_90,market_odds_draw_90,market_odds_team2_win_90,market_odds_team1_advance,market_odds_team2_advance
```

Recommended additional features:

```csv
elo_diff,elo_momentum_diff,elo_volatility_diff,fifa_points_diff,fifa_rank_diff,squad_value_ratio,squad_value_diff,cohesion_diff,recent_form_diff,avg_goals_for_diff,avg_goals_against_diff,rest_days_diff,travel_distance_diff,confederation_team1,confederation_team2,is_same_confederation,stage_importance
```

Outcome encoding:

```text
actual_result_90:
  1 = team1 win in regulation / normal match time
  0 = draw
 -1 = team2 win in regulation / normal match time
```

For knockout matches:

```text
actual_advancing_team:
  team1 or team2, regardless of whether advancement occurred in 90 minutes, extra time, or penalties
```

Important distinction:

- Use **90-minute result probabilities** for win/draw/loss comparison against 1X2 markets.
- Use **advance probabilities** for knockout qualification comparison against “to qualify” markets.

---

## 5. Market probability conversion

Bookmaker odds need to be converted into implied probabilities and adjusted for the bookmaker margin.

For decimal odds:

```python
raw_probability = 1 / decimal_odds
normalized_probability = raw_probability / sum(raw_probabilities_for_market)
```

For American odds:

```python
if odds > 0:
    raw_probability = 100 / (odds + 100)
else:
    raw_probability = abs(odds) / (abs(odds) + 100)
```

Then normalize the raw probabilities across all outcomes in the same market.

For 1X2:

```python
p_team1 = raw_team1 / (raw_team1 + raw_draw + raw_team2)
p_draw  = raw_draw  / (raw_team1 + raw_draw + raw_team2)
p_team2 = raw_team2 / (raw_team1 + raw_draw + raw_team2)
```

For knockout advance / to qualify:

```python
p_team1_advance = raw_team1_advance / (raw_team1_advance + raw_team2_advance)
p_team2_advance = raw_team2_advance / (raw_team1_advance + raw_team2_advance)
```

Recommended market data rule:

- Prefer **closing odds**, not opening odds.
- Use the same bookmaker or odds aggregator consistently.
- Track timestamp/source for odds.

Optional stronger overround-removal methods:

- proportional normalization
- Shin method
- power method

For first implementation, proportional normalization is acceptable.

---

## 6. Baseline model definitions

### 6.1 Elo hard-pick baseline

For group-stage 1X2:

Simple version:

```python
if elo_diff > draw_threshold:
    prediction = "team1_win"
elif elo_diff < -draw_threshold:
    prediction = "team2_win"
else:
    prediction = "draw"
```

Tune `draw_threshold` only on training data.

For knockout advancement:

```python
prediction = "team1_advances" if elo_team1 > elo_team2 else "team2_advances"
```

### 6.2 Elo probability baseline

Use a multinomial/ordered-logit model trained on historical matches:

```text
P(team1 win), P(draw), P(team2 win) = f(elo_diff)
```

If implementing a simple version:

```python
p_team1_win_no_draw = 1 / (1 + 10 ** (-elo_diff / 400))
```

Then add a draw model:

```python
p_draw = draw_base * exp(-abs(elo_diff) / scale)
p_team1 = (1 - p_draw) * p_team1_win_no_draw
p_team2 = (1 - p_draw) * (1 - p_team1_win_no_draw)
```

Tune `draw_base` and `scale` on historical data.

### 6.3 FIFA ranking / points baseline

Hard-pick version:

```python
prediction = team with better FIFA rank or higher FIFA points
```

Probability version:

```text
P(team1 win/draw/team2 win) = f(fifa_points_diff)
```

Use logistic or ordered-logit regression on historical international matches.

### 6.4 Squad-value baseline

Hard-pick version:

```python
prediction = team with higher squad value
```

Probability version:

```text
P(team1 win/draw/team2 win) = f(log(squad_value_team1 / squad_value_team2))
```

### 6.5 Combined simple baseline

A strong non-ML baseline:

```text
P(result) = f(elo_diff + fifa_points_diff + log_squad_value_ratio)
```

This is the key baseline your model should beat.

---

## 7. Evaluation metrics

### 7.1 Accuracy

Hard-pick result accuracy:

```python
accuracy = correct_predictions / total_matches
```

Use for readability, but do not make it the primary probability metric.

### 7.2 Log loss / ignorance score

For 3-class outcomes:

```python
log_loss = -mean(log(probability_assigned_to_actual_outcome))
```

Lower is better.

Random 3-class reference:

```text
-log(1/3) = 1.0986
```

For 2-class knockout advancement:

```text
random log loss = -log(0.5) = 0.6931
```

### 7.3 Brier score

For 3-class outcomes:

```python
brier = mean(sum((p_k - y_k)^2 for k in classes))
```

Some implementations divide by number of classes; be explicit and consistent.

### 7.4 Ranked Probability Score

For ordered 3-class football outcomes:

Order classes as:

```text
team1_loss, draw, team1_win
```

or consistently:

```text
team1_win, draw, team2_win
```

RPS is common in football literature, but include log loss and Brier score too.

### 7.5 Calibration diagnostics

Generate:

- reliability curve
- expected calibration error
- probability bins for favorite probability
- observed win rate by predicted probability band

Example bins:

```text
0.00–0.10
0.10–0.20
...
0.90–1.00
```

### 7.6 Advancement metrics

For team-stage probabilities:

```text
Brier score for each team reaching each stage
Log loss for binary reach/not-reach if probabilities are available
Top-N stage accuracy, e.g., how many of 32 R32 teams predicted
```

---

## 8. Recommended output tables

### 8.1 Match-level benchmark table

| Phase | Model | Accuracy | Log loss ↓ | Brier ↓ | RPS ↓ |
|---|---|---:|---:|---:|---:|
| Group | Your model | 65.3% | TBD | TBD | TBD |
| Group | Elo probability baseline | TBD | TBD | TBD | TBD |
| Group | FIFA probability baseline | TBD | TBD | TBD | TBD |
| Group | Squad-value baseline | TBD | TBD | TBD | TBD |
| Group | Market-implied probabilities | TBD | TBD | TBD | TBD |
| Group | Combined simple baseline | TBD | TBD | TBD | TBD |

### 8.2 Knockout advancement table

| Phase | Model | Winner accuracy | Advance log loss ↓ | Advance Brier ↓ |
|---|---|---:|---:|---:|
| Round of 32 | Your model | 68.8% | TBD | TBD |
| Round of 32 | Elo baseline | TBD | TBD | TBD |
| Round of 32 | FIFA baseline | TBD | TBD | TBD |
| Round of 32 | Market to-qualify odds | TBD | TBD | TBD |
| Round of 16 | Your model | 62.5% | TBD | TBD |
| Round of 16 | Elo baseline | TBD | TBD | TBD |
| Round of 16 | FIFA baseline | TBD | TBD | TBD |
| Round of 16 | Market to-qualify odds | TBD | TBD | TBD |

### 8.3 Tournament-progression table

| Stage | Model | Teams correct | Advancement Brier ↓ |
|---|---|---:|---:|
| Group → R32 | Your model | 30/32 | TBD |
| Group → R32 | Elo simulation | TBD | TBD |
| Group → R32 | FIFA simulation | TBD | TBD |
| Group → R32 | Market/futures implied | TBD | TBD |

---

## 9. Suggested Python implementation structure

Create these files:

```text
benchmarking/
  __init__.py
  load_data.py
  odds_to_probabilities.py
  baselines.py
  metrics.py
  calibration.py
  compare_models.py
  reports.py
  README.md
```

### 9.1 `odds_to_probabilities.py`

Responsibilities:

- Convert decimal odds to raw probabilities.
- Convert American odds to raw probabilities.
- Normalize market probabilities.
- Handle 1X2 markets.
- Handle knockout advance markets.

### 9.2 `baselines.py`

Responsibilities:

- Elo hard-pick baseline.
- Elo probability baseline.
- FIFA hard-pick baseline.
- FIFA probability baseline.
- Squad-value baseline.
- Combined simple baseline.

### 9.3 `metrics.py`

Responsibilities:

- Accuracy.
- Log loss.
- Brier score.
- RPS.
- Advancement Brier.
- Exact-score hit.
- L1 score MAE.

### 9.4 `compare_models.py`

Responsibilities:

- Load your model outputs.
- Load actual results.
- Load market odds/probabilities.
- Generate side-by-side comparison tables.
- Export Markdown and CSV summaries.

### 9.5 `calibration.py`

Responsibilities:

- Reliability curves.
- ECE.
- Favorite probability bins.
- Calibration plots by phase.

---

## 10. Copilot task prompt

Paste this into Copilot or use as an issue description:

```text
Implement a World Cup prediction benchmarking module.

Inputs:
- A match-level CSV containing actual results, our model probabilities, predicted scores, Elo ratings, FIFA rankings/points, squad values, and optional bookmaker odds.
- 90-minute probabilities for group-stage and knockout 1X2 markets.
- advancement probabilities for knockout matches.

Required outputs:
1. Match-level benchmark table by phase comparing:
   - our model
   - Elo baseline
   - FIFA baseline
   - squad-value baseline
   - combined simple baseline
   - market-implied probabilities when odds are available

2. Metrics:
   - accuracy
   - log loss
   - Brier score
   - ranked probability score
   - score L1 MAE
   - exact-score hit rate
   - advancement accuracy
   - advancement Brier score

3. Odds conversion:
   - support decimal odds
   - support American odds
   - normalize bookmaker overround using proportional normalization

4. Baselines:
   - Elo hard-pick and probability baseline
   - FIFA hard-pick and probability baseline
   - squad-value hard-pick and probability baseline
   - combined baseline using Elo diff, FIFA points diff, and log squad-value ratio

5. Reports:
   - export benchmark_summary.md
   - export benchmark_summary.csv
   - export calibration_by_phase.csv
   - optionally save calibration plots

Important rules:
- Compare 90-minute result probabilities against 1X2 market odds.
- Compare knockout advancement probabilities against “to qualify” odds.
- Do not mix regulation result with advancement result.
- Use log loss and Brier score as primary probability metrics.
- Use accuracy as a secondary hard-pick metric.
- Use RPS for comparability with football forecasting literature, but do not rely on RPS alone.
```

---

## 11. Interpretation guide

### If your model beats Elo/FIFA on accuracy only

Conclusion:

```text
The model improves hard-pick bracket decisions but may not yet have superior probability calibration.
```

### If your model beats Elo/FIFA on log loss and Brier

Conclusion:

```text
The model adds real probability-quality value beyond standard team-strength baselines.
```

### If your model beats market accuracy but loses market log loss

Conclusion:

```text
The model is useful for hard-pick tournament brackets, but the market remains better calibrated.
```

### If your model beats market log loss and Brier

Conclusion:

```text
The model is outperforming the betting market on probability quality for the evaluated matches. This is a very strong result and should be checked carefully for data leakage and odds timing.
```

### If your model beats top academic-style Elo/Poisson baselines

Conclusion:

```text
The model is competitive with advanced academic probabilistic forecasting systems, especially if it also performs well on advancement probabilities.
```

---

## 12. Recommended final judgment wording

Use this only after benchmark calculations are complete:

```text
The model should be judged primarily as a tournament simulator rather than an exact-score predictor. Its current group-stage performance is strong, with 65.3% result accuracy and 30/32 advancing teams correctly identified. The next benchmark question is whether these results exceed Elo, FIFA, market-implied, and academic Elo/Poisson baselines on the same matches. If the model beats these baselines on log loss, Brier score, and advancement Brier, it can be considered a genuinely strong probabilistic World Cup forecasting system. If it only beats them on accuracy, it is still valuable as a bracket-pick model but not yet proven as a superior probability model.
```

---

## 13. Source list

1. Robberechts, Pieter & Davis, Jesse. **Forecasting the FIFA World Cup – Combining result- and goal-based team ability parameters**. KU Leuven.  
   https://lirias.kuleuven.be/server/api/core/bitstreams/7527e8cb-f047-4ef5-8395-89edd5ddc792/content

2. Rezaei, Mina & Samadi, S. Yaser. **Predicting the 2026 FIFA World Cup with Sufficient Dimension Reduction of Elo Rating Histories**. arXiv, 2026.  
   https://arxiv.org/abs/2606.24171

3. Zeileis et al. **Football meets machine learning: Forecasting the 2026 FIFA World Cup**. 2026.  
   https://www.zeileis.org/news/fifa2026/

4. FiveThirtyEight. **How Our 2022 World Cup Predictions Work**.  
   https://fivethirtyeight.com/features/how-our-2022-world-cup-predictions-work/

5. Wheatcroft, Edward. **Evaluating probabilistic forecasts of football matches: The case against the Ranked Probability Score**. arXiv, 2019.  
   https://arxiv.org/abs/1908.08980

6. Foulley, Jean-Louis. **More on verification of probability forecasts for football outcomes: score decompositions, reliability, and discrimination analyses**. arXiv, 2021.  
   https://arxiv.org/abs/2106.14345

7. Macrì Demartino, Roberto; Egidi, Leonardo; Torelli, Nicola. **Alternative ranking measures to predict international football results**. arXiv, 2024.  
   https://arxiv.org/abs/2405.10247
```
