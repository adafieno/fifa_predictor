# FIFA World Cup 2026 Production Model

## 🏆 Model Overview

**Production Model**: Elo + Match Importance + Team Cohesion

Based on comprehensive testing of feature selection, cross-validation, modified Elo systems, and decomposition strategies, this is the optimal model for predicting 2026 World Cup matches.

### Performance Metrics

**Cross-Validation Results (Leave-One-Tournament-Out):**
- **Average Log Loss**: 0.955
- **Average Accuracy**: 56.8%
- **Improvement over standard Elo**: ~9.4%

**By Tournament:**
| Year | Log Loss | Accuracy |
|------|----------|----------|
| 2010 | 0.983 | 56.2% |
| 2014 | 0.879 | 62.5% |
| 2018 | 0.928 | 58.3% |
| 2022 | 1.032 | 50.0% |

### Why This Model Won

After extensive testing including:
- ✅ 54 numeric features with difference and ratio de-duplication
- ✅ Leave-one-tournament-out cross-validation
- ✅ Modified Elo with importance weighting, time decay, reversion
- ✅ Elo decomposition (offensive/defensive, feature-enriched, multi-dimensional)

**Key Finding**: Simple Elo with match importance weighting + cohesion as ML feature outperforms all complex alternatives.

## 📊 Model Architecture

### Features (2)
1. **elo_diff**: Difference in Elo ratings between teams
2. **team_cohesion_score_diff**: Difference in team cohesion scores

### Elo Rating System

**Parameters:**
- Initial Rating: 1500
- Base K-Factor: 32
- Match Importance Weights:
  - Group stage: 1.25×
  - Round of 16: 1.5×
  - Quarter-final: 1.75×
  - Semi-final: 2.0×
  - Third place: 1.5×
  - Final: 2.5×

**Update Formula:**
```
new_rating = old_rating + (K × importance_weight) × (actual - expected)
```

### ML Model

**Algorithm**: Calibrated Logistic Regression
- Multi-class classifier (Loss=0, Draw=1, Win=2)
- Sigmoid calibration with 5-fold CV
- StandardScaler for feature normalization

## 🎯 Top Teams (Post-2022)

| Rank | Team | Elo Rating |
|------|------|------------|
| 1 | Netherlands | 1626.6 |
| 2 | Argentina | 1596.6 |
| 3 | Brazil | 1592.2 |
| 4 | Belgium | 1585.9 |
| 5 | Uruguay | 1585.2 |
| 6 | Colombia | 1567.6 |
| 7 | Croatia | 1557.2 |
| 8 | Portugal | 1544.8 |
| 9 | Switzerland | 1544.0 |
| 10 | Mexico | 1543.5 |

## 💻 Usage

### Training and Saving Model

```python
from models.production_model import WC2026Predictor

# Train model
predictor = WC2026Predictor()
predictor.train()
predictor.print_model_summary()

# Save model
model_path = predictor.save_model(version='v1')
```

### Loading and Making Predictions

```python
from models.production_model import WC2026Predictor

# Load saved model
predictor = WC2026Predictor()
predictor.load_model('models/saved/wc2026_predictor_v1_20260606_142050.pkl')

# Predict single match
probs = predictor.predict_match('Brazil', 'Argentina', stage='group')
# Returns: [P(Brazil loses), P(draw), P(Brazil wins)]

# Get detailed prediction
pred = predictor.predict_match('Brazil', 'Argentina', stage='group', return_all=True)
# Returns dict with Elo ratings, cohesion scores, probabilities, predicted outcome
```

### Command-Line Interface

```bash
# Predict a match
python models/predict_cli.py predict Brazil Argentina --stage group

# Show rankings
python models/predict_cli.py rankings -n 20

# Show model info
python models/predict_cli.py info
```

### Full Tournament Simulation

```python
from models.wc2026_predictions import WC2026PredictionService

# Initialize service
service = WC2026PredictionService()

# Define groups
groups = {
    'A': ['United States', 'Germany', 'Japan', 'Morocco'],
    'B': ['Canada', 'Spain', 'Nigeria', 'South Korea'],
    # ... more groups
}

# Predict group stage
service.predict_group_stage(groups)

# Simulate standings (Monte Carlo)
standings = service.simulate_group_standings(groups, n_simulations=10000)

# Export predictions
service.export_predictions(output_dir='predictions')
```

## 🔬 Model Development Journey

### Phase 1: Initial Testing
- Started with 8 hand-picked features
- Discovered cohesion had SHAP importance but 0.000 ablation impact
- Models not beating 52.1% Elo baseline

### Phase 2: Comprehensive Feature Selection
- Tested all 54 numeric features
- Implemented difference and ratio de-duplication
- Best result: 1.015 log loss with population + FIFA + goals + caps
- **Problem**: Severe instability across tournaments

### Phase 3: Cross-Validation Analysis
- Leave-one-tournament-out CV revealed instability
- 0 features stable across diff-only vs diff+ratio strategies
- 2014 identified as anomaly (27.1% upsets, features hurt performance)
- Ensemble averaging underperformed best individual model

### Phase 4: Modified Elo Systems
- Tested 16 configurations: importance, reversion, time decay, home advantage, cohesion
- **Winner**: Elo + Match Importance + Cohesion (1.043 log loss)
- Time decay and combining all mods hurt performance

### Phase 5: Elo Decomposition
- Tested offensive/defensive Elo (separate attack/defense ratings)
- Tested feature-enriched Elo (cohesion/value modify expectations)
- Tested multi-dimensional Elo (overall + attack + defense + form)
- **Result**: All decompositions worse than simple Elo
- **Conclusion**: Don't decompose Elo, augment it!

### Final Model
✅ **Simple Elo with importance weighting + cohesion as ML feature**

## 📈 Key Insights

1. **Simpler is Better**: Complex Elo decompositions underperformed simple Elo difference
2. **Match Context Matters**: Weighting by stage (knockout > group) improves predictions
3. **Team Cohesion Signal**: Consistently provides +1.0% improvement
4. **Small Sample Challenges**: 48 matches/tournament → high variance in feature selection
5. **Tournament Dynamics Vary**: 2014 was anomaly (more upsets, fewer draws)
6. **Feature Redundancy**: Adding correlated features hurts more than helps

## 🚀 Production Deployment

### Files
- **`production_model.py`**: Main model class, training, prediction
- **`wc2026_predictions.py`**: Tournament simulation service
- **`predict_cli.py`**: Command-line interface
- **`models/saved/`**: Saved model artifacts

### Model Artifacts
Each saved model includes:
- Trained logistic regression classifier
- Feature scaler
- Current Elo ratings for all teams
- Match importance weights
- Metadata (training date, CV scores, parameters)

### Next Steps for 2026 World Cup

1. **Update Team Features**: Refresh cohesion scores with latest squad data
2. **Elo Updates**: Incorporate 2023-2026 international matches
3. **Group Draw**: Once official draw is completed, update group definitions
4. **Real-Time Updates**: After each match, update Elo and retrain for remaining matches
5. **Ensemble Strategy**: Combine with external models if needed

## 📊 Example Predictions

### Brazil vs Argentina (Group Stage)
- **Elo**: 1592.2 vs 1596.6
- **Cohesion**: 0.750 vs 0.950
- **Probabilities**:
  - Brazil win: 32.8%
  - Draw: 19.8%
  - Argentina win: 47.4%

### France vs England (Quarter-Final)
- **Elo**: 1539.4 vs 1540.6
- **Cohesion**: 0.650 vs 0.850
- **Probabilities**:
  - France win: 33.2%
  - Draw: 20.1%
  - England win: 46.8%
- **Advancement Probability** (incl. ET/penalties):
  - France: 40.8%
  - England: 59.2%

## 🔍 Model Limitations

1. **Small Training Set**: Only 192 group stage matches (2010-2022)
2. **Cohesion Stability**: Team cohesion can change rapidly with roster changes
3. **Host Advantage**: Model doesn't explicitly account for home field (2026 hosts: USA, Canada, Mexico)
4. **Squad Changes**: Elo doesn't account for injuries, retirements, new talent
5. **Tournament Format**: 2026 expands to 48 teams (vs 32 in training data)

## 📝 Recommendations

1. **Monitor Pre-Tournament**: Track international matches to update Elo
2. **Validate Cohesion**: Refresh cohesion scores as squads are announced
3. **Consider Host Boost**: Add small home advantage for USA/Canada/Mexico
4. **Ensemble Approach**: Combine with FIFA rankings, betting markets for robustness
5. **Real-Time Learning**: Update after each 2026 match for subsequent predictions

## 🏁 Conclusion

After rigorous testing of feature selection, cross-validation, Elo modifications, and decomposition strategies, the winning model is elegantly simple:

**Modified Elo (with match importance) + Team Cohesion**

This achieves 9.4% improvement over standard Elo while maintaining stability and interpretability—ideal for production deployment for 2026 World Cup predictions.
