# Feature Engineering Documentation

## Overview
Complete transformation pipeline from raw data (Bronze) to ML-ready features (Gold) for FIFA World Cup 2026 match outcome predictions.

## Data Architecture: Medallion Pattern

### 📦 Bronze Layer (Raw Data)
Location: `data/bronze/`

Raw, unprocessed data from all sources:
- **FIFA Rankings**: Official rankings and points for 48 teams
- **World Bank**: GDP per capita and population for economic context
- **Team Form**: Recent 10-match performance (wins, losses, draws)
- **Squad Values**: Transfermarkt market valuations (€12M-€1.85B range)
- **International Matches**: 3,768 matches from 2018-2026
- **League Matches**: 1,752 matches from top 5 European leagues
- **Venues**: 16 WC2026 stadiums with altitude, climate, capacity

**Total**: ~5,680 raw records

---

### 🥈 Silver Layer (Cleaned & Normalized)
Location: `data/silver/`

#### 1. Team Features (`team_features.py`)
**Purpose**: Unified team-level attributes combining all bronze sources

**Transformations**:
- ✅ Team name normalization (UK constituent nations: `GBR_ENG`, `GBR_SCO`)
- ✅ Multi-source merge (FIFA + World Bank + Form + Squad values)
- ✅ Log transformations for skewed variables:
  - `log_gdp_per_capita = log(GDP + 1)`
  - `log_population = log(Population + 1)`
  - `log_squad_value = log(Squad Value + 1)`
- ✅ Derived features:
  - **Goal differential**: `goal_diff = goals_for - goals_against`
  - **Attack/Defense strength**: Normalized scoring rates
  - **Points per game**: `(wins × 3 + draws) / matches_played`
  - **Composite strength**: Weighted average of FIFA rank (30%), win % (25%), squad value (25%), PPG (20%)
  - **Economic power index**: `log_gdp × log_population`
  - **Team tier classification**: Tier 1-4 based on composite strength

**Output**: 48 teams × 32 features

**Key Insights**:
- Top strength: Argentina (0.596), Germany (0.576), Morocco (0.560)
- Win % correlates strongly with points per game (0.959) and FIFA ranking (0.562)
- GDP per capita has almost no correlation with win % (0.0003)

---

#### 2. ELO Ratings (`match_history.py`)
**Purpose**: Calculate dynamic strength ratings based on match outcomes

**Algorithm**:
```python
K-factor = 32  # Rating adjustment magnitude
Initial ELO = 1500
Home advantage = +100 ELO points

Expected score = 1 / (1 + 10^((opponent_elo - team_elo - home_adv) / 400))
New ELO = Old ELO + K × (actual_result - expected_result)
```

**Process**:
1. Initialize all teams at 1500 ELO
2. Sort 3,768 matches chronologically (2018-2026)
3. Update ratings after each match based on result
4. Store final current ratings + full history

**Output**: 
- 207 teams with ELO ratings
- 3,768 match records with before/after ELO values

**Top 10 ELO Ratings**:
1. Argentina: 1822.84
2. Spain: 1807.63
3. Morocco: 1777.22
4. France: 1762.94
5. Senegal: 1751.62
6. Algeria: 1747.10
7. Portugal: 1738.08
8. Brazil: 1737.94
9. Japan: 1736.87
10. Colombia: 1722.62

---

#### 3. Head-to-Head Records (`match_history.py`)
**Purpose**: Historical performance between team pairs

**Metrics**:
- Matches played
- Wins/draws/losses for each team
- Total goals scored
- Win percentage
- Last meeting date

**Output**: 1,773 team pair records (25.8% of all WC2026 possible matchups have history)

---

### 🥇 Gold Layer (ML-Ready Features)
Location: `data/gold/`

#### Match Features (`match_features.py`)
**Purpose**: Complete feature vectors for every possible match scenario

**Generation Process**:
1. **All Match Pairs**: Generate 1,128 combinations (48 teams choose 2)
2. **Add Team Features**: Merge attributes for both teams (suffix `_team1`, `_team2`)
3. **Add H2H**: Include historical records between teams
4. **Engineer Match Features**: 11 derived features
5. **Venue Scenarios**: Duplicate for each of 16 venues (1,128 × 16 = 18,048)
6. **Select Key Features**: 46 most important features

**Match-Level Derived Features**:
```python
# Strength differences
elo_diff = team1_elo - team2_elo
fifa_rank_diff = team1_rank - team2_rank
strength_diff = team1_composite - team2_composite

# Ratio features
squad_value_ratio = team1_value / (team2_value + 1)

# Form differences
win_pct_diff = team1_win_pct - team2_win_pct
goal_diff_diff = team1_goal_diff - team2_goal_diff

# Attack vs Defense matchups
team1_attack_vs_team2_defense = team1_attack - team2_defense
team2_attack_vs_team1_defense = team2_attack - team1_defense

# Economic context
economic_diff = team1_economic_power - team2_economic_power

# Experience
experience_diff = team1_matches_played - team2_matches_played
```

**Venue-Specific Adjustments**:
```python
# Home advantage
if venue_country == team_country:
    home_advantage = 1.0  # Boost by +100 ELO
else:
    home_advantage = 0.0

# Altitude penalty (affects stamina)
if altitude > 2000m:
    altitude_penalty = 0.15  # 15% penalty
elif altitude > 1500m:
    altitude_penalty = 0.10
elif altitude > 1000m:
    altitude_penalty = 0.05
else:
    altitude_penalty = 0.0

# Adjusted win probability
adjusted_elo = elo_diff + (home_advantage × 100)
team1_win_prob = 1 / (1 + 10^((-adjusted_elo) / 400))
```

**Output**: 18,048 match-venue combinations × 46 features

**Feature Categories**:
- **Identifiers** (5): Team names, venue location
- **ELO features** (6): Ratings, differences, win probabilities
- **FIFA rankings** (5): Ranks, points, differences
- **Strength metrics** (6): Composite scores, squad values
- **Form indicators** (4): Win %, points per game
- **Attack/Defense** (6): Offensive/defensive ratings, matchups
- **Head-to-head** (5): Historical records
- **Venue factors** (5): Altitude, home advantage
- **Economic** (3): GDP differences

---

## Key Statistics

### Match Competitiveness Distribution
- **Very Close** (45-55% win prob): 6,254 matches (34.7%)
- **Competitive** (35-65% win prob): 8,182 matches (45.3%)
- **Moderate** (20-80% win prob): 3,481 matches (19.3%)
- **Mismatch** (<20% or >80% win prob): 131 matches (0.7%)

### Venue Impact
- **High-altitude matches** (>1500m): 2,256 (12.5%) - Azteca, Akron
- **Home advantage**: 752 matches (4.2%) - USA, Mexico, Canada teams

### Data Quality
- ✅ **100% team coverage**: All 48 WC2026 qualified teams
- ✅ **ELO ratings**: 207 teams (includes all 48 WC2026 teams)
- ✅ **H2H history**: 25.8% of match pairs have historical data
- ⚠️ **Missing values**: 108,288 nulls (mostly in H2H columns for teams without history)

---

## Feature Importance Hypotheses

Based on domain knowledge and correlation analysis:

### High Importance (Expected):
1. **ELO difference** - Proven rating system for chess/sports
2. **Adjusted win probability** - Incorporates ELO + home + altitude
3. **Composite strength** - Multi-factor team quality metric
4. **Squad value ratio** - Team talent differential
5. **Recent form (win %)** - Current momentum

### Moderate Importance:
6. **FIFA ranking difference** - Official but slower to update
7. **Attack vs Defense matchups** - Tactical advantage
8. **Head-to-head records** - Historical rivalry (when available)
9. **Home advantage** - Crowd support, familiarity
10. **Points per game** - Consistent performance indicator

### Low Importance (Likely):
11. **Economic factors** (GDP, population) - No direct correlation with win %
12. **Experience difference** (matches played) - Sample size already large
13. **Altitude penalty** - Only affects 2 venues significantly

---

## Usage

### Run Full Pipeline
```bash
# 1. Bronze → Silver: Team features
python transformations/team_features.py

# 2. Bronze → Silver: Match history (ELO, H2H)
python transformations/match_history.py

# 3. Silver → Gold: Match features
python transformations/match_features.py
```

### Load Gold Layer for Modeling
```python
import pandas as pd

# Load ML-ready data
matches = pd.read_parquet('data/gold/match_features_20260605_211728.parquet')

# Example: Get all Brazil matches at high altitude
brazil_high_alt = matches[
    ((matches['team_1'] == 'Brazil') | (matches['team_2'] == 'Brazil')) &
    (matches['altitude_meters'] > 1500)
]

# Feature matrix
X = matches[[
    'elo_diff', 'adjusted_elo_diff', 'strength_diff', 
    'squad_value_ratio', 'win_pct_diff', 'team1_attack_vs_team2_defense',
    'altitude_penalty', 'team1_home_advantage'
]]

# Target variable (for training - need actual match results)
# y = actual_winner (1 = team1, 0 = team2, 0.5 = draw)
```

---

## File Manifest

```
transformations/
├── team_features.py          # Bronze → Silver: Team-level features
├── match_history.py          # Bronze → Silver: ELO + H2H
└── match_features.py         # Silver → Gold: Match-level features

data/
├── bronze/                   # Raw data (7 sources)
├── silver/
│   ├── teams/               # Team features (48 teams × 32 cols)
│   └── matches/             # ELO ratings, H2H records
└── gold/
    └── match_features_*.parquet  # 18,048 matches × 46 features

scripts/
├── view_data.py            # Browse bronze layer
└── run_pipeline.py         # End-to-end bronze→silver→gold pipeline run
```

---

## Known Limitations

1. **Missing H2H Data**: 74.2% of match pairs have no historical meetings
   - Solution: Model treats missing H2H as neutral (all zeros)
   - ELO ratings provide alternative historical performance metric

2. **League Data Not Integrated**: 1,752 league matches available but not used
   - Could enhance player-level analysis
   - Current focus is international team performance

3. **Venue Assignments Unknown**: Tournament draw not yet determined
   - Solution: Generate predictions for all 16 venues
   - Will filter to actual venues once draw is announced

4. **No Injury/Suspension Data**: Player availability affects outcomes
   - Requires live data feed during tournament
   - Squad value provides proxy for squad depth

5. **Weather Not Modeled**: Temperature, humidity, precipitation matter
   - Venue climate zones provide seasonal averages
   - Live weather integration needed for final predictions

---

**Pipeline Version**: 1.0
