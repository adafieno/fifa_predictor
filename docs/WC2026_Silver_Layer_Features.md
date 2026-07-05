# WC2026 Silver Layer - Team Features Documentation

**Generated:** 2026-06-06  
**Total Features:** 72  
**Teams:** 48 (WC2026 qualified teams)

---

## Feature Categories

| Category | Features | Description |
|----------|----------|-------------|
| **FIFA Rankings** | 4 | Official FIFA world rankings and metadata |
| **Economic Data** | 2 | World Bank economic indicators |
| **Team Performance** | 9 | Recent match results and form |
| **Squad Valuation** | 3 | Market value of player squads |
| **League Quality** | 5 | Quality of leagues where players compete |
| **Player Roster** | 12 | Age, experience, injury risk from actual rosters |
| **Head Coach** | 8 | Coach experience and World Cup history |
| **Derived Features** | 18 | Engineered features and composites |
| **Home Advantage** | 9 | WC2026-specific host nation advantages |
| **Team Cohesion** | 2 | Dressing room harmony and chemistry risk |

---

## 1. FIFA Rankings (4 features)

| # | Feature | Type | Description | Source |
|---|---------|------|-------------|--------|
| 1 | `rank` | int | Current FIFA world ranking position (1-48) | FIFA |
| 2 | `team_name` | str | Official team name | FIFA |
| 3 | `fifa_points` | float | FIFA ranking points (1500-1900 scale) | FIFA |
| 4 | `as_of_date` | date | Ranking reference date | FIFA |

---

## 2. Economic Data (2 features)

| # | Feature | Type | Description | Source |
|---|---------|------|-------------|--------|
| 6 | `gdp_per_capita` | float | GDP per capita (USD) | World Bank |
| 7 | `population` | int | Country population | World Bank |

---

## 3. Team Performance - Recent Form (9 features)

| # | Feature | Type | Description | Source |
|---|---------|------|-------------|--------|
| 8 | `matches_played` | int | International matches in last 4 years | INTL Matches |
| 9 | `wins` | int | Total wins | INTL Matches |
| 10 | `draws` | int | Total draws | INTL Matches |
| 11 | `losses` | int | Total losses | INTL Matches |
| 12 | `goals_for` | int | Total goals scored | INTL Matches |
| 13 | `goals_against` | int | Total goals conceded | INTL Matches |
| 14 | `win_pct` | float | Win percentage (0.0-1.0) | INTL Matches |
| 15 | `avg_goals_for` | float | Average goals scored per match | INTL Matches |
| 16 | `avg_goals_against` | float | Average goals conceded per match | INTL Matches |

---

## 4. Squad Valuation (3 features)

| # | Feature | Type | Description | Source |
|---|---------|------|-------------|--------|
| 17 | `squad_value_millions_eur` | float | Total squad market value (€M) | Transfermarkt |
| 18 | `squad_category` | str | Value category (Elite/High/Medium/Emerging) | Derived |
| 19 | `squad_value_rank` | int | Ranking by squad value (1-48) | Derived |

---

## 5. League Quality (5 features)

| # | Feature | Type | Description | Source |
|---|---------|------|-------------|--------|
| 20 | `avg_league_quality` | float | Average UEFA coefficient of player leagues (3-10) | UEFA/FIFA |
| 21 | `league_diversity` | int | Number of different leagues represented | Wikipedia |
| 22 | `top5_leagues_proportion` | float | % of squad in top 5 leagues (0.0-1.0) | Wikipedia |
| 23 | `dominant_league` | str | Most represented league | Wikipedia |
| 24 | `league_quality_category` | str | Elite/Strong/Diverse/Developing | Derived |

---

## 6. Player Roster Metrics (12 features)

| # | Feature | Type | Description | Source |
|---|---------|------|-------------|--------|
| 25 | `injury_risk_score_mean` | float | Average injury risk score (0-100) | Wikipedia |
| 26 | `injury_risk_score_max` | float | Highest injury risk in squad | Wikipedia |
| 27 | `age_mean` | float | Average player age (years) | Wikipedia |
| 28 | `age_min` | int | Youngest player age | Wikipedia |
| 29 | `age_max` | int | Oldest player age | Wikipedia |
| 30 | `age_std` | float | Age standard deviation | Wikipedia |
| 31 | `international_caps_mean` | float | Average international appearances | Wikipedia |
| 32 | `international_caps_sum` | int | Total squad international caps | Wikipedia |
| 33 | `international_goals_sum` | int | Total squad international goals | Wikipedia |
| 34 | `squad_size` | int | Number of players in squad (23-26) | Wikipedia |
| 35 | `team_injury_risk_category` | str | Low/Medium/High/Very High | Derived |
| 36 | `age_profile` | str | Young/Balanced/Experienced/Aging | Derived |

---

## 7. Head Coach (8 features)

| # | Feature | Type | Description | Source |
|---|---------|------|-------------|--------|
| 37 | `head_coach` | str | Current head coach name | Wikipedia |
| 38 | `coach_wc_appearances` | int | World Cups coached (0-7) | Wikipedia |
| 39 | `coach_wc_best_result_numeric` | int | Best WC finish (1=Champion, 2=Runner-up, 3=Third, 4=Fourth, 0=Other) | Wikipedia |
| 40 | `coach_total_matches` | int | Career matches coached | Wikipedia |
| 41 | `coach_wins` | int | Career wins | Wikipedia |
| 42 | `coach_draws` | int | Career draws | Wikipedia |
| 43 | `coach_losses` | int | Career losses | Wikipedia |
| 44 | `coach_performance_score` | float | Composite coach quality (50-100 scale) | Derived |

**Coach Performance Score Formula:**
```python
base_score = 50
wc_experience_bonus = (coach_wc_appearances / 7) * 30  # Max 30 points
placement_bonus = {1: 15, 2: 10, 3: 7, 4: 5, 0: 0}[best_result]
win_rate_bonus = coach_win_rate * 5  # Max 5 points
performance_score = base_score + wc_experience_bonus + placement_bonus + win_rate_bonus
```

---

## 8. Derived Features (18 features)

| # | Feature | Type | Description | Formula/Logic |
|---|---------|------|-------------|---------------|
| 45 | `fifa_points_norm` | float | Normalized FIFA points (0-1) | `(points - min) / (max - min)` |
| 46 | `log_gdp_per_capita` | float | Log-transformed GDP per capita | `log(gdp_per_capita + 1)` |
| 47 | `log_population` | float | Log-transformed population | `log(population + 1)` |
| 48 | `log_squad_value` | float | Log-transformed squad value | `log(squad_value + 1)` |
| 49 | `goal_diff` | int | Goal differential | `goals_for - goals_against` |
| 50 | `avg_goal_diff` | float | Average goal differential per match | `goal_diff / matches_played` |
| 51 | `attack_strength` | float | Offensive capability | `avg_goals_for` |
| 52 | `defense_strength` | float | Defensive capability (higher is better) | `3.0 - avg_goals_against` |
| 53 | `points` | int | Total points (3 for win, 1 for draw) | `wins * 3 + draws` |
| 54 | `points_per_game` | float | Average points per match | `points / matches_played` |
| 55 | `league_quality_norm` | float | Normalized league quality (0-1) | `(avg_league_quality - 3) / (10 - 3)` |
| 56 | `injury_risk_norm` | float | Normalized injury risk (inverted, higher is better) | `1.0 - (injury_risk_score_mean / 100)` |
| 57 | `age_factor` | float | Age optimality (peak 26-28) | `1.0 - abs(age_mean - 27) / 10`, clipped to [0.5, 1.0] |
| 58 | `experience_norm` | float | Normalized international experience | `international_caps_mean / max_caps` |
| 59 | `strength_composite` | float | **Overall team strength (0-1)** | See formula below |
| 60 | `economic_power` | float | Economic influence index | `log_gdp_per_capita × log_population` |
| 61 | `team_tier` | str | Team classification (Tier 1-4) | Based on `strength_composite` quartiles |
| 5 | `source` | str | Data source identifier | Metadata |

**Strength Composite Formula** (with all features available):
```python
strength_composite = (
    fifa_points_norm        * 0.20 +  # FIFA ranking strength
    win_pct                 * 0.15 +  # Recent form
    (squad_value_rank / 48) * 0.15 +  # Squad market value
    (points_per_game / 3.0) * 0.12 +  # Points efficiency
    league_quality_norm     * 0.15 +  # Player league quality
    injury_risk_norm        * 0.10 +  # Squad fitness/health
    age_factor              * 0.08 +  # Optimal age profile
    experience_norm         * 0.05    # International experience
)
```

---

## 9. Home-Field Advantage - WC2026 (9 features)

| # | Feature | Type | Description | Values |
|---|---------|------|-------------|--------|
| 62 | `host_nation` | int | Is host nation (USA/Canada/Mexico) | 0 or 1 |
| 63 | `host_usa` | int | Is United States | 0 or 1 |
| 64 | `host_canada` | int | Is Canada | 0 or 1 |
| 65 | `host_mexico` | int | Is Mexico | 0 or 1 |
| 66 | `concacaf_advantage` | int | Is CONCACAF region team | 0 or 1 (includes USA/Canada/Mexico/Panama/Haiti/Curaçao) |
| 67 | `americas_advantage` | int | Is Americas team | 0 or 1 (includes CONCACAF + CONMEBOL) |
| 68 | `travel_distance_category` | int | Travel burden category | 0=Host, 1=Americas, 2=Europe, 3=Asia/Africa |
| 69 | `travel_burden_norm` | float | Normalized travel burden | 0.0 (host) to 1.0 (farthest) |
| 70 | `home_advantage_score` | float | **Composite home advantage** | 0.0 to 1.5 (see formula below) |

**Home Advantage Score Formula:**
```python
home_advantage_score = (
    host_nation          * 1.0 +   # Full home advantage
    concacaf_advantage   * 0.4 +   # Regional familiarity
    americas_advantage   * 0.2 -   # Continental proximity
    travel_burden_norm   * 0.3     # Travel fatigue penalty
).clip(0, 1.5)  # Maximum 1.5 for host nations
```

**Home Advantage Distribution:**
| Team Category | Count | Score Range | Examples |
|--------------|-------|-------------|----------|
| Host Nations | 3 | 1.50 | USA, Canada, Mexico |
| CONCACAF Non-Hosts | 2 | 0.50 | Panama, Haiti |
| Other Americas | 6 | 0.10 | Brazil, Argentina, Uruguay, Colombia, Ecuador, Paraguay |
| Europe | 17 | ~0.05 | France, Germany, England, Spain, etc. |
| Asia/Africa | 20 | 0.00 | Japan, Senegal, Morocco, Iran, etc. |

---

## 10. Team Cohesion Risk (2 features)

**Methodology:** Manual research from reliable sports media (BBC Sport, Guardian Football, ESPN, MARCA, L'Équipe, etc.) documenting dressing room conflicts, player feuds, manager tensions, and team chemistry issues. Continuous risk scoring starts at 1.0 (perfect cohesion) and deducts penalties for documented problems.

| # | Feature | Type | Description | Values |
|---|---------|------|-------------|--------|
| 71 | `team_cohesion_score` | float | **Team chemistry/harmony score** | 0.0 (toxic) to 1.0 (perfect unity) |
| 72 | `cohesion_risk_level` | str | Risk categorization | Low (≥0.90), Medium (≥0.75), High (≥0.60), Very High (<0.60) |

**Cohesion Score Methodology:**
```python
# Start at baseline: 1.0 (perfect cohesion)
# Deduct penalties for documented issues:
- Star player conflicts:     -0.15 to -0.30
- Manager/player tensions:    -0.10 to -0.20
- Club politics/divisions:    -0.05 to -0.15
- Disciplinary issues:        -0.05 to -0.10
- Media pressure/fatigue:     -0.03 to -0.10
```

**Risk Distribution:**
| Risk Level | Count | Score Range | Examples | Key Issues |
|-----------|-------|-------------|----------|------------|
| **High** | 3 | 0.60-0.70 | France (0.65), Portugal (0.70), Belgium (0.60) | Mbappé conflicts, Ronaldo ego, golden generation decline |
| **Medium** | 7 | 0.75-0.88 | Brazil (0.75), England (0.85), Germany (0.85) | Neymar absence, media pressure, identity crisis |
| **Low** | 38 | 0.90-0.95 | Argentina (0.95), Croatia (0.95), Morocco (0.93) | Strong unity, minimal documented issues |

**Example Evidence (France - 0.65 score):**
- **Issue:** Mbappé-Kanté tension and leadership conflicts
- **Source:** MARCA (2026-06-05): "Tension between Mbappé and Kanté? The moment that has France talking"
- **Additional:** Deschamps fatigue, star player ego clashes documented in BBC Sport, Guardian
- **Impact:** Tier 1 strength (0.722 composite) but HIGH cohesion risk

**Data Quality:**
- ✅ Based on reliable journalism from established sports media
- ✅ Focuses on documented incidents, not speculation
- ⚠️ Qualitative assessment - inherently subjective
- ⚠️ Requires continuous updating as new incidents emerge
- ⚠️ 33 teams have default 0.90 score (no documented issues found)

---

## Feature Usage Summary

### 🎯 **Primary Predictive Features** (Most Important)
1. `strength_composite` - Overall team quality (combines 8 sub-features)
2. `home_advantage_score` - WC2026-specific home advantage
3. `team_cohesion_score` - Team chemistry and dressing room harmony
4. `fifa_points` - Official world ranking
5. `win_pct` - Recent form
6. `coach_performance_score` - Coach quality and WC experience
7. `squad_value_millions_eur` - Squad market value
8. `league_quality_norm` - Player league quality

### 📊 **Supporting Features** (Provide Context)
- Team form metrics (goals, wins, draws, losses)
- Player roster quality (age, experience, injury risk)
- Economic indicators (GDP, population)
- Categorical groupings (team_tier, squad_category, cohesion_risk_level)

### 🏠 **WC2026-Specific Features** (New)
- All 9 home-field advantage features (features #62-70)
- 2 team cohesion risk features (features #71-72)
- Critical for modeling WC2026 host dynamics and team chemistry factors

---

## Data Quality Notes

### ✅ High Quality (Verified)
- FIFA rankings (official data)
- Team performance stats (validated against multiple sources)
- Squad values (Transfermarkt)
- Coach data (Wikipedia-scraped, manually verified for 10 WC-experienced coaches)

### ⚠️ Moderate Quality (Estimated/Proxy)
- League quality coefficients (based on UEFA rankings, some leagues approximated)
- Injury risk scores (calculated from position/age, not actual medical data)
- Travel distances (categorical proxy, not actual match-by-match distances)
- **Team cohesion scores (manual curation from sports journalism - qualitative/subjective)**

### 📝 Assumptions
1. **Home Advantage**: Assumes all host nations have equal advantage (1.5x); in reality, USA hosts more matches than Canada/Mexico
2. **Travel Burden**: Uses categorical approximation; actual travel depends on match schedule and knockout bracket progression
3. **Coach Performance**: Historical data may not reflect current form; some coaches are new to international management
4. **Team Cohesion**: Based on media-documented issues; 33 teams have default 0.90 score (no issues found); requires continuous updating as new incidents emerge

---

## Next Steps for Model Development

1. **Feature Selection**: Test correlation matrix to identify multicollinearity
2. **Scaling**: Normalize features for ML algorithms (most already normalized 0-1)
3. **Match-Level Features**: Enhance with venue-specific features (altitude, climate, crowd support)
4. **Temporal Features**: Add knockout stage effects (pressure, stakes, fatigue accumulation)
5. **Interaction Terms**: Consider `strength_composite × home_advantage_score` for host nation boost

---

## Files

- **Silver Layer**: `data/silver/teams/team_features_20260606_102919.parquet`
- **Dimensions**: 48 teams × 70 features
- **Size**: ~45 KB (compressed parquet)
- **Transformer**: `transformations/team_features.py`

---

*Documentation auto-generated from Silver layer schema*  
*Last Updated: 2026-06-06*
