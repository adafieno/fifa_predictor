# FIFA World Cup 2026 — Win/Loss Prediction Model
## Data Pipeline & Architecture
**Technical Specification Document | Version 1.0 | June 2026**

---

## 1. Overview & Objectives

This document defines the end-to-end data pipeline and storage architecture for the FIFA 2026 World Cup win/loss prediction model. It covers data ingestion from all identified sources, transformation logic, storage design, and the live-update strategy during the tournament.

| Parameter | Value |
|---|---|
| Scope | 48 teams, 104 matches (group stage through final), June–July 2026 |
| Target output | Win / Draw / Loss probability per match, updated up to 1 hour before kickoff |
| Accuracy target | ≥70% on holdout set (2022 Qatar World Cup) |
| Latency target | Full feature refresh within 30 minutes of new data availability |

---

## 2. Data Source Inventory

The pipeline ingests from five source categories. Each has a designated connector, refresh cadence, and priority tier.

### 2.1 Primary Football Data (All Free/Public)

| Source | Data Provided | Format | Refresh | Priority |
|---|---|---|---|---|
| FBref.com | xG, xGA, progressive passes, press stats | HTML scrape | Daily | P1 — Critical |
| Understat.com | Shot maps, rolling xG form | JSON API | Daily | P1 — Critical |
| football-data.co.uk | Historical match results + odds (1993–) | CSV download | Weekly | P1 — Critical |
| FIFA.com | Official rankings, squad lists | HTML scrape | Weekly | P1 — Critical |
| StatsBomb Open Data | Event-level data (World Cup datasets) | JSON files | One-time load | P2 — High |

### 2.2 Correlated & Contextual Data (All Free/Public)

| Source | Data Provided | Format | Refresh | Priority |
|---|---|---|---|---|
| World Bank API | GDP/capita, population per country | REST/JSON | Annual | P2 — High |
| Open-Meteo API | Historical + forecast weather per venue | REST/JSON | Daily / 5-day forecast | P2 — High |
| Transfermarkt | Squad market values, injury history | HTML scrape | Weekly | P2 — High |
| Oddsportal.com | Historical odds (public web scrape) | HTML scrape | Weekly | P3 — Medium |
| SportRxiv / Research DBs | Venue altitude, WBGT heat index | CSV / PDF extract | One-time load | P3 — Medium |

---

## 3. Pipeline Architecture

The pipeline follows a classic medallion (Bronze / Silver / Gold) architecture pattern, with an additional real-time layer activated during the tournament.

### Layer 0 — Source Connectors (Extraction)

All connectors are isolated Python modules with retry logic, rate-limit handling, and schema validation on ingestion.

| Connector | Method | Output | Schedule |
|---|---|---|---|
| `fbref_connector.py` | BeautifulSoup scraper | Raw HTML → Parquet | Daily 02:00 (Task Scheduler) |
| `footballdata_connector.py` | CSV download | CSV → Parquet | Weekly |
| `worldbank_connector.py` | REST GET requests | JSON → Parquet | Annual |
| `understat_connector.py` | REST GET requests | JSON → Parquet | Daily |
| `weather_connector.py` | REST GET requests | JSON → Parquet | Daily + 5-day forecast |
| `static_loader.py` | File reader | CSV/JSON → Parquet | One-time + manual |

**Execution:** All connectors run as Python scripts in a virtual environment. Scheduled via Windows Task Scheduler or Python `schedule` library.

### Layer 1 — Raw Data Lake (Bronze)

All raw ingested data lands here without transformation. Schema-on-read. Partitioned by source and date for cost-efficient querying.

- **Storage:** Local filesystem — object storage in Parquet format
- **Partitioning:** `./data/bronze/{source}/{entity}/{year}/{month}/{day}/`
- **Retention:** Full history retained. No deletes. Append-only.
- **Access:** Read-only from Silver layer. Written only by connectors.
- **Location:** Project root `/data/bronze/` directory

### Layer 2 — Cleaned & Integrated (Silver)

Cleaned, validated, and joined datasets. This is where entity resolution happens (e.g. team name normalization across sources), missing value imputation, and data type enforcement.

| Table | Description | Key Joins |
|---|---|---|
| `dim_team` | One row per national team. Static attributes. | FIFA ranking, World Bank GDP/pop |
| `dim_venue` | One row per 2026 host city/stadium. | Altitude (m), lat/lng, capacity |
| `dim_match` | One row per scheduled match. | dim_team x2, dim_venue, competition stage |
| `fact_match_result` | Historical match results (2018–2026). | dim_match, goals, xG, outcome |
| `fact_team_form` | Rolling 5 & 10-match averages per team. | fact_match_result aggregations |
| `fact_player_availability` | Injury / suspension flags per match. | API-Football + Transfermarkt |
| `fact_odds` | Pre-match odds per match. Snapshot at T-24h & T-1h. | dim_match, bookmaker |
| `fact_environment` | Weather + altitude per match. | dim_match, dim_venue, Open-Meteo |
| `fact_socioeconomic` | GDP/cap, population per team. | dim_team, World Bank |

### Layer 3 — Feature Store (Gold)

The Gold layer produces the final ML-ready feature matrix. One row per match per team perspective. This layer is consumed directly by model training and inference.

#### 3.1 Feature Matrix Schema

| Feature Group | Features | Source Tables |
|---|---|---|
| Match Context | stage (group/KO), is_neutral_venue, days_rest, travel_km | dim_match, fact_environment |
| Team Form | xg_avg_5, xga_avg_5, win_rate_5, goals_scored_5, clean_sheets_5 | fact_team_form |
| Market Signal | implied_prob_win, odds_drift_24h, market_consensus | fact_odds |
| Environment | altitude_m, temp_c, humidity_pct, altitude_delta_from_home | fact_environment, dim_team |
| Socioeconomic | gdp_per_capita, population_log, confederation_enc | fact_socioeconomic |
| Squad | key_player_available, squad_value_m, avg_player_age | fact_player_availability |
| H2H | h2h_win_rate_10yr, h2h_goal_diff_avg | fact_match_result |
| Target | outcome (W/D/L) | fact_match_result |

---

## 4. Storage Design

| Layer | Technology | Format | Query Engine | Rationale |
|---|---|---|---|---|
| Bronze (Raw) | Local Filesystem | Parquet | DuckDB / Pandas | Free, fast, schema-on-read |
| Silver (Clean) | SQLite | Relational tables | SQL / SQLAlchemy | Zero-config, ACID, embedded, fast joins |
| Gold (Features) | SQLite + Local FS | Table + Parquet export | SQL + Pandas | Fast ML reads, versioned snapshots |
| Model Artefacts | Local FS / MLflow | Pickle / ONNX | MLflow tracking | Versioned, reproducible models |
| Live Cache | Python shelve / pickle | Key-Value files | Python stdlib | Simple persistent dict for lineup lookups |

> **Estimates:** ~50 GB Bronze | ~5 GB Silver | ~500 MB Gold feature matrix | Cost: **FREE** (local development). SQLite handles multi-GB databases efficiently. Automated daily backups via simple Python script. No infrastructure overhead.

---

## 5. Key Transformation Logic

### 5.1 Entity Resolution — Team Name Normalization

Teams are referenced by different names across sources (e.g. "USA" vs "United States" vs "USMNT"). A canonical name map is maintained in `dim_team` and applied at Silver ingestion.

### 5.2 Rolling Form Calculation

For each team, a rolling window of the last N matches (N=5 and N=10) is computed over `fact_match_result` ordered by match date. Metrics computed per window:

- xG scored and conceded (average)
- Goals scored and conceded (average)
- Win rate, draw rate, loss rate
- Clean sheet rate (xGA < 0.5 threshold)
- Points per game (3 for win, 1 for draw)

> **Note on debut nations:** Cape Verde, Curaçao, Jordan, and Uzbekistan have limited international data. Imputation strategy: use confederation average for rolling form features; club-level player stats (Transfermarkt) for squad quality proxy.

### 5.3 Environment Delta Features

Raw altitude and temperature values are less predictive than the delta between venue conditions and a team's home environment. For each match the following deltas are computed:

- `altitude_delta = venue_altitude_m - team_home_altitude_m`
- `temp_delta = venue_temp_c - team_home_avg_temp_c (June/July)`
- `humidity_delta = venue_humidity - team_home_humidity`

Teams from high-altitude nations (e.g. Mexico, Colombia) gain an advantage when playing in Guadalajara (1,566m) or Mexico City (2,240m).

### 5.4 Odds-Implied Probability

Raw decimal odds are converted to implied probabilities with overround removal (Shin method) to produce calibrated market signals:

- `P_implied = 1 / decimal_odds` (raw)
- Shin correction applied to remove bookmaker margin
- Odds movement feature: `drift = P_implied(T-24h) - P_implied(T-1h)`

---

## 6. Live Tournament Pipeline

During the tournament (June 11 – July 19, 2026), the pipeline switches to real-time mode. A lightweight event-driven scheduler (Apache Airflow or cron-based) coordinates updates.

| Trigger | Action | Latency Target |
|---|---|---|
| T-24 hours | Fetch weather forecast, update odds snapshot, check injury list | < 15 min |
| T-1 hour | Fetch confirmed lineup from API-Football, update Redis cache, re-run inference | < 5 min |
| Match end | Ingest result, update fact_match_result, recompute rolling form for both teams | < 30 min |
| Daily 02:00 UTC | Full Silver refresh: rankings, form, odds, socioeconomic data | < 60 min |

**Live Prediction Flow:**

```
Confirmed lineup (T-1h)
  → Feature extraction from Gold layer
  → Model inference
  → Win/Draw/Loss probabilities
  → Prediction store
  → Dashboard
```

- **Bayesian update:** After each group stage result, the model's prior on relative team strength is updated using observed xG and outcomes.
- **Uncertainty quantification:** Predictions include 90% confidence intervals derived from 1,000 bootstrap samples.
- **Fallback:** If lineup data is unavailable at T-1h, model falls back to last known squad with imputed availability.

---

## 7. Data Quality & Monitoring

### 7.1 Validation Rules (Great Expectations)

| Table | Rule | Action on Failure |
|---|---|---|
| `fact_match_result` | xG values between 0.0 and 10.0 | Alert + quarantine row |
| `fact_match_result` | outcome in {W, D, L} | Reject row |
| `dim_team` | All 48 WC teams present | Block Silver refresh |
| `fact_odds` | Implied probabilities sum to 0.9–1.15 (post-margin) | Alert + flag row |
| `fact_player_availability` | No future match dates | Reject row |
| `fact_environment` | Temperature between -20°C and 50°C | Alert + manual review |

### 7.2 Observability

- Pipeline runs logged to local files + console with per-step latency and row counts
- Data freshness SLA: Silver tables stale if not updated within 26 hours
- Prediction drift monitor: alert if match-day probabilities deviate >15% from T-24h baseline
- Model calibration checked weekly against completed matches using Brier Score
- Logging: Python `logging` module → JSON logs → `./logs/` directory
- Simple monitoring dashboard: Streamlit app showing last run times and data freshness

---

## 8. Technology Stack Summary

| Component | Technology | Version / Tier |
|---|---|---|
| Runtime | Python | 3.11+ |
| Orchestration | Python `schedule` + Windows Task Scheduler | stdlib + OS |
| Scraping | BeautifulSoup + httpx | Latest stable |
| Transformation | pandas + SQLAlchemy | Latest stable |
| Raw Storage | Local Filesystem | Parquet files |
| Analytical DB | SQLite | 3.40+ (built-in) |
| Query Engine | DuckDB (optional for Parquet) | 0.10+ |
| Live Cache | Python shelve / pickle | stdlib |
| ML Framework | scikit-learn + XGBoost + LightGBM | Latest stable |
| Experiment Tracking | MLflow | 2.x (`pip install`) |
| Data Validation | Great Expectations | 0.18+ |
| Dashboard | Streamlit | Latest stable |
| Dependency Management | pip + requirements.txt | — |
| Secrets Management | .env files + python-dotenv | — |

---

## 9. Next Steps & Owners

| Action Item | Owner | Target Date | Status |
|---|---|---|---|
| Set up Python venv + install dependencies (requirements.txt) | Data Engineer | Week 1 | Pending |
| Create project directory structure (data/, logs/, models/) | Data Engineer | Week 1 | Pending |
| Build fbref_connector.py + unit tests | Data Engineer | Week 2 | Pending |
| Build api_football_connector.py | Data Engineer | Week 2 | Pending |
| Set up SQLite schema (Silver layer) via SQLAlchemy | Data Engineer | Week 3 | Pending |
| Integrate World Bank + Open-Meteo connectors | Data Engineer | Week 3 | Pending |
| Implement rolling form transformation scripts | Data Engineer | Week 4 | Pending |
| Odds ingestion + Shin correction logic | Data Engineer | Week 4 | Pending |
| Set up Python scheduler script for daily runs | Data Engineer | Week 5 | Pending |
| Great Expectations validation suite | Data Engineer | Week 5 | Pending |
| Gold layer feature matrix + export pipeline | ML Engineer | Week 6–7 | Pending |

---

*Document Owner: Data Engineering Lead | Review Cycle: Weekly during P1–P2, bi-weekly thereafter | Version 1.0*
