"""
FIFA World Cup 2026 - Project Setup Script
Creates necessary directory structure and initializes SQLite database
"""

import os
from pathlib import Path
import sqlite3
from datetime import datetime

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# Directories to create
DIRECTORIES = [
    "data/bronze/fbref",
    "data/bronze/api_football",
    "data/bronze/understat",
    "data/bronze/worldbank",
    "data/bronze/weather",
    "data/bronze/odds",
    "data/bronze/static",
    "data/silver",
    "data/gold",
    "logs",
    "models",
    "mlruns",
    "connectors",
    "transformations",
    "models",
    "scripts",
    "dashboard",
    "tests",
]


def create_directories():
    """Create project directory structure"""
    print("Creating project directories...")
    for directory in DIRECTORIES:
        dir_path = PROJECT_ROOT / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {directory}")


def initialize_database():
    """Initialize SQLite database with schema"""
    print("\nInitializing SQLite database...")
    
    db_path = PROJECT_ROOT / "data" / "wc2026.db"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create Silver layer tables
    schema = """
    -- Dimension: Teams
    CREATE TABLE IF NOT EXISTS dim_team (
        team_id INTEGER PRIMARY KEY AUTOINCREMENT,
        team_name TEXT UNIQUE NOT NULL,
        fifa_code TEXT UNIQUE,
        confederation TEXT,
        home_altitude_m INTEGER,
        home_avg_temp_c REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    
    -- Dimension: Venues
    CREATE TABLE IF NOT EXISTS dim_venue (
        venue_id INTEGER PRIMARY KEY AUTOINCREMENT,
        venue_name TEXT NOT NULL,
        city TEXT NOT NULL,
        country TEXT NOT NULL,
        altitude_m INTEGER,
        latitude REAL,
        longitude REAL,
        capacity INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    
    -- Dimension: Matches
    CREATE TABLE IF NOT EXISTS dim_match (
        match_id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_date DATE NOT NULL,
        match_time TIME,
        home_team_id INTEGER,
        away_team_id INTEGER,
        venue_id INTEGER,
        competition_stage TEXT,
        is_neutral_venue BOOLEAN,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (home_team_id) REFERENCES dim_team(team_id),
        FOREIGN KEY (away_team_id) REFERENCES dim_team(team_id),
        FOREIGN KEY (venue_id) REFERENCES dim_venue(venue_id)
    );
    
    -- Fact: Match Results
    CREATE TABLE IF NOT EXISTS fact_match_result (
        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id INTEGER NOT NULL,
        home_goals INTEGER,
        away_goals INTEGER,
        home_xg REAL,
        away_xg REAL,
        outcome TEXT CHECK(outcome IN ('W', 'D', 'L')),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (match_id) REFERENCES dim_match(match_id)
    );
    
    -- Fact: Team Form
    CREATE TABLE IF NOT EXISTS fact_team_form (
        form_id INTEGER PRIMARY KEY AUTOINCREMENT,
        team_id INTEGER NOT NULL,
        as_of_date DATE NOT NULL,
        xg_avg_5 REAL,
        xga_avg_5 REAL,
        xg_avg_10 REAL,
        xga_avg_10 REAL,
        win_rate_5 REAL,
        win_rate_10 REAL,
        goals_scored_5 REAL,
        goals_conceded_5 REAL,
        clean_sheets_5 INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (team_id) REFERENCES dim_team(team_id),
        UNIQUE(team_id, as_of_date)
    );
    
    -- Fact: Odds
    CREATE TABLE IF NOT EXISTS fact_odds (
        odds_id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id INTEGER NOT NULL,
        bookmaker TEXT,
        snapshot_time TIMESTAMP,
        home_odds REAL,
        draw_odds REAL,
        away_odds REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (match_id) REFERENCES dim_match(match_id)
    );
    
    -- Fact: Environment
    CREATE TABLE IF NOT EXISTS fact_environment (
        env_id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id INTEGER NOT NULL,
        temp_c REAL,
        humidity_pct REAL,
        wind_speed_kmh REAL,
        precipitation_mm REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (match_id) REFERENCES dim_match(match_id)
    );
    
    -- Fact: Socioeconomic
    CREATE TABLE IF NOT EXISTS fact_socioeconomic (
        socio_id INTEGER PRIMARY KEY AUTOINCREMENT,
        team_id INTEGER NOT NULL,
        year INTEGER NOT NULL,
        gdp_per_capita REAL,
        population INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (team_id) REFERENCES dim_team(team_id),
        UNIQUE(team_id, year)
    );
    
    -- Metadata: Pipeline Runs
    CREATE TABLE IF NOT EXISTS pipeline_metadata (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        pipeline_name TEXT NOT NULL,
        status TEXT CHECK(status IN ('success', 'failed', 'running')),
        start_time TIMESTAMP,
        end_time TIMESTAMP,
        rows_processed INTEGER,
        error_message TEXT
    );
    
    -- Create indexes
    CREATE INDEX IF NOT EXISTS idx_match_date ON dim_match(match_date);
    CREATE INDEX IF NOT EXISTS idx_team_form_date ON fact_team_form(team_id, as_of_date);
    CREATE INDEX IF NOT EXISTS idx_odds_snapshot ON fact_odds(match_id, snapshot_time);
    """
    
    cursor.executescript(schema)
    conn.commit()
    conn.close()
    
    print(f"  ✓ Database created at {db_path}")
    print(f"  ✓ Schema initialized with {len(schema.split('CREATE TABLE'))-1} tables")


def create_init_files():
    """Create __init__.py files for Python packages"""
    print("\nCreating package initialization files...")
    
    packages = ["connectors", "transformations", "models", "scripts", "tests"]
    for package in packages:
        init_file = PROJECT_ROOT / package / "__init__.py"
        init_file.touch()
        print(f"  ✓ {package}/__init__.py")


def main():
    """Run complete setup"""
    print("=" * 60)
    print("FIFA World Cup 2026 Prediction Model - Project Setup")
    print("=" * 60)
    
    create_directories()
    initialize_database()
    create_init_files()
    
    print("\n" + "=" * 60)
    print("✓ Setup complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Copy .env.example to .env and add your API keys")
    print("2. Run data connectors to populate bronze layer")
    print("3. Run transformations to populate silver/gold layers")


if __name__ == "__main__":
    main()
