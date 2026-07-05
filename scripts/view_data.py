"""
View collected data from bronze layer
"""

import sqlite3
from pathlib import Path
import pandas as pd

def view_pipeline_runs():
    """Show recent pipeline runs"""
    conn = sqlite3.connect('data/wc2026.db')
    
    df = pd.read_sql_query("""
        SELECT pipeline_name, status, start_time, rows_processed
        FROM pipeline_metadata
        ORDER BY start_time DESC
        LIMIT 10
    """, conn)
    
    conn.close()
    
    print("\n=== Recent Pipeline Runs ===")
    print(df.to_string(index=False))
    print()

def view_bronze_data():
    """List files in bronze layer"""
    bronze_path = Path('data/bronze')
    
    print("\n=== Bronze Layer Data ===")
    
    for source_dir in bronze_path.iterdir():
        if source_dir.is_dir():
            files = list(source_dir.glob('*.parquet'))
            if files:
                print(f"\n{source_dir.name}:")
                for file in files:
                    size_mb = file.stat().st_size / (1024 * 1024)
                    print(f"  - {file.name} ({size_mb:.2f} MB)")
                    
                    # Show preview of first file
                    if file == files[0]:
                        df = pd.read_parquet(file)
                        print(f"    Rows: {len(df)}, Columns: {list(df.columns)}")

def view_sample_data():
    """Show sample of collected data"""
    bronze_path = Path('data/bronze')
    
    print("\n=== Sample Data ===")
    
    # Find and show API Football data
    api_football_files = list((bronze_path / 'api_football').glob('*.parquet'))
    if api_football_files:
        df = pd.read_parquet(api_football_files[0])
        print("\nAPI-Football Fixtures:")
        print(df[['home_team_name', 'away_team_name', 'match_date', 'venue_city']].head())
    
    # Find and show World Bank data
    worldbank_files = list((bronze_path / 'worldbank').glob('*.parquet'))
    if worldbank_files:
        df = pd.read_parquet(worldbank_files[0])
        print("\nWorld Bank Socioeconomic Data:")
        print(df[['country_name', 'gdp_per_capita', 'population']].head(10))

def main():
    print("=" * 60)
    print("FIFA World Cup 2026 - Data Collection Status")
    print("=" * 60)
    
    view_pipeline_runs()
    view_bronze_data()
    view_sample_data()
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
