"""
Football-Data.co.uk connector - downloads historical match results
Collects: Match results, historical odds (1993-present)
Free public CSV data - no API key required
"""

import io
from datetime import datetime
from typing import List

import httpx
import pandas as pd

from connectors.base_connector import BaseConnector


class FootballDataConnector(BaseConnector):
    """Download historical football data from football-data.co.uk"""
    
    BASE_URL = "https://www.football-data.co.uk"
    
    # Note: football-data.co.uk primarily has league data, not international tournaments
    # For international matches, we'll need to scrape from FIFA.com or use other sources
    # This connector serves as a template and collects some sample league data for model testing
    DATASETS = {
        # Major European leagues that WC players compete in
        'epl_2023': '/mmz4281/2324/E0.csv',  # English Premier League
        'laliga_2023': '/mmz4281/2324/SP1.csv',  # La Liga
        'bundesliga_2023': '/mmz4281/2324/D1.csv',  # Bundesliga
        'seriea_2023': '/mmz4281/2324/I1.csv',  # Serie A
        'ligue1_2023': '/mmz4281/2324/F1.csv',  # Ligue 1
    }
    
    def __init__(self):
        super().__init__(
            name="footballdata_connector",
            bronze_path="data/bronze/footballdata"
        )
        self.client = httpx.Client(
            timeout=30.0,
            headers={'User-Agent': 'Mozilla/5.0'}
        )
    
    def fetch_dataset(self, name: str, url_path: str) -> pd.DataFrame:
        """Download and parse a CSV dataset"""
        self.logger.info(f"Fetching {name}...")
        
        try:
            url = f"{self.BASE_URL}{url_path}"
            response = self.client.get(url)
            response.raise_for_status()
            
            # Read CSV from response content
            df = pd.read_csv(io.StringIO(response.text), encoding='latin-1')
            
            # Add metadata
            df['dataset'] = name
            df['scraped_at'] = datetime.now()
            
            self.logger.info(f"Fetched {len(df)} matches from {name}")
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to fetch {name}: {e}")
            return pd.DataFrame()
    
    def standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names across datasets"""
        # Common columns in football-data.co.uk format:
        # Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HTHG, HTAG, HTR
        # B365H, B365D, B365A (Bet365 odds)
        
        rename_map = {
            'FTHG': 'home_goals',
            'FTAG': 'away_goals',
            'FTR': 'result',
            'HTHG': 'ht_home_goals',
            'HTAG': 'ht_away_goals',
            'HTR': 'ht_result',
            'Date': 'match_date',
            'HomeTeam': 'home_team',
            'AwayTeam': 'away_team',
            'B365H': 'odds_home',
            'B365D': 'odds_draw',
            'B365A': 'odds_away',
        }
        
        # Rename columns that exist
        existing_cols = {k: v for k, v in rename_map.items() if k in df.columns}
        df = df.rename(columns=existing_cols)
        
        return df
    
    def fetch_data(self) -> int:
        """Fetch historical league datasets (for testing/baseline)"""
        self.logger.info("Fetching historical league data (baseline for model testing)...")
        self.logger.info("Note: International tournament data will come from FIFA.com scraper")
        
        all_matches = []
        
        for name, url_path in self.DATASETS.items():
            df = self.retry_on_failure(
                lambda n=name, u=url_path: self.fetch_dataset(n, u),
                max_retries=3,
                delay=5
            )
            
            if not df.empty:
                df = self.standardize_columns(df)
                all_matches.append(df)
        
        if not all_matches:
            self.logger.warning("No data retrieved from any dataset")
            return 0
        
        # Combine all datasets
        combined = pd.concat(all_matches, ignore_index=True)
        
        # Save to bronze layer
        filename = f"historical_matches_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        self.save_to_parquet(combined, filename)
        
        self.logger.info(f"Collected {len(combined)} matches from {len(all_matches)} tournaments")
        
        return len(combined)
    
    def __del__(self):
        """Clean up HTTP client"""
        if hasattr(self, 'client'):
            self.client.close()


def main():
    """Run Football-Data connector standalone"""
    connector = FootballDataConnector()
    connector.run()


if __name__ == "__main__":
    main()
