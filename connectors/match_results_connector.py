"""
Historical World Cup Match Results Connector
Loads actual match outcomes from 2010-2022 for model training
"""

from datetime import datetime
from pathlib import Path
import pandas as pd

from connectors.base_connector import BaseConnector


class MatchResultsConnector(BaseConnector):
    """Load historical World Cup match results with outcomes"""
    
    def __init__(self):
        super().__init__(
            name="match_results_connector",
            bronze_path="data/bronze/match_results"
        )
        self.raw_csv_path = Path("data/raw/match_results/wc_historical_results.csv")
    
    def fetch_data(self) -> int:
        """Load and process historical match results"""
        if not self.raw_csv_path.exists():
            raise FileNotFoundError(f"Match results CSV not found: {self.raw_csv_path}")
        
        self.logger.info(f"Loading historical match results from: {self.raw_csv_path}")
        
        # Read CSV
        df = pd.read_csv(self.raw_csv_path)
        
        # Convert date to datetime
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        
        # Add metadata
        df['as_of_date'] = datetime.now().date()
        df['source'] = 'fifa_historical_verified'
        df['scraped_at'] = datetime.now()
        
        self.logger.info(f"Loaded {len(df)} historical matches")
        
        # Summary statistics
        tournament_counts = df.groupby('tournament').size()
        self.logger.info(f"Tournament distribution:\n{tournament_counts}")
        
        outcome_counts = df['outcome_team1'].value_counts()
        self.logger.info(f"Outcome distribution:\n{outcome_counts}")
        
        # Save to bronze layer
        filename = f"wc_historical_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        self.save_to_parquet(df, filename)
        
        return len(df)


def main():
    """Run match results connector standalone"""
    connector = MatchResultsConnector()
    connector.run()


if __name__ == "__main__":
    main()
