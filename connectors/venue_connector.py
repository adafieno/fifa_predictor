"""
WC2026 Venue/Stadium connector - collects venue data for all tournament stadiums
Source: CSV file with verified official FIFA venue data
"""

from datetime import datetime
from pathlib import Path
import pandas as pd

from connectors.base_connector import BaseConnector


class VenueConnector(BaseConnector):
    """Collect venue information for WC2026 stadiums from CSV"""
    
    def __init__(self):
        super().__init__(
            name="venue_connector",
            bronze_path="data/bronze/venues"
        )
        self.raw_csv_path = Path("data/raw/venues/wc2026_venues.csv")
    
    def categorize_altitude(self, altitude_m: int) -> str:
        """Categorize altitude impact on play"""
        if altitude_m < 500:
            return 'Sea level'
        elif altitude_m < 1000:
            return 'Low altitude'
        elif altitude_m < 1500:
            return 'Moderate altitude'
        elif altitude_m < 2000:
            return 'High altitude'
        else:
            return 'Very high altitude'
    
    def fetch_data(self) -> int:
        """Load venue data from CSV and process"""
        if not self.raw_csv_path.exists():
            raise FileNotFoundError(f"Venue CSV not found: {self.raw_csv_path}")
        
        self.logger.info(f"Loading venues from: {self.raw_csv_path}")
        
        # Read CSV
        df = pd.read_csv(self.raw_csv_path)
        
        # Rename altitude column to match standard naming
        df = df.rename(columns={'altitude_m': 'altitude_meters'})
        
        # Add derived features
        df['altitude_category'] = df['altitude_meters'].apply(self.categorize_altitude)
        df['altitude_ft'] = (df['altitude_meters'] * 3.28084).round(0).astype(int)
        
        # Add metadata
        df['as_of_date'] = datetime.now().date()
        df['source'] = 'csv_verified_fifa_official'
        df['scraped_at'] = datetime.now()
        
        self.logger.info(f"Processing {len(df)} WC2026 venues...")
        
        # Save to bronze layer
        filename = f"wc2026_venues_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        self.save_to_parquet(df, filename)
        
        # Log summary
        altitude_summary = df.groupby('altitude_category').size()
        self.logger.info(f"Venue altitude distribution:\n{altitude_summary}")
        self.logger.info(f"Countries: {df['country'].value_counts().to_dict()}")
        
        # Log high-altitude venues
        high_alt = df[df['altitude_meters'] > 1000]
        if len(high_alt) > 0:
            self.logger.warning(f"High-altitude venues (>1000m): {high_alt['city'].tolist()}")
        
        return len(df)


def main():
    """Run venue connector standalone"""
    connector = VenueConnector()
    connector.run()


if __name__ == "__main__":
    main()
