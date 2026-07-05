"""
Tactical Profiles Connector - loads team tactical data into Bronze layer
Source: Manual research from qualifiers, friendlies, tournament performances
"""

from datetime import datetime
from pathlib import Path
import pandas as pd
import sys

from connectors.base_connector import BaseConnector

# Import tactical data
sys.path.append('data/raw/tactics')
from team_tactical_profiles import TEAM_TACTICS, DEFAULT_TACTICS


class TacticalConnector(BaseConnector):
    """Load team tactical profiles into Bronze layer"""
    
    def __init__(self):
        super().__init__(
            name="tactical_connector",
            bronze_path="data/bronze/tactics"
        )
    
    def fetch_data(self) -> int:
        """Process and save tactical profile data"""
        self.logger.info(f"Processing tactical profiles for {len(TEAM_TACTICS)} teams...")
        
        # Convert tactical dictionary to DataFrame
        tactical_data = []
        for team_name, tactics in TEAM_TACTICS.items():
            row = {'team_name': team_name}
            row.update(tactics)
            tactical_data.append(row)
        
        df = pd.DataFrame(tactical_data)
        
        # Add metadata
        df['as_of_date'] = datetime.now().date()
        df['source'] = 'manual_research_2024_2025'
        df['scraped_at'] = datetime.now()
        
        # Encode categorical features as numeric for modeling
        pressing_map = {'low': 1, 'medium': 2, 'high': 3}
        df['pressing_intensity_numeric'] = df['pressing_intensity'].map(pressing_map)
        
        defensive_line_map = {'deep': 1, 'medium': 2, 'high': 3}
        df['defensive_line_numeric'] = df['defensive_line'].map(defensive_line_map)
        
        width_map = {'narrow': 1, 'balanced': 2, 'wide': 3}
        df['width_of_play_numeric'] = df['width_of_play'].map(width_map)
        
        speed_map = {'direct': 1, 'controlled': 2, 'fast': 3}
        df['build_up_speed_numeric'] = df['build_up_speed'].map(speed_map)
        
        # Save to bronze layer
        filename = f"team_tactical_profiles_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        self.save_to_parquet(df, filename)
        
        # Log summary
        self.logger.info(f"Tactical data summary:")
        self.logger.info(f"  Play styles: {df['play_style'].value_counts().to_dict()}")
        self.logger.info(f"  Most common formation: {df['primary_formation'].mode()[0]}")
        self.logger.info(f"  Avg possession: {df['possession_pct'].mean():.1f}%")
        
        return len(df)


def main():
    """Run tactical connector standalone"""
    connector = TacticalConnector()
    connector.run()


if __name__ == "__main__":
    main()
