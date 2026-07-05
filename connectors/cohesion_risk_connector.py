"""
Team Cohesion Risk Connector
Loads manually curated team chemistry/dressing room risk scores based on media reports
"""
import pandas as pd
from pathlib import Path
from datetime import datetime
from connectors.base_connector import BaseConnector


class CohesionRiskConnector(BaseConnector):
    """Manages team cohesion risk data from manual media research"""
    
    def __init__(self):
        super().__init__(
            name='cohesion_risk',
            bronze_path='data/bronze/cohesion'
        )
        self.raw_path = Path('data/raw/cohesion')
    
    def fetch_data(self):
        """Load manually curated cohesion risk scores"""
        source_file = self.raw_path / 'team_cohesion_risk_manual.csv'
        
        if not source_file.exists():
            self.logger.error(f"Cohesion data not found: {source_file}")
            raise FileNotFoundError(f"Run scripts/generate_cohesion_scores.py first")
        
        df = pd.read_csv(source_file)
        
        # Add metadata
        df['cohesion_data_version'] = '2026-06-06'
        df['cohesion_data_source'] = 'Manual curation from BBC, Guardian, ESPN, MARCA, L\'Équipe, etc.'
        
        # Summary stats
        risk_counts = df['cohesion_risk_level'].value_counts()
        self.logger.info(f"Loaded cohesion data for {len(df)} teams")
        self.logger.info(f"Risk distribution: {risk_counts.to_dict()}")
        
        # Highlight high-risk teams
        high_risk = df[df['cohesion_risk_level'] == 'High']['team_name'].tolist()
        if high_risk:
            self.logger.warning(f"HIGH COHESION RISK teams: {', '.join(high_risk)}")
        
        # Save to Bronze layer
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = self.bronze_path / f"team_cohesion_risk_{timestamp}.parquet"
        df.to_parquet(output_file, index=False, compression='snappy')
        
        self.logger.info(f"Saved to Bronze: {output_file}")
        return len(df)


def main():
    """Run cohesion risk data ingestion"""
    connector = CohesionRiskConnector()
    connector.fetch_data()


if __name__ == '__main__':
    import sys
    
    if '--ingest' in sys.argv or len(sys.argv) == 1:
        main()
    else:
        print("Usage: python -m connectors.cohesion_risk_connector [--ingest]")
