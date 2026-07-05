"""
International Matches connector - collects historical match results
Source: Multiple free sources (Kaggle datasets, public CSVs)
"""

from datetime import datetime
from typing import List, Dict
import httpx
import pandas as pd

from connectors.base_connector import BaseConnector


class InternationalMatchesConnector(BaseConnector):
    """Fetch historical international match results"""
    
    # Free dataset URLs (Kaggle via GitHub - updated June 2026)
    DATASETS = {
        'github_intl_results': 'https://raw.githubusercontent.com/martj42/international_results/master/results.csv',
        # Note: This dataset contains 49,000+ matches from 1872 to 2026
        # GitHub repo: https://github.com/martj42/international_results
        # Kaggle mirror: https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017
    }
    
    # WC2026 teams we care about
    WC2026_TEAMS = [
        "United States", "Mexico", "Canada", "Curacao", "Haiti", "Panama",
        "Argentina", "Brazil", "Colombia", "Ecuador", "Paraguay", "Uruguay",
        "Austria", "Belgium", "Bosnia and Herzegovina", "Croatia", "Czech Republic",
        "England", "France", "Germany", "Netherlands", "Norway",
        "Portugal", "Scotland", "Spain", "Sweden", "Switzerland", "Turkey",
        "Australia", "Iran", "Iraq", "Japan", "Jordan", "Qatar",
        "Saudi Arabia", "South Korea", "Uzbekistan",
        "Algeria", "Cape Verde", "DR Congo", "Egypt", "Ghana",
        "Ivory Coast", "Morocco", "Senegal", "South Africa", "Tunisia",
        "New Zealand",
    ]
    
    # Team name variations in datasets
    TEAM_ALIASES = {
        'USA': 'United States',
        'Korea Republic': 'South Korea',
        'Curaçao': 'Curacao',
        'Côte d\'Ivoire': 'Ivory Coast',
        'Congo DR': 'DR Congo',
        'England': 'England',  # Sometimes listed as UK or Great Britain
    }
    
    def __init__(self):
        super().__init__(
            name="intl_matches_connector",
            bronze_path="data/bronze/intl_matches"
        )
        self.client = httpx.Client(
            timeout=60.0,
            follow_redirects=True
        )
    
    def normalize_team_name(self, name: str) -> str:
        """Standardize team names"""
        return self.TEAM_ALIASES.get(name, name)
    
    def fetch_github_results(self) -> pd.DataFrame:
        """Fetch international results from GitHub repo (49,000+ matches)"""
        url = self.DATASETS['github_intl_results']
        self.logger.info(f"Fetching match results from {url}...")
        
        try:
            # Read CSV directly from URL
            df = pd.read_csv(url)
            
            self.logger.info(f"Downloaded {len(df)} total matches")
            
            # Normalize team names
            df['home_team'] = df['home_team'].apply(self.normalize_team_name)
            df['away_team'] = df['away_team'].apply(self.normalize_team_name)
            
            # Filter for WC2026 teams only
            mask = (
                df['home_team'].isin(self.WC2026_TEAMS) | 
                df['away_team'].isin(self.WC2026_TEAMS)
            )
            df_filtered = df[mask].copy()
            
            # Convert date column
            df_filtered['date'] = pd.to_datetime(df_filtered['date'])
            
            # Filter for recent matches (2018-2026)
            df_filtered = df_filtered[df_filtered['date'] >= '2018-01-01']
            
            # Add metadata
            df_filtered['source'] = 'github_intl_results'
            df_filtered['scraped_at'] = datetime.now()
            
            self.logger.info(f"Filtered to {len(df_filtered)} matches involving WC2026 teams since 2018")
            
            return df_filtered
            
        except Exception as e:
            self.logger.error(f"Failed to fetch GitHub results: {e}")
            raise
    
    def calculate_recent_form(self, df: pd.DataFrame, team: str, last_n: int = 10) -> Dict:
        """Calculate team's recent form from match results"""
        # Get team's recent matches (exclude future matches with null scores)
        team_matches = df[
            ((df['home_team'] == team) | (df['away_team'] == team)) &
            (df['home_score'].notna()) & (df['away_score'].notna())
        ].sort_values('date', ascending=False).head(last_n)
        
        if len(team_matches) == 0:
            return {
                'team_name': team,
                'matches_played': 0,
                'wins': 0,
                'draws': 0,
                'losses': 0,
                'goals_for': 0,
                'goals_against': 0,
                'win_pct': 0.0,
                'avg_goals_for': 0.0,
                'avg_goals_against': 0.0,
            }
        
        wins = 0
        draws = 0
        losses = 0
        goals_for = 0
        goals_against = 0
        
        for _, match in team_matches.iterrows():
            if match['home_team'] == team:
                gf = match['home_score']
                ga = match['away_score']
            else:
                gf = match['away_score']
                ga = match['home_score']
            
            goals_for += gf
            goals_against += ga
            
            if gf > ga:
                wins += 1
            elif gf == ga:
                draws += 1
            else:
                losses += 1
        
        matches_played = len(team_matches)
        
        return {
            'team_name': team,
            'matches_played': matches_played,
            'wins': wins,
            'draws': draws,
            'losses': losses,
            'goals_for': goals_for,
            'goals_against': goals_against,
            'win_pct': wins / matches_played if matches_played > 0 else 0.0,
            'avg_goals_for': goals_for / matches_played if matches_played > 0 else 0.0,
            'avg_goals_against': goals_against / matches_played if matches_played > 0 else 0.0,
        }
    
    def fetch_data(self) -> int:
        """Fetch and process international match data"""
        self.logger.info("Starting international match collection...")
        
        # Fetch raw match results
        matches_df = self.retry_on_failure(
            self.fetch_github_results,
            max_retries=3,
            delay=5
        )
        
        if matches_df is None or matches_df.empty:
            self.logger.error("Failed to fetch match results")
            return 0
        
        # Save raw matches to bronze layer
        matches_filename = f"intl_matches_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        self.save_to_parquet(matches_df, matches_filename)
        
        # Calculate team form metrics
        form_data = []
        for team in self.WC2026_TEAMS:
            form = self.calculate_recent_form(matches_df, team, last_n=10)
            form['as_of_date'] = datetime.now().date()
            form['source'] = 'calculated_from_matches'
            form_data.append(form)
        
        form_df = pd.DataFrame(form_data)
        
        # Save form metrics
        form_filename = f"team_form_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        self.save_to_parquet(form_df, form_filename)
        
        self.logger.info(f"Collected {len(matches_df)} matches and calculated form for {len(form_df)} teams")
        
        return len(matches_df)
    
    def __del__(self):
        """Clean up HTTP client"""
        if hasattr(self, 'client'):
            self.client.close()


def main():
    """Run international matches connector standalone"""
    connector = InternationalMatchesConnector()
    connector.run()


if __name__ == "__main__":
    main()
