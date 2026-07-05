"""
API-Football connector (RapidAPI) - fetches live match data
Collects: Fixtures, lineups, injuries, suspensions, live scores
"""

import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional

import httpx
import pandas as pd
from dotenv import load_dotenv

from connectors.base_connector import BaseConnector

load_dotenv()


class APIFootballConnector(BaseConnector):
    """Fetch match data from API-Football (RapidAPI)"""
    
    BASE_URL = "https://api-football-v1.p.rapidapi.com/v3"
    
    # FIFA World Cup 2026 competition details
    WC2026_LEAGUE_ID = 1  # World Cup league ID
    WC2026_SEASON = 2026
    
    def __init__(self):
        super().__init__(
            name="api_football_connector",
            bronze_path="data/bronze/api_football"
        )
        
        # Get API credentials from environment
        self.api_key = os.getenv('API_FOOTBALL_KEY')
        self.api_host = os.getenv('API_FOOTBALL_HOST', 'api-football-v1.p.rapidapi.com')
        
        if not self.api_key or self.api_key == 'your_rapidapi_key_here':
            self.logger.warning("API_FOOTBALL_KEY not configured. Using mock data mode.")
            self.mock_mode = True
        else:
            self.mock_mode = False
        
        self.client = httpx.Client(
            timeout=30.0,
            headers={
                'X-RapidAPI-Key': self.api_key or '',
                'X-RapidAPI-Host': self.api_host
            }
        )
    
    def fetch_fixtures(self, league_id: int, season: int) -> List[Dict]:
        """Fetch all fixtures for a competition season"""
        if self.mock_mode:
            return self._get_mock_fixtures()
        
        self.logger.info(f"Fetching fixtures for league {league_id}, season {season}")
        
        try:
            url = f"{self.BASE_URL}/fixtures"
            params = {
                'league': league_id,
                'season': season
            }
            
            response = self.client.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get('response'):
                fixtures = data['response']
                self.logger.info(f"Fetched {len(fixtures)} fixtures")
                return fixtures
            else:
                self.logger.warning("No fixtures found in API response")
                return []
                
        except Exception as e:
            self.logger.error(f"Failed to fetch fixtures: {e}")
            raise
    
    def fetch_team_injuries(self, team_id: int) -> List[Dict]:
        """Fetch injury list for a team"""
        if self.mock_mode:
            return []
        
        try:
            url = f"{self.BASE_URL}/injuries"
            params = {'team': team_id}
            
            response = self.client.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            return data.get('response', [])
            
        except Exception as e:
            self.logger.error(f"Failed to fetch injuries for team {team_id}: {e}")
            return []
    
    def _get_mock_fixtures(self) -> List[Dict]:
        """Generate mock fixture data for testing"""
        self.logger.info("Using mock data (API key not configured)")
        
        # Sample fixture structure
        mock_fixtures = [
            {
                'fixture': {
                    'id': 1000001,
                    'date': '2026-06-11T18:00:00+00:00',
                    'venue': {'name': 'Estadio Azteca', 'city': 'Mexico City'},
                    'status': {'long': 'Not Started'}
                },
                'league': {
                    'id': 1,
                    'name': 'World Cup',
                    'season': 2026,
                    'round': 'Group Stage - 1'
                },
                'teams': {
                    'home': {'id': 26, 'name': 'United States'},
                    'away': {'id': 27, 'name': 'Mexico'}
                },
                'goals': {'home': None, 'away': None},
                'score': {
                    'halftime': {'home': None, 'away': None},
                    'fulltime': {'home': None, 'away': None}
                }
            }
        ]
        
        return mock_fixtures
    
    def parse_fixtures_to_dataframe(self, fixtures: List[Dict]) -> pd.DataFrame:
        """Parse API fixtures into a clean DataFrame"""
        parsed_fixtures = []
        
        for fixture in fixtures:
            parsed = {
                'fixture_id': fixture['fixture']['id'],
                'match_date': fixture['fixture']['date'],
                'venue_name': fixture['fixture']['venue']['name'],
                'venue_city': fixture['fixture']['venue']['city'],
                'competition': fixture['league']['name'],
                'season': fixture['league']['season'],
                'round': fixture['league']['round'],
                'home_team_id': fixture['teams']['home']['id'],
                'home_team_name': fixture['teams']['home']['name'],
                'away_team_id': fixture['teams']['away']['id'],
                'away_team_name': fixture['teams']['away']['name'],
                'status': fixture['fixture']['status']['long'],
                'home_goals': fixture['goals']['home'],
                'away_goals': fixture['goals']['away'],
                'scraped_at': datetime.now()
            }
            parsed_fixtures.append(parsed)
        
        return pd.DataFrame(parsed_fixtures)
    
    def fetch_data(self) -> int:
        """Fetch fixtures and related data"""
        self.logger.info("Fetching World Cup 2026 fixtures...")
        
        # Fetch fixtures
        fixtures = self.retry_on_failure(
            lambda: self.fetch_fixtures(self.WC2026_LEAGUE_ID, self.WC2026_SEASON),
            max_retries=3,
            delay=5
        )
        
        if not fixtures:
            self.logger.warning("No fixtures retrieved")
            return 0
        
        # Parse to DataFrame
        df = self.parse_fixtures_to_dataframe(fixtures)
        
        # Save to bronze layer
        filename = f"fixtures_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        self.save_to_parquet(df, filename)
        
        return len(df)
    
    def __del__(self):
        """Clean up HTTP client"""
        if hasattr(self, 'client'):
            self.client.close()


def main():
    """Run API-Football connector standalone"""
    connector = APIFootballConnector()
    connector.run()


if __name__ == "__main__":
    main()
