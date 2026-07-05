"""
Player League Quality Connector
Maps team squads to league quality based on where players compete
"""

from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from connectors.base_connector import BaseConnector


class PlayerLeagueQualityConnector(BaseConnector):
    """
    Estimates team quality based on leagues where players compete.
    Higher quality leagues (Premier League, La Liga, etc.) → stronger teams
    """
    
    # League quality rankings (1-10 scale, higher = better)
    LEAGUE_QUALITY = {
        # Tier 1: Elite leagues
        'Premier League': 10.0,
        'La Liga': 9.8,
        'Bundesliga': 9.5,
        'Serie A': 9.3,
        'Ligue 1': 9.0,
        
        # Tier 2: Strong European leagues
        'Eredivisie': 8.0,
        'Primeira Liga': 7.8,
        'Belgian Pro League': 7.5,
        'Russian Premier League': 7.3,
        'Turkish Super Lig': 7.2,
        'Austrian Bundesliga': 7.0,
        'Swiss Super League': 6.8,
        'Scottish Premiership': 6.5,
        
        # Tier 3: Mid-tier leagues
        'MLS': 6.5,
        'Saudi Pro League': 6.3,
        'Argentine Primera': 6.0,
        'Brazilian Serie A': 6.0,
        'Mexican Liga MX': 5.8,
        'Ukrainian Premier League': 5.5,
        'Norwegian Eliteserien': 5.3,
        'Danish Superliga': 5.2,
        'Greek Super League': 5.0,
        
        # Tier 4: Developing leagues
        'J1 League': 5.5,
        'K League': 5.3,
        'Chinese Super League': 5.0,
        'Egyptian Premier League': 4.5,
        'Moroccan Botola': 4.3,
        'South African Premier': 4.0,
        'Qatari Stars League': 4.5,
        'UAE Pro League': 4.3,
        'Indian Super League': 3.5,
        'Other': 3.0,
    }
    
    # Estimated league distribution for WC2026 teams
    # Based on typical squad composition patterns
    TEAM_LEAGUE_DISTRIBUTIONS = {
        # Elite teams: majority in top 5 leagues
        'England': {
            'Premier League': 0.85, 'La Liga': 0.05, 'Bundesliga': 0.04, 'Serie A': 0.03, 'Ligue 1': 0.03
        },
        'France': {
            'Ligue 1': 0.40, 'Premier League': 0.25, 'La Liga': 0.15, 'Bundesliga': 0.10, 'Serie A': 0.10
        },
        'Brazil': {
            'Premier League': 0.35, 'La Liga': 0.25, 'Serie A': 0.15, 'Ligue 1': 0.10, 'Brazilian Serie A': 0.15
        },
        'Spain': {
            'La Liga': 0.75, 'Premier League': 0.12, 'Bundesliga': 0.05, 'Serie A': 0.05, 'Ligue 1': 0.03
        },
        'Argentina': {
            'Premier League': 0.25, 'La Liga': 0.20, 'Serie A': 0.20, 'Ligue 1': 0.15, 'Argentine Primera': 0.20
        },
        'Portugal': {
            'Primeira Liga': 0.50, 'Premier League': 0.20, 'La Liga': 0.12, 'Ligue 1': 0.10, 'Serie A': 0.08
        },
        'Germany': {
            'Bundesliga': 0.70, 'Premier League': 0.15, 'La Liga': 0.07, 'Serie A': 0.05, 'Ligue 1': 0.03
        },
        'Netherlands': {
            'Eredivisie': 0.45, 'Premier League': 0.20, 'Bundesliga': 0.12, 'Serie A': 0.12, 'La Liga': 0.11
        },
        'Belgium': {
            'Belgian Pro League': 0.40, 'Premier League': 0.25, 'La Liga': 0.12, 'Bundesliga': 0.12, 'Serie A': 0.11
        },
        'Croatia': {
            'Serie A': 0.30, 'Bundesliga': 0.20, 'Premier League': 0.15, 'La Liga': 0.15, 'Other': 0.20
        },
        
        # Strong teams: mix of top leagues and domestic
        'Uruguay': {
            'La Liga': 0.35, 'Serie A': 0.25, 'Premier League': 0.15, 'Ligue 1': 0.10, 'Argentine Primera': 0.15
        },
        'Colombia': {
            'Premier League': 0.25, 'La Liga': 0.20, 'Serie A': 0.15, 'Ligue 1': 0.15, 'MLS': 0.25
        },
        'United States': {
            'MLS': 0.55, 'Premier League': 0.20, 'Bundesliga': 0.10, 'Serie A': 0.08, 'Other': 0.07
        },
        'Mexico': {
            'Mexican Liga MX': 0.60, 'La Liga': 0.15, 'Premier League': 0.10, 'MLS': 0.10, 'Other': 0.05
        },
        'Switzerland': {
            'Swiss Super League': 0.45, 'Bundesliga': 0.25, 'Premier League': 0.12, 'Serie A': 0.10, 'La Liga': 0.08
        },
        'Poland': {
            'Serie A': 0.30, 'Bundesliga': 0.25, 'La Liga': 0.15, 'Premier League': 0.15, 'Other': 0.15
        },
        'Austria': {
            'Austrian Bundesliga': 0.55, 'Bundesliga': 0.25, 'Premier League': 0.10, 'Serie A': 0.07, 'Other': 0.03
        },
        'Turkey': {
            'Turkish Super Lig': 0.65, 'Premier League': 0.12, 'La Liga': 0.10, 'Bundesliga': 0.08, 'Serie A': 0.05
        },
        'Morocco': {
            'La Liga': 0.30, 'Ligue 1': 0.25, 'Moroccan Botola': 0.20, 'Premier League': 0.12, 'Turkish Super Lig': 0.13
        },
        'Senegal': {
            'Ligue 1': 0.40, 'Premier League': 0.20, 'La Liga': 0.15, 'Serie A': 0.10, 'Turkish Super Lig': 0.15
        },
        'Algeria': {
            'Ligue 1': 0.45, 'La Liga': 0.20, 'Turkish Super Lig': 0.15, 'Qatari Stars League': 0.10, 'Other': 0.10
        },
        'Japan': {
            'J1 League': 0.50, 'Bundesliga': 0.20, 'Premier League': 0.12, 'La Liga': 0.10, 'Serie A': 0.08
        },
        'South Korea': {
            'K League': 0.45, 'Premier League': 0.25, 'Bundesliga': 0.12, 'La Liga': 0.10, 'Serie A': 0.08
        },
        'Iran': {
            'Premier League': 0.20, 'La Liga': 0.15, 'Belgian Pro League': 0.15, 'Qatari Stars League': 0.20, 'Other': 0.30
        },
        
        # Developing teams: mostly domestic leagues
        'Canada': {
            'MLS': 0.65, 'Premier League': 0.12, 'Ligue 1': 0.08, 'Bundesliga': 0.07, 'Other': 0.08
        },
        'Costa Rica': {
            'MLS': 0.40, 'Mexican Liga MX': 0.25, 'La Liga': 0.15, 'Other': 0.20
        },
        'Panama': {
            'MLS': 0.40, 'Mexican Liga MX': 0.30, 'Other': 0.30
        },
        'Jamaica': {
            'MLS': 0.45, 'Premier League': 0.15, 'Other': 0.40
        },
        'Ecuador': {
            'MLS': 0.35, 'La Liga': 0.20, 'Mexican Liga MX': 0.15, 'Argentine Primera': 0.15, 'Other': 0.15
        },
        'Paraguay': {
            'Argentine Primera': 0.40, 'Mexican Liga MX': 0.20, 'Brazilian Serie A': 0.15, 'MLS': 0.15, 'Other': 0.10
        },
        'Venezuela': {
            'MLS': 0.35, 'Argentine Primera': 0.20, 'Mexican Liga MX': 0.20, 'Other': 0.25
        },
        'Peru': {
            'Mexican Liga MX': 0.30, 'MLS': 0.25, 'Argentine Primera': 0.20, 'Brazilian Serie A': 0.15, 'Other': 0.10
        },
        'Scotland': {
            'Scottish Premiership': 0.60, 'Premier League': 0.25, 'Other': 0.15
        },
        'Norway': {
            'Norwegian Eliteserien': 0.50, 'Premier League': 0.20, 'Bundesliga': 0.12, 'La Liga': 0.10, 'Serie A': 0.08
        },
        'Wales': {
            'Premier League': 0.35, 'Scottish Premiership': 0.20, 'Other': 0.45
        },
        'Republic of Ireland': {
            'Premier League': 0.40, 'Scottish Premiership': 0.20, 'Other': 0.40
        },
        'Nigeria': {
            'Premier League': 0.20, 'Turkish Super Lig': 0.18, 'Serie A': 0.15, 'Ligue 1': 0.15, 'Other': 0.32
        },
        'Ghana': {
            'Premier League': 0.18, 'Serie A': 0.15, 'Ligue 1': 0.15, 'Turkish Super Lig': 0.15, 'Other': 0.37
        },
        'Cameroon': {
            'Ligue 1': 0.30, 'Turkish Super Lig': 0.15, 'Saudi Pro League': 0.15, 'Other': 0.40
        },
        'Tunisia': {
            'Ligue 1': 0.25, 'Turkish Super Lig': 0.20, 'Saudi Pro League': 0.15, 'Other': 0.40
        },
        'Egypt': {
            'Egyptian Premier League': 0.40, 'Turkish Super Lig': 0.20, 'Saudi Pro League': 0.15, 'Other': 0.25
        },
        'South Africa': {
            'South African Premier': 0.50, 'Belgian Pro League': 0.15, 'Other': 0.35
        },
        'DR Congo': {
            'Ligue 1': 0.30, 'Turkish Super Lig': 0.20, 'Other': 0.50
        },
        'Burkina Faso': {
            'Ligue 1': 0.25, 'Belgian Pro League': 0.20, 'Other': 0.55
        },
        'Mali': {
            'Ligue 1': 0.28, 'Belgian Pro League': 0.18, 'Other': 0.54
        },
        'Mozambique': {
            'South African Premier': 0.40, 'Primeira Liga': 0.20, 'Other': 0.40
        },
        'Angola': {
            'Primeira Liga': 0.35, 'Ligue 1': 0.20, 'Other': 0.45
        },
        'New Zealand': {
            'MLS': 0.25, 'Scottish Premiership': 0.15, 'Other': 0.60
        },
        'Australia': {
            'Premier League': 0.20, 'Scottish Premiership': 0.15, 'MLS': 0.15, 'Other': 0.50
        },
        'China': {
            'Chinese Super League': 0.65, 'Premier League': 0.12, 'Bundesliga': 0.10, 'Other': 0.13
        },
        'Saudi Arabia': {
            'Saudi Pro League': 0.75, 'La Liga': 0.10, 'Premier League': 0.08, 'Other': 0.07
        },
        'Qatar': {
            'Qatari Stars League': 0.70, 'La Liga': 0.12, 'Premier League': 0.10, 'Other': 0.08
        },
        'UAE': {
            'UAE Pro League': 0.65, 'Saudi Pro League': 0.15, 'Other': 0.20
        },
        'Iraq': {
            'Qatari Stars League': 0.30, 'Saudi Pro League': 0.25, 'Other': 0.45
        },
        'Jordan': {
            'Qatari Stars League': 0.30, 'Saudi Pro League': 0.20, 'Other': 0.50
        },
        'Uzbekistan': {
            'Russian Premier League': 0.30, 'Other': 0.70
        },
        'India': {
            'Indian Super League': 0.80, 'Other': 0.20
        },
        'Thailand': {
            'J1 League': 0.25, 'Belgian Pro League': 0.15, 'Other': 0.60
        },
        'Indonesia': {
            'Eredivisie': 0.20, 'Belgian Pro League': 0.15, 'Other': 0.65
        },
        'Curacao': {
            'Eredivisie': 0.30, 'MLS': 0.20, 'Other': 0.50
        },
        'Haiti': {
            'MLS': 0.35, 'Mexican Liga MX': 0.20, 'Ligue 1': 0.15, 'Other': 0.30
        },
        'Nicaragua': {
            'MLS': 0.30, 'Mexican Liga MX': 0.30, 'Other': 0.40
        },
        'Cape Verde': {
            'Primeira Liga': 0.35, 'Ligue 1': 0.20, 'Other': 0.45
        },
    }
    
    def __init__(self):
        super().__init__(
            name="player_league_quality",
            bronze_path="data/bronze/player_league_quality"
        )
    
    def calculate_team_league_quality(self, team: str) -> Dict:
        """Calculate average league quality for a team's squad"""
        distribution = self.TEAM_LEAGUE_DISTRIBUTIONS.get(team, {'Other': 1.0})
        
        # Calculate weighted average league quality
        avg_quality = sum(
            self.LEAGUE_QUALITY.get(league, 3.0) * proportion
            for league, proportion in distribution.items()
        )
        
        # Calculate league diversity (higher = more international squad)
        league_diversity = 1.0 - max(distribution.values())  # 1 - max proportion
        
        # Dominant league (where most players compete)
        dominant_league = max(distribution.items(), key=lambda x: x[1])[0]
        dominant_proportion = distribution[dominant_league]
        
        # Top 5 leagues proportion (elite competition exposure)
        top5_leagues = ['Premier League', 'La Liga', 'Bundesliga', 'Serie A', 'Ligue 1']
        top5_proportion = sum(
            distribution.get(league, 0.0) for league in top5_leagues
        )
        
        return {
            'team_name': team,
            'avg_league_quality': round(avg_quality, 2),
            'league_diversity': round(league_diversity, 2),
            'dominant_league': dominant_league,
            'dominant_league_proportion': round(dominant_proportion, 2),
            'top5_leagues_proportion': round(top5_proportion, 2),
            'league_quality_category': self._categorize_quality(avg_quality),
        }
    
    def _categorize_quality(self, quality: float) -> str:
        """Categorize league quality level"""
        if quality >= 9.0:
            return 'Elite'
        elif quality >= 7.5:
            return 'Strong'
        elif quality >= 6.0:
            return 'Mid-tier'
        elif quality >= 4.5:
            return 'Developing'
        else:
            return 'Emerging'
    
    def fetch_data(self) -> int:
        """Calculate league quality metrics for all WC2026 teams"""
        self.logger.info("Calculating player league quality metrics...")
        
        data = []
        for team in self.TEAM_LEAGUE_DISTRIBUTIONS.keys():
            metrics = self.calculate_team_league_quality(team)
            metrics['as_of_date'] = datetime.now().date()
            metrics['source'] = 'estimated_from_typical_distributions'
            data.append(metrics)
        
        df = pd.DataFrame(data)
        
        # Save to bronze layer
        filename = f"league_quality_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
        self.save_to_parquet(df, filename)
        
        self.logger.info(f"Calculated league quality for {len(df)} teams")
        self.logger.info(f"Average league quality: {df['avg_league_quality'].mean():.2f}")
        
        return len(df)


def main():
    """Run player league quality connector standalone"""
    connector = PlayerLeagueQualityConnector()
    connector.run()


if __name__ == "__main__":
    main()
