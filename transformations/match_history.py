"""
Silver Layer - Match History Transformer
Processes international matches to create historical features
"""

from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np


class MatchHistoryTransformer:
    """Transform match history into features for predictions"""
    
    def __init__(self):
        self.bronze_path = Path("data/bronze")
        self.silver_path = Path("data/silver/matches")
        self.silver_path.mkdir(parents=True, exist_ok=True)
        
        # Get latest matches file
        self.matches_file = max(self.bronze_path.glob("intl_matches/intl_matches_*.parquet"), 
                               key=lambda p: p.stem)
    
    def load_bronze_data(self):
        """Load match history from bronze layer"""
        print("Loading international match history...")
        
        self.matches = pd.read_parquet(self.matches_file)
        self.matches['date'] = pd.to_datetime(self.matches['date'])
        
        print(f"  ✓ Loaded {len(self.matches):,} matches (2018-2026)")
        print(f"  Date range: {self.matches['date'].min().date()} to {self.matches['date'].max().date()}")
    
    def calculate_elo_ratings(self, k_factor=32, initial_elo=1500):
        """Calculate ELO ratings for all teams based on match history"""
        print("\nCalculating ELO ratings...")
        
        # Get all unique teams
        teams = set(self.matches['home_team'].unique()) | set(self.matches['away_team'].unique())
        
        # Initialize ELO ratings
        elo_ratings = {team: initial_elo for team in teams}
        elo_history = []
        
        # Sort matches chronologically
        matches_sorted = self.matches.sort_values('date')
        
        for idx, match in matches_sorted.iterrows():
            home_team = match['home_team']
            away_team = match['away_team']
            home_score = match['home_score']
            away_score = match['away_score']
            
            # Get current ratings
            home_elo = elo_ratings.get(home_team, initial_elo)
            away_elo = elo_ratings.get(away_team, initial_elo)
            
            # Expected scores (home advantage: +100 ELO)
            home_advantage = 100 if not match.get('neutral', False) else 0
            expected_home = 1 / (1 + 10**((away_elo - home_elo - home_advantage) / 400))
            expected_away = 1 - expected_home
            
            # Actual result
            if home_score > away_score:
                actual_home, actual_away = 1.0, 0.0
            elif home_score < away_score:
                actual_home, actual_away = 0.0, 1.0
            else:
                actual_home, actual_away = 0.5, 0.5
            
            # Update ratings
            new_home_elo = home_elo + k_factor * (actual_home - expected_home)
            new_away_elo = away_elo + k_factor * (actual_away - expected_away)
            
            elo_ratings[home_team] = new_home_elo
            elo_ratings[away_team] = new_away_elo
            
            # Record history
            elo_history.append({
                'date': match['date'],
                'match_id': idx,
                'home_team': home_team,
                'away_team': away_team,
                'home_elo_before': home_elo,
                'away_elo_before': away_elo,
                'home_elo_after': new_home_elo,
                'away_elo_after': new_away_elo,
                'home_score': home_score,
                'away_score': away_score,
            })
        
        print(f"  ✓ Calculated ELO for {len(elo_ratings)} teams")
        
        # Convert to DataFrame
        self.elo_ratings = pd.DataFrame([
            {'team_name': team, 'current_elo': rating}
            for team, rating in elo_ratings.items()
        ]).sort_values('current_elo', ascending=False)
        
        self.elo_history = pd.DataFrame(elo_history)
        
        print(f"\nTop 10 teams by ELO rating:")
        print(self.elo_ratings.head(10).to_string(index=False))
        
        return self.elo_ratings
    
    def calculate_head_to_head(self):
        """Calculate head-to-head records between teams"""
        print("\nCalculating head-to-head records...")
        
        h2h_records = []
        
        # Get all unique team pairs
        teams = sorted(set(self.matches['home_team'].unique()) | 
                      set(self.matches['away_team'].unique()))
        
        for i, team1 in enumerate(teams):
            for team2 in teams[i+1:]:
                # Get matches between these teams
                matches = self.matches[
                    ((self.matches['home_team'] == team1) & (self.matches['away_team'] == team2)) |
                    ((self.matches['home_team'] == team2) & (self.matches['away_team'] == team1))
                ]
                
                if len(matches) == 0:
                    continue
                
                team1_wins = 0
                team2_wins = 0
                draws = 0
                team1_goals = 0
                team2_goals = 0
                
                for _, match in matches.iterrows():
                    if match['home_team'] == team1:
                        team1_goals += match['home_score']
                        team2_goals += match['away_score']
                        if match['home_score'] > match['away_score']:
                            team1_wins += 1
                        elif match['home_score'] < match['away_score']:
                            team2_wins += 1
                        else:
                            draws += 1
                    else:
                        team1_goals += match['away_score']
                        team2_goals += match['home_score']
                        if match['away_score'] > match['home_score']:
                            team1_wins += 1
                        elif match['away_score'] < match['home_score']:
                            team2_wins += 1
                        else:
                            draws += 1
                
                h2h_records.append({
                    'team_1': team1,
                    'team_2': team2,
                    'matches_played': len(matches),
                    'team_1_wins': team1_wins,
                    'team_2_wins': team2_wins,
                    'draws': draws,
                    'team_1_goals': team1_goals,
                    'team_2_goals': team2_goals,
                    'team_1_win_pct': team1_wins / len(matches) if len(matches) > 0 else 0,
                    'last_match_date': matches['date'].max(),
                })
        
        self.h2h_records = pd.DataFrame(h2h_records)
        
        print(f"  ✓ Created {len(self.h2h_records):,} head-to-head records")
        
        return self.h2h_records
    
    def save_silver_layer(self):
        """Save transformed match data to silver layer"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save ELO ratings
        elo_file = self.silver_path / f"elo_ratings_{timestamp}.parquet"
        self.elo_ratings.to_parquet(elo_file, index=False)
        print(f"\n✓ Saved ELO ratings: {elo_file.name}")
        
        # Save ELO history
        elo_hist_file = self.silver_path / f"elo_history_{timestamp}.parquet"
        self.elo_history.to_parquet(elo_hist_file, index=False)
        print(f"✓ Saved ELO history: {elo_hist_file.name}")
        
        # Save head-to-head records
        h2h_file = self.silver_path / f"head_to_head_{timestamp}.parquet"
        self.h2h_records.to_parquet(h2h_file, index=False)
        print(f"✓ Saved head-to-head: {h2h_file.name}")
        
        return elo_file, h2h_file
    
    def run(self):
        """Execute full transformation pipeline"""
        self.load_bronze_data()
        self.calculate_elo_ratings()
        self.calculate_head_to_head()
        output_files = self.save_silver_layer()
        
        return output_files


def main():
    """Run match history transformer"""
    transformer = MatchHistoryTransformer()
    output_files = transformer.run()
    print(f"\n✅ Match history transformation complete")


if __name__ == "__main__":
    main()
