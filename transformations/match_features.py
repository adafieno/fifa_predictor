"""
Gold Layer - Match Feature Generator
Combines team features, ELO ratings, venue data, and tactical profiles to create match-level predictions
"""

from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
import itertools
import sys

# Import tactical utilities
sys.path.append('data/raw/tactics')
from team_tactical_profiles import (
    get_team_tactics, get_formation_advantage, 
    get_style_advantage, get_tactical_mismatch_score
)


class MatchFeatureGenerator:
    """Generate match-level features for ML predictions"""
    
    def __init__(self):
        self.bronze_path = Path("data/bronze")
        self.silver_path = Path("data/silver")
        self.gold_path = Path("data/gold")
        self.gold_path.mkdir(parents=True, exist_ok=True)
        
        # Get latest files dynamically
        self.team_features_file = max(self.silver_path.glob("teams/team_features_*.parquet"))
        self.elo_file = max(self.silver_path.glob("matches/elo_ratings_*.parquet"))
        self.h2h_file = max(self.silver_path.glob("matches/head_to_head_*.parquet"))
        self.venues_file = max(self.bronze_path.glob("venues/*.parquet"))
        
        # Tactical profiles (optional - use default if not available)
        tactical_files = list(self.bronze_path.glob("tactics/*.parquet"))
        self.tactical_file = max(tactical_files) if tactical_files else None
    
    def load_data(self):
        """Load silver layer data"""
        print("Loading silver layer data...")
        
        self.teams = pd.read_parquet(self.team_features_file)
        self.elo = pd.read_parquet(self.elo_file)
        self.h2h = pd.read_parquet(self.h2h_file)
        self.venues = pd.read_parquet(self.venues_file)
        
        # Load tactical profiles if available
        if self.tactical_file:
            self.tactics = pd.read_parquet(self.tactical_file)
            print(f"  ✓ Tactical profiles: {len(self.tactics)} teams")
        else:
            self.tactics = None
            print(f"  ⚠ Tactical profiles: Not available (using defaults)")
        
        print(f"  ✓ Team features: {len(self.teams)} teams")
        print(f"  ✓ ELO ratings: {len(self.elo)} teams")
        print(f"  ✓ Head-to-head: {len(self.h2h):,} records")
        print(f"  ✓ Venues: {len(self.venues)} stadiums")
        
        # Merge ELO into team features
        self.teams = self.teams.merge(
            self.elo[['team_name', 'current_elo']],
            on='team_name',
            how='left'
        )
        
        # Fill missing ELO with default (1500)
        self.teams['current_elo'] = self.teams['current_elo'].fillna(1500)
        
        print(f"\n✓ Merged ELO into team features")
    
    def create_wc2026_team_list(self):
        """Get list of WC2026 qualified teams"""
        wc2026_teams = self.teams['team_name'].tolist()
        print(f"\nWC2026 qualified teams: {len(wc2026_teams)}")
        return wc2026_teams
    
    def generate_all_possible_matches(self):
        """Generate all possible match combinations for WC2026"""
        print("\nGenerating all possible match combinations...")
        
        wc2026_teams = self.create_wc2026_team_list()
        
        matches = []
        for team1, team2 in itertools.combinations(wc2026_teams, 2):
            matches.append({
                'team_1': team1,
                'team_2': team2,
            })
        
        self.possible_matches = pd.DataFrame(matches)
        
        print(f"  ✓ Generated {len(self.possible_matches):,} possible match pairs")
        
        return self.possible_matches
    
    def add_team_features(self):
        """Add team features for both teams in each match"""
        print("\nAdding team features to matches...")
        
        df = self.possible_matches.copy()
        
        # Team 1 features
        df = df.merge(
            self.teams.add_suffix('_team1'),
            left_on='team_1',
            right_on='team_name_team1',
            how='left'
        )
        
        # Team 2 features
        df = df.merge(
            self.teams.add_suffix('_team2'),
            left_on='team_2',
            right_on='team_name_team2',
            how='left'
        )
        
        print(f"  ✓ Added features: {len(df.columns)} total columns")
        
        self.matches_with_features = df
        return df
    
    def add_head_to_head_features(self):
        """Add historical head-to-head records"""
        print("\nAdding head-to-head features...")
        
        df = self.matches_with_features.copy()
        
        # Merge h2h (handle both orderings)
        df = df.merge(
            self.h2h,
            left_on=['team_1', 'team_2'],
            right_on=['team_1', 'team_2'],
            how='left'
        )
        
        # Fill NaN for teams with no history
        h2h_cols = ['matches_played', 'team_1_wins', 'team_2_wins', 'draws', 
                    'team_1_goals', 'team_2_goals', 'team_1_win_pct']
        df[h2h_cols] = df[h2h_cols].fillna(0)
        
        print(f"  ✓ Added head-to-head records")
        print(f"    {(df['matches_played'] > 0).sum():,} match pairs have historical data")
        
        self.matches_with_h2h = df
        return df
    
    def engineer_match_features(self):
        """Create match-level derived features"""
        print("\nEngineering match-level features...")
        
        df = self.matches_with_h2h.copy()
        
        # ELO difference
        df['elo_diff'] = df['current_elo_team1'] - df['current_elo_team2']
        df['elo_diff_abs'] = abs(df['elo_diff'])
        
        # Win probability based on ELO (home advantage not yet assigned)
        df['team1_win_prob_elo'] = 1 / (1 + 10**((-df['elo_diff']) / 400))
        
        # FIFA ranking difference
        df['fifa_rank_diff'] = df['rank_team1'] - df['rank_team2']
        
        # Squad value ratio
        df['squad_value_ratio'] = df['squad_value_millions_eur_team1'] / \
                                  (df['squad_value_millions_eur_team2'] + 1)  # Avoid div by 0
        
        # Form difference
        df['win_pct_diff'] = df['win_pct_team1'] - df['win_pct_team2']
        df['goal_diff_diff'] = df['avg_goal_diff_team1'] - df['avg_goal_diff_team2']
        
        # Attack vs Defense matchup
        df['team1_attack_vs_team2_defense'] = df['attack_strength_team1'] - df['defense_strength_team2']
        df['team2_attack_vs_team1_defense'] = df['attack_strength_team2'] - df['defense_strength_team1']
        
        # Strength composite difference
        df['strength_diff'] = df['strength_composite_team1'] - df['strength_composite_team2']
        
        # Economic power difference
        df['economic_diff'] = df['economic_power_team1'] - df['economic_power_team2']
        
        # Experience factor (matches played)
        df['experience_diff'] = df['matches_played_team1'] - df['matches_played_team2']
        
        print(f"  ✓ Added {11} match-level features")
        
        self.gold_matches = df
        return df
    
    def add_tactical_features(self):
        """Add tactical features for both teams and tactical matchup scores"""
        print("\nAdding tactical features...")
        
        df = self.gold_matches.copy()
        
        # Initialize tactical feature columns (expanded set)
        tactical_cols = [
            'formation', 'play_style', 'possession_pct', 'pressing_intensity_numeric',
            'defensive_line_numeric', 'width_of_play_numeric', 'build_up_speed_numeric',
            'avg_crosses_per_game', 'set_piece_effectiveness', 'counter_attack_threat', 
            'tactical_discipline', 'formation_flexibility'
        ]
        
        # Add features for both teams
        for col in tactical_cols:
            df[f'{col}_team1'] = None
            df[f'{col}_team2'] = None
        
        # Matchup features
        df['formation_advantage'] = 0.0
        df['style_advantage'] = 0.0
        df['tactical_mismatch_score'] = 0.0
        df['possession_differential'] = 0.0
        df['discipline_differential'] = 0.0
        df['counter_threat_differential'] = 0.0
        df['defensive_line_differential'] = 0.0
        df['width_differential'] = 0.0
        df['crosses_differential'] = 0.0
        df['flexibility_differential'] = 0.0
        
        # Encoding maps
        pressing_map = {'low': 1, 'medium': 2, 'high': 3}
        defensive_line_map = {'deep': 1, 'medium': 2, 'high': 3}
        width_map = {'narrow': 1, 'balanced': 2, 'wide': 3}
        speed_map = {'direct': 1, 'controlled': 2, 'fast': 3}
        
        # Populate tactical features for each match
        for idx, row in df.iterrows():
            team1_tactics = get_team_tactics(row['team_1'])
            team2_tactics = get_team_tactics(row['team_2'])
            
            # Team 1 features
            df.at[idx, 'formation_team1'] = team1_tactics['primary_formation']
            df.at[idx, 'play_style_team1'] = team1_tactics['play_style']
            df.at[idx, 'possession_pct_team1'] = team1_tactics['possession_pct']
            df.at[idx, 'pressing_intensity_numeric_team1'] = pressing_map.get(team1_tactics['pressing_intensity'], 2)
            df.at[idx, 'defensive_line_numeric_team1'] = defensive_line_map.get(team1_tactics['defensive_line'], 2)
            df.at[idx, 'width_of_play_numeric_team1'] = width_map.get(team1_tactics['width_of_play'], 2)
            df.at[idx, 'build_up_speed_numeric_team1'] = speed_map.get(team1_tactics['build_up_speed'], 2)
            df.at[idx, 'avg_crosses_per_game_team1'] = team1_tactics['avg_crosses_per_game']
            df.at[idx, 'set_piece_effectiveness_team1'] = team1_tactics['set_piece_effectiveness']
            df.at[idx, 'counter_attack_threat_team1'] = team1_tactics['counter_attack_threat']
            df.at[idx, 'tactical_discipline_team1'] = team1_tactics['tactical_discipline']
            df.at[idx, 'formation_flexibility_team1'] = team1_tactics['formation_flexibility']
            
            # Team 2 features
            df.at[idx, 'formation_team2'] = team2_tactics['primary_formation']
            df.at[idx, 'play_style_team2'] = team2_tactics['play_style']
            df.at[idx, 'possession_pct_team2'] = team2_tactics['possession_pct']
            df.at[idx, 'pressing_intensity_numeric_team2'] = pressing_map.get(team2_tactics['pressing_intensity'], 2)
            df.at[idx, 'defensive_line_numeric_team2'] = defensive_line_map.get(team2_tactics['defensive_line'], 2)
            df.at[idx, 'width_of_play_numeric_team2'] = width_map.get(team2_tactics['width_of_play'], 2)
            df.at[idx, 'build_up_speed_numeric_team2'] = speed_map.get(team2_tactics['build_up_speed'], 2)
            df.at[idx, 'avg_crosses_per_game_team2'] = team2_tactics['avg_crosses_per_game']
            df.at[idx, 'set_piece_effectiveness_team2'] = team2_tactics['set_piece_effectiveness']
            df.at[idx, 'counter_attack_threat_team2'] = team2_tactics['counter_attack_threat']
            df.at[idx, 'tactical_discipline_team2'] = team2_tactics['tactical_discipline']
            df.at[idx, 'formation_flexibility_team2'] = team2_tactics['formation_flexibility']
            
            # Matchup features
            df.at[idx, 'formation_advantage'] = get_formation_advantage(
                team1_tactics['primary_formation'],
                team2_tactics['primary_formation']
            )
            df.at[idx, 'style_advantage'] = get_style_advantage(
                team1_tactics['play_style'],
                team2_tactics['play_style']
            )
            df.at[idx, 'tactical_mismatch_score'] = get_tactical_mismatch_score(team1_tactics, team2_tactics)
            
            # Differential features
            df.at[idx, 'possession_differential'] = team1_tactics['possession_pct'] - team2_tactics['possession_pct']
            df.at[idx, 'discipline_differential'] = team1_tactics['tactical_discipline'] - team2_tactics['tactical_discipline']
            df.at[idx, 'counter_threat_differential'] = team1_tactics['counter_attack_threat'] - team2_tactics['counter_attack_threat']
            df.at[idx, 'defensive_line_differential'] = defensive_line_map.get(team1_tactics['defensive_line'], 2) - defensive_line_map.get(team2_tactics['defensive_line'], 2)
            df.at[idx, 'width_differential'] = width_map.get(team1_tactics['width_of_play'], 2) - width_map.get(team2_tactics['width_of_play'], 2)
            df.at[idx, 'crosses_differential'] = team1_tactics['avg_crosses_per_game'] - team2_tactics['avg_crosses_per_game']
            df.at[idx, 'flexibility_differential'] = team1_tactics['formation_flexibility'] - team2_tactics['formation_flexibility']
        
        print(f"  ✓ Added 34 tactical features (24 team + 10 matchup/differential)")
        
        self.matches_with_tactics = df
        return df
    
    def add_venue_scenarios(self):
        """Generate matches for each venue (altitude adjustment)"""
        print("\nGenerating venue-specific scenarios...")
        
        venue_matches = []
        
        # Use matches with tactical features if available
        matches_df = self.matches_with_tactics if hasattr(self, 'matches_with_tactics') else self.gold_matches
        
        for _, venue in self.venues.iterrows():
            for _, match in matches_df.iterrows():
                match_dict = match.to_dict()
                
                # Add venue info
                match_dict['venue_name'] = venue['stadium_name']
                match_dict['venue_city'] = venue['city']
                match_dict['venue_country'] = venue['country']
                match_dict['altitude_meters'] = venue['altitude_meters']
                match_dict['altitude_category'] = venue['altitude_category']
                match_dict['venue_capacity'] = venue['capacity']
                match_dict['climate_zone'] = venue['climate_zone']
                
                # Home advantage factor
                if venue['country'] == match['team_name_team1']:
                    match_dict['team1_home_advantage'] = 1.0
                    match_dict['team2_home_advantage'] = 0.0
                elif venue['country'] == match['team_name_team2']:
                    match_dict['team1_home_advantage'] = 0.0
                    match_dict['team2_home_advantage'] = 1.0
                else:
                    match_dict['team1_home_advantage'] = 0.0
                    match_dict['team2_home_advantage'] = 0.0
                
                # Altitude adjustment (high altitude favors teams with stamina)
                altitude_penalty = 0
                if venue['altitude_meters'] > 2000:
                    altitude_penalty = 0.15
                elif venue['altitude_meters'] > 1500:
                    altitude_penalty = 0.10
                elif venue['altitude_meters'] > 1000:
                    altitude_penalty = 0.05
                
                match_dict['altitude_penalty'] = altitude_penalty
                
                # Adjust win probability for home advantage and altitude
                home_advantage_boost = 100  # ELO points
                adjusted_elo_diff = match['elo_diff']
                
                if match_dict['team1_home_advantage'] == 1.0:
                    adjusted_elo_diff += home_advantage_boost
                elif match_dict['team2_home_advantage'] == 1.0:
                    adjusted_elo_diff -= home_advantage_boost
                
                match_dict['adjusted_elo_diff'] = adjusted_elo_diff
                match_dict['team1_win_prob_adjusted'] = 1 / (1 + 10**((-adjusted_elo_diff) / 400))
                
                venue_matches.append(match_dict)
        
        self.gold_with_venues = pd.DataFrame(venue_matches)
        
        print(f"  ✓ Generated {len(self.gold_with_venues):,} match-venue combinations")
        print(f"    ({len(self.gold_matches):,} matches × {len(self.venues)} venues)")
        
        return self.gold_with_venues
    
    def select_key_features(self):
        """Select only the most important features for modeling"""
        key_features = [
            # Match identifier
            'team_1', 'team_2', 'venue_name', 'venue_city', 'venue_country',
            
            # ELO features
            'current_elo_team1', 'current_elo_team2', 'elo_diff', 'adjusted_elo_diff',
            'team1_win_prob_elo', 'team1_win_prob_adjusted',
            
            # FIFA rankings
            'rank_team1', 'rank_team2', 'fifa_rank_diff',
            'fifa_points_team1', 'fifa_points_team2',
            
            # Team strength
            'strength_composite_team1', 'strength_composite_team2', 'strength_diff',
            'squad_value_millions_eur_team1', 'squad_value_millions_eur_team2', 'squad_value_ratio',
            
            # Recent form
            'win_pct_team1', 'win_pct_team2', 'win_pct_diff',
            'points_per_game_team1', 'points_per_game_team2',
            
            # Attack/Defense
            'attack_strength_team1', 'attack_strength_team2',
            'defense_strength_team1', 'defense_strength_team2',
            'team1_attack_vs_team2_defense', 'team2_attack_vs_team1_defense',
            
            # Head-to-head
            'matches_played', 'team_1_wins', 'team_2_wins', 'draws', 'team_1_win_pct',
            
            # Venue factors
            'altitude_meters', 'altitude_category', 'altitude_penalty',
            'team1_home_advantage', 'team2_home_advantage',
            
            # Team cohesion (chemistry/dressing room harmony)
            'team_cohesion_score_team1', 'team_cohesion_score_team2',
            
            # Economic
            'gdp_per_capita_team1', 'gdp_per_capita_team2', 'economic_diff',
            
            # Tactical features (expanded)
            'possession_pct_team1', 'possession_pct_team2', 'possession_differential',
            'pressing_intensity_numeric_team1', 'pressing_intensity_numeric_team2',
            'defensive_line_numeric_team1', 'defensive_line_numeric_team2', 'defensive_line_differential',
            'width_of_play_numeric_team1', 'width_of_play_numeric_team2', 'width_differential',
            'build_up_speed_numeric_team1', 'build_up_speed_numeric_team2',
            'avg_crosses_per_game_team1', 'avg_crosses_per_game_team2', 'crosses_differential',
            'set_piece_effectiveness_team1', 'set_piece_effectiveness_team2',
            'counter_attack_threat_team1', 'counter_attack_threat_team2', 'counter_threat_differential',
            'tactical_discipline_team1', 'tactical_discipline_team2', 'discipline_differential',
            'formation_flexibility_team1', 'formation_flexibility_team2', 'flexibility_differential',
            'formation_advantage', 'style_advantage', 'tactical_mismatch_score',
        ]
        
        self.gold_final = self.gold_with_venues[key_features].copy()
        
        print(f"\n✓ Selected {len(key_features)} key features for modeling")
        
        return self.gold_final
    
    def save_gold_layer(self):
        """Save gold layer to parquet"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save full feature set
        output_file = self.gold_path / f"match_features_{timestamp}.parquet"
        self.gold_final.to_parquet(output_file, index=False, compression='snappy')
        
        print(f"\n✓ Saved gold layer: {output_file}")
        print(f"  Dimensions: {self.gold_final.shape}")
        print(f"  Memory: {self.gold_final.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
        
        return output_file
    
    def generate_summary(self):
        """Print summary statistics"""
        print("\n" + "="*70)
        print("GOLD LAYER - MATCH FEATURES SUMMARY")
        print("="*70)
        
        print(f"\n📊 Dataset Overview:")
        print(f"  • Total match-venue combinations: {len(self.gold_final):,}")
        print(f"  • Unique match pairs: {len(self.gold_final[['team_1', 'team_2']].drop_duplicates()):,}")
        print(f"  • Feature count: {len(self.gold_final.columns)}")
        
        print(f"\n🏟️ Venue Distribution:")
        print(self.gold_final['venue_city'].value_counts().head(10).to_string())
        
        print(f"\n⚖️ Match Competitiveness:")
        self.gold_final['competitiveness'] = 1 - abs(self.gold_final['team1_win_prob_adjusted'] - 0.5) * 2
        comp_bins = pd.cut(
            self.gold_final['competitiveness'],
            bins=[0, 0.3, 0.6, 0.85, 1.0],
            labels=['Mismatch', 'Moderate', 'Competitive', 'Very Close']
        )
        print(comp_bins.value_counts().to_string())
        
        print(f"\n🏔️ High-Altitude Matches:")
        high_alt = self.gold_final[self.gold_final['altitude_meters'] > 1500]
        print(f"  {len(high_alt):,} matches at >1500m altitude")
        
        print(f"\n🏠 Home Advantage Distribution:")
        home_matches = self.gold_final[
            (self.gold_final['team1_home_advantage'] == 1.0) | 
            (self.gold_final['team2_home_advantage'] == 1.0)
        ]
        print(f"  {len(home_matches):,} matches with home advantage ({len(home_matches)/len(self.gold_final)*100:.1f}%)")
        
        print("\n" + "="*70)
    
    def run(self):
        """Execute full gold layer generation"""
        self.load_data()
        self.generate_all_possible_matches()
        self.add_team_features()
        self.add_head_to_head_features()
        self.engineer_match_features()
        self.add_tactical_features()  # NEW: Add tactical features
        self.add_venue_scenarios()
        self.select_key_features()
        self.generate_summary()
        output_file = self.save_gold_layer()
        
        return output_file


def main():
    """Run match feature generator"""
    generator = MatchFeatureGenerator()
    output_file = generator.run()
    print(f"\n✅ Gold layer generation complete: {output_file.name}")


if __name__ == "__main__":
    main()
