"""
Silver Layer - Team Features Transformer
Combines and normalizes team-level data from multiple bronze sources
"""

from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np


class TeamFeaturesTransformer:
    """Transform and combine team-level features from bronze layer"""
    
    def __init__(self):
        self.bronze_path = Path("data/bronze")
        self.silver_path = Path("data/silver/teams")
        self.silver_path.mkdir(parents=True, exist_ok=True)
        
        # Get latest data files (most recent by timestamp)
        self.fifa_file = max(self.bronze_path.glob("fifa_rankings/*.parquet"))
        self.wb_file = max(self.bronze_path.glob("worldbank/*.parquet"))
        self.form_file = max(self.bronze_path.glob("intl_matches/team_form_*.parquet"))
        self.squad_file = max(self.bronze_path.glob("squad_values/*.parquet"))
        
        # Add league quality if available
        league_files = list(self.bronze_path.glob("player_league_quality/*.parquet"))
        self.league_file = max(league_files) if league_files else None
        
        # Add REAL player roster data (Wikipedia-scraped)
        roster_files = list(self.bronze_path.glob("real_player_rosters/real_team_metrics_*.parquet"))
        self.roster_file = max(roster_files) if roster_files else None
        
        # Add head coach data (Wikipedia-scraped)
        coach_files = list(self.bronze_path.glob("head_coaches/head_coaches_*.parquet"))
        self.coach_file = max(coach_files) if coach_files else None
        
        # Add venue data for WC2026 home-field advantage
        venue_files = list(self.bronze_path.glob("venues/wc2026_venues_*.parquet"))
        self.venue_file = max(venue_files) if venue_files else None
        
        # Add team cohesion risk data (manual media research)
        cohesion_files = list(self.bronze_path.glob("cohesion/team_cohesion_risk_*.parquet"))
        self.cohesion_file = max(cohesion_files) if cohesion_files else None
    
    def load_bronze_data(self):
        """Load all team-level bronze data"""
        print("Loading bronze layer data...")
        
        self.fifa = pd.read_parquet(self.fifa_file)
        self.wb = pd.read_parquet(self.wb_file)
        self.form = pd.read_parquet(self.form_file)
        self.squad = pd.read_parquet(self.squad_file)
        
        print(f"  ✓ FIFA rankings: {len(self.fifa)} teams")
        print(f"  ✓ World Bank: {len(self.wb)} teams")
        print(f"  ✓ Team form: {len(self.form)} teams")
        print(f"  ✓ Squad values: {len(self.squad)} teams")
        
        if self.league_file:
            self.league_quality = pd.read_parquet(self.league_file)
            print(f"  ✓ League quality: {len(self.league_quality)} teams")
        else:
            self.league_quality = None
            print(f"  ⚠ League quality: not available")
        
        if self.roster_file:
            self.roster_metrics = pd.read_parquet(self.roster_file)
            print(f"  ✓ Player rosters: {len(self.roster_metrics)} teams")
        else:
            self.roster_metrics = None
            print(f"  ⚠ Player rosters: not available")
        
        if self.coach_file:
            self.coach_data = pd.read_parquet(self.coach_file)
            print(f"  ✓ Head coaches: {len(self.coach_data)} teams")
        else:
            self.coach_data = None
            print(f"  ⚠ Head coaches: not available")
        
        if self.venue_file:
            self.venue_data = pd.read_parquet(self.venue_file)
            print(f"  ✓ Venues: {len(self.venue_data)} stadiums")
        else:
            self.venue_data = None
            print(f"  ⚠ Venues: not available")
        
        if self.cohesion_file:
            self.cohesion_data = pd.read_parquet(self.cohesion_file)
            print(f"  ✓ Team cohesion: {len(self.cohesion_data)} teams")
        else:
            self.cohesion_data = None
            print(f"  ⚠ Team cohesion: not available")
    
    def normalize_team_names(self):
        """Ensure consistent team naming across all sources"""
        # World Bank uses country codes, others use full names
        # Map country_code to team_name for merging
        self.wb['team_name'] = self.wb['country_name']
        
        # Handle UK constituent nations
        self.wb.loc[self.wb['country_code'] == 'GBR_ENG', 'team_name'] = 'England'
        self.wb.loc[self.wb['country_code'] == 'GBR_SCO', 'team_name'] = 'Scotland'
        
        print(f"\n✓ Normalized team names across sources")
    
    def merge_team_data(self):
        """Merge all team data sources"""
        print("\nMerging team data sources...")
        
        # Start with FIFA rankings (all 48 teams)
        merged = self.fifa.copy()
        
        # Add World Bank data
        merged = merged.merge(
            self.wb[['team_name', 'gdp_per_capita', 'population']],
            on='team_name',
            how='left'
        )
        
        # Add team form
        merged = merged.merge(
            self.form[['team_name', 'matches_played', 'wins', 'draws', 'losses', 
                      'goals_for', 'goals_against', 'win_pct', 'avg_goals_for', 'avg_goals_against']],
            on='team_name',
            how='left'
        )
        
        # Add squad values
        merged = merged.merge(
            self.squad[['team_name', 'squad_value_millions_eur', 'squad_category', 'squad_value_rank']],
            on='team_name',
            how='left'
        )
        
        # Add league quality (if available)
        if self.league_quality is not None:
            merged = merged.merge(
                self.league_quality[['team_name', 'avg_league_quality', 'league_diversity', 
                                   'top5_leagues_proportion', 'dominant_league', 'league_quality_category']],
                on='team_name',
                how='left'
            )
        
        # Add player roster metrics (if available)
        if self.roster_metrics is not None:
            merged = merged.merge(
                self.roster_metrics[['team_name', 'injury_risk_score_mean', 'injury_risk_score_max',
                                   'age_mean', 'age_min', 'age_max', 'age_std',
                                   'international_caps_mean', 'international_caps_sum',
                                   'international_goals_sum', 'squad_size',
                                   'team_injury_risk_category', 'age_profile']],
                on='team_name',
                how='left'
            )
        
        # Add head coach data (if available)
        if self.coach_data is not None:
            merged = merged.merge(
                self.coach_data[['team_name', 'head_coach', 'coach_wc_appearances',
                               'coach_wc_best_result_numeric', 'coach_total_matches', 'coach_wins',
                               'coach_draws', 'coach_losses', 'coach_performance_score']],
                on='team_name',
                how='left'
            )
        
        # Add team cohesion risk scores (if available)
        if self.cohesion_data is not None:
            merged = merged.merge(
                self.cohesion_data[['team_name', 'team_cohesion_score', 'cohesion_risk_level']],
                on='team_name',
                how='left'
            )
        
        print(f"  ✓ Merged dataset: {len(merged)} teams × {len(merged.columns)} columns")
        
        self.merged = merged
        return merged
    
    def engineer_derived_features(self):
        """Create derived features from raw data"""
        print("\nEngineering derived features...")
        
        df = self.merged.copy()
        
        # Normalize FIFA points (0-1 scale)
        df['fifa_points_norm'] = (df['fifa_points'] - df['fifa_points'].min()) / \
                                 (df['fifa_points'].max() - df['fifa_points'].min())
        
        # Log transformations for skewed variables
        df['log_gdp_per_capita'] = np.log1p(df['gdp_per_capita'])
        df['log_population'] = np.log1p(df['population'])
        df['log_squad_value'] = np.log1p(df['squad_value_millions_eur'])
        
        # Goal differential
        df['goal_diff'] = df['goals_for'] - df['goals_against']
        df['avg_goal_diff'] = df['goal_diff'] / df['matches_played']
        
        # Offensive/Defensive strength
        df['attack_strength'] = df['avg_goals_for']
        df['defense_strength'] = 3.0 - df['avg_goals_against']  # Higher is better
        
        # Points per game (3 for win, 1 for draw)
        df['points'] = df['wins'] * 3 + df['draws']
        df['points_per_game'] = df['points'] / df['matches_played']
        
        # League quality features (if available)
        has_league_quality = 'avg_league_quality' in df.columns
        has_roster_data = 'age_mean' in df.columns
        
        if has_league_quality:
            # Normalize league quality to 0-1 scale
            df['league_quality_norm'] = (df['avg_league_quality'] - 3.0) / (10.0 - 3.0)
        
        if has_roster_data:
            # Injury risk (inverted - lower is better)
            df['injury_risk_norm'] = 1.0 - (df['injury_risk_score_mean'] / 100.0)
            
            # Age factor (peak at 26-28, declines at extremes)
            df['age_factor'] = 1.0 - abs(df['age_mean'] - 27.0) / 10.0
            df['age_factor'] = df['age_factor'].clip(0.5, 1.0)
            
            # Experience factor (more caps = better, normalized)
            df['experience_norm'] = df['international_caps_mean'] / df['international_caps_mean'].max()
        
        # Composite strength score WITH all available features
        if has_league_quality and has_roster_data:
            # Full model with league quality + roster data
            df['strength_composite'] = (
                df['fifa_points_norm'] * 0.20 +
                df['win_pct'] * 0.15 +
                (df['squad_value_rank'] / 48) * 0.15 +
                (df['points_per_game'] / 3.0) * 0.12 +
                df['league_quality_norm'] * 0.15 +
                df['injury_risk_norm'] * 0.10 +  # NEW: injury risk factor
                df['age_factor'] * 0.08 +         # NEW: optimal age factor
                df['experience_norm'] * 0.05      # NEW: experience factor
            )
        elif has_league_quality:
            # With league quality but no roster data
            df['strength_composite'] = (
                df['fifa_points_norm'] * 0.25 +
                df['win_pct'] * 0.20 +
                (df['squad_value_rank'] / 48) * 0.20 +
                (df['points_per_game'] / 3.0) * 0.15 +
                df['league_quality_norm'] * 0.20
            )
        else:
            # Original composite (no league quality or roster data)
            df['strength_composite'] = (
                df['fifa_points_norm'] * 0.30 +
                df['win_pct'] * 0.25 +
                (df['squad_value_rank'] / 48) * 0.25 +
                (df['points_per_game'] / 3.0) * 0.20
            )
        
        # Economic power index
        df['economic_power'] = df['log_gdp_per_capita'] * df['log_population']
        
        # Team classification based on multiple factors
        df['team_tier'] = pd.cut(
            df['strength_composite'],
            bins=[0, 0.3, 0.5, 0.7, 1.0],
            labels=['Tier 4', 'Tier 3', 'Tier 2', 'Tier 1']
        )
        
        print(f"  ✓ Added {len(df.columns) - len(self.merged.columns)} derived features")
        print(f"\nTeam distribution by tier:")
        print(df['team_tier'].value_counts().sort_index())
        
        self.transformed = df
        return df
    
    def add_home_field_advantage_features(self):
        """Add WC2026 home-field advantage features for host nations and venues"""
        print("\nAdding home-field advantage features...")
        
        df = self.transformed.copy()
        
        # Host nation flags (USA, Canada, Mexico all host WC2026)
        df['host_nation'] = df['team_name'].isin(['United States', 'Canada', 'Mexico']).astype(int)
        df['host_usa'] = (df['team_name'] == 'United States').astype(int)
        df['host_canada'] = (df['team_name'] == 'Canada').astype(int)
        df['host_mexico'] = (df['team_name'] == 'Mexico').astype(int)
        
        # Continental advantage (CONCACAF region)
        # Teams familiar with North American conditions, climate, and travel
        concacaf_teams = [
            'United States', 'Canada', 'Mexico', 'Panama', 'Haiti', 'Curaçao'
        ]
        df['concacaf_advantage'] = df['team_name'].isin(concacaf_teams).astype(int)
        
        # Regional advantage (Americas overall - South America + CONCACAF)
        americas_teams = concacaf_teams + [
            'Brazil', 'Argentina', 'Uruguay', 'Colombia', 'Ecuador', 'Paraguay'
        ]
        df['americas_advantage'] = df['team_name'].isin(americas_teams).astype(int)
        
        # Calculate average distance to venues (if country coordinates available)
        # For now, proxy with simple regional distance categories
        # 0 = Host nation (0 km), 1 = Americas (short), 2 = Europe (medium), 3 = Asia/Africa (far)
        df['travel_distance_category'] = 3  # Default: far
        df.loc[df['host_nation'] == 1, 'travel_distance_category'] = 0  # Host nations
        df.loc[df['americas_advantage'] == 1, 'travel_distance_category'] = 1  # Other Americas
        
        # Europe
        europe_teams = ['England', 'France', 'Spain', 'Germany', 'Portugal', 'Belgium', 
                       'Netherlands', 'Croatia', 'Italy', 'Switzerland', 'Austria', 
                       'Czech Republic', 'Norway', 'Scotland', 'Sweden', 'Turkey',
                       'Bosnia and Herzegovina']
        df.loc[df['team_name'].isin(europe_teams), 'travel_distance_category'] = 2
        
        # Normalized travel burden (0=home, 1=farthest)
        df['travel_burden_norm'] = df['travel_distance_category'] / 3.0
        
        # Combined home advantage score
        # Weighs host nation > CONCACAF > Americas > travel distance
        df['home_advantage_score'] = (
            df['host_nation'] * 1.0 +           # Full home advantage
            df['concacaf_advantage'] * 0.4 +    # Regional familiarity
            df['americas_advantage'] * 0.2 -    # Continental proximity
            df['travel_burden_norm'] * 0.3      # Travel fatigue penalty
        ).clip(0, 1.5)  # Max 1.5 for host nations
        
        # Summary stats
        host_teams = df[df['host_nation'] == 1]['team_name'].tolist()
        concacaf_teams_in_wc = df[df['concacaf_advantage'] == 1]['team_name'].tolist()
        
        print(f"  ✓ Host nations (3): {', '.join(host_teams)}")
        print(f"  ✓ CONCACAF teams ({len(concacaf_teams_in_wc)}): {len(concacaf_teams_in_wc)} teams")
        print(f"  ✓ Americas teams: {df['americas_advantage'].sum()} teams")
        print(f"\n  Home advantage score distribution:")
        print(f"    Mean: {df['home_advantage_score'].mean():.2f}")
        print(f"    Host nations: {df[df['host_nation']==1]['home_advantage_score'].mean():.2f}")
        print(f"    Non-hosts: {df[df['host_nation']==0]['home_advantage_score'].mean():.2f}")
        
        self.transformed = df
        return df
    
    def save_silver_layer(self):
        """Save transformed data to silver layer"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = self.silver_path / f"team_features_{timestamp}.parquet"
        
        self.transformed.to_parquet(output_file, index=False, compression='snappy')
        
        print(f"\n✓ Saved silver layer: {output_file}")
        print(f"  Dimensions: {self.transformed.shape}")
        
        return output_file
    
    def generate_summary_stats(self):
        """Print summary statistics"""
        print("\n" + "="*70)
        print("SILVER LAYER - TEAM FEATURES SUMMARY")
        print("="*70)
        
        print("\nTop 10 Teams by Composite Strength:")
        top10 = self.transformed.nlargest(10, 'strength_composite')[
            ['team_name', 'fifa_points', 'win_pct', 'squad_value_millions_eur', 
             'strength_composite', 'team_tier']
        ]
        print(top10.to_string(index=False))
        
        print("\n\nFeature Correlations with Win %:")
        correlations = self.transformed[[
            'win_pct', 'fifa_points', 'squad_value_millions_eur', 
            'gdp_per_capita', 'avg_goals_for', 'points_per_game'
        ]].corr()['win_pct'].sort_values(ascending=False)
        print(correlations.to_string())
        
        print("\n" + "="*70)
    
    def run(self):
        """Execute full transformation pipeline"""
        self.load_bronze_data()
        self.normalize_team_names()
        self.merge_team_data()
        self.engineer_derived_features()
        
        # Add WC2026 home-field advantage features if venue data available
        if self.venue_data is not None:
            self.add_home_field_advantage_features()
        else:
            print("\n⚠ Skipping home-field advantage features (venue data not available)")
        
        self.generate_summary_stats()
        output_file = self.save_silver_layer()
        
        return output_file


def main():
    """Run team features transformer"""
    transformer = TeamFeaturesTransformer()
    output_file = transformer.run()
    print(f"\n✅ Silver layer transformation complete: {output_file.name}")


if __name__ == "__main__":
    main()
