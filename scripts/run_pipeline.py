"""
Master pipeline runner - executes full Bronze → Silver → Gold transformation
"""

import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformations.team_features import TeamFeaturesTransformer
from transformations.match_history import MatchHistoryTransformer
from transformations.match_features import MatchFeatureGenerator


def run_full_pipeline():
    """Execute complete feature engineering pipeline"""
    
    print("\n" + "="*80)
    print("FIFA WC2026 PREDICTOR - FEATURE ENGINEERING PIPELINE")
    print("="*80)
    print(f"\nStarted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Stage 1: Team Features
    print("\n" + "="*80)
    print("STAGE 1: TEAM FEATURES (Bronze → Silver)")
    print("="*80)
    
    team_transformer = TeamFeaturesTransformer()
    team_file = team_transformer.run()
    
    # Stage 2: Match History
    print("\n" + "="*80)
    print("STAGE 2: MATCH HISTORY (Bronze → Silver)")
    print("="*80)
    
    match_transformer = MatchHistoryTransformer()
    match_files = match_transformer.run()
    
    # Stage 3: Match Features
    print("\n" + "="*80)
    print("STAGE 3: MATCH FEATURES (Silver → Gold)")
    print("="*80)
    
    feature_generator = MatchFeatureGenerator()
    gold_file = feature_generator.run()
    
    # Summary
    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETE")
    print("="*80)
    
    print(f"\nGenerated files:")
    print(f"  • Team features: {team_file.name}")
    print(f"  • ELO ratings: {match_files[0].name}")
    print(f"  • Head-to-head: {match_files[1].name}")
    print(f"  • Match features: {gold_file.name}")
    
    print(f"\n🎯 Ready for model training!")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")


if __name__ == "__main__":
    run_full_pipeline()
