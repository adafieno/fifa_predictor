"""
Retrain the WC2026 production model with:
1. All competitive tournaments (2023-2026): WC qualifiers, Nations League, Euro, Copa América, etc.
2. Appropriate K-factors for each tournament type
3. Only WC2026 qualified teams (48 teams)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.production_model import WC2026Predictor

if __name__ == '__main__':
    print("\n" + "="*80)
    print("RETRAINING MODEL WITH ALL COMPETITIVE TOURNAMENTS")
    print("="*80)
    
    # Train model
    predictor = WC2026Predictor()
    predictor.train()
    
    # Print summary
    predictor.print_model_summary()
    
    # Save new model
    model_path = predictor.save_model(version='v3_competitive')
    
    print("\n" + "="*80)
    print("MODEL RETRAINING COMPLETE")
    print("="*80)
    print(f"\nNew model saved: {model_path}")
    print(f"Total teams with Elo ratings: {len(predictor.elo_ratings)}")
    print(f"WC2026 qualified teams: {len(predictor.qualified_teams_2026)}")
    
    # Show top 20 teams
    print("\n" + "="*80)
    print("TOP 20 WC2026 TEAMS BY ELO")
    print("="*80)
    
    for rank, (team, elo) in enumerate(predictor.get_top_teams(20, active_only=True), 1):
        print(f"{rank:2d}. {team:25s} {elo:7.1f}")
    
    # Check key teams
    print("\n" + "="*80)
    print("KEY TEAM RANKINGS")
    print("="*80)
    
    key_teams = ['Brazil', 'Argentina', 'Portugal', 'Spain', 'France', 'Germany', 
                 'Netherlands', 'England', 'Italy', 'Belgium']
    
    all_rankings = sorted(predictor.elo_ratings.items(), key=lambda x: x[1], reverse=True)
    
    for team in key_teams:
        elo = predictor.elo_ratings.get(team)
        if elo:
            rank = next((i for i, (t, e) in enumerate(all_rankings, 1) if t == team), None)
            print(f"  {rank:2d}. {team:20s} {elo:7.1f}")
        else:
            print(f"  --. {team:20s} (not qualified)")
    
    # Test predictions
    print("\n" + "="*80)
    print("DEMO PREDICTIONS")
    print("="*80)
    
    demo_matches = [
        ('Brazil', 'Argentina', 'group'),
        ('Portugal', 'Spain', 'group'),
        ('France', 'Germany', 'group'),
    ]
    
    for team1, team2, stage in demo_matches:
        pred = predictor.predict_match(team1, team2, stage, return_all=True)
        
        print(f"\n{team1} vs {team2} ({stage}):")
        print(f"  {team1}: Elo {pred['elo_team1']:.1f}, Cohesion {pred['cohesion_team1']:.2f}")
        print(f"  {team2}: Elo {pred['elo_team2']:.1f}, Cohesion {pred['cohesion_team2']:.2f}")
        probs = pred['probabilities']
        print(f"  Probabilities: {team1} Win={probs['team1_win']:.1%}, Draw={probs['draw']:.1%}, {team2} Win={probs['team1_loss']:.1%}")
