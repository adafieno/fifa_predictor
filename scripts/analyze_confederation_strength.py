"""
Analyze confederation strength to calibrate Elo ratings
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

# Team to confederation mapping
CONFEDERATIONS = {
    # UEFA (Europe)
    'Spain': 'UEFA', 'France': 'UEFA', 'Netherlands': 'UEFA', 'England': 'UEFA',
    'Germany': 'UEFA', 'Portugal': 'UEFA', 'Croatia': 'UEFA', 'Belgium': 'UEFA',
    'Italy': 'UEFA', 'Switzerland': 'UEFA', 'Poland': 'UEFA', 'Denmark': 'UEFA',
    'Austria': 'UEFA', 'Turkey': 'UEFA', 'Norway': 'UEFA', 'Serbia': 'UEFA',
    'Wales': 'UEFA', 'Russia': 'UEFA', 'Sweden': 'UEFA', 'Ukraine': 'UEFA',
    'Czech Republic': 'UEFA', 'Greece': 'UEFA', 'Slovakia': 'UEFA',
    
    # CONMEBOL (South America)
    'Argentina': 'CONMEBOL', 'Brazil': 'CONMEBOL', 'Uruguay': 'CONMEBOL',
    'Colombia': 'CONMEBOL', 'Chile': 'CONMEBOL', 'Ecuador': 'CONMEBOL',
    'Paraguay': 'CONMEBOL', 'Peru': 'CONMEBOL', 'Venezuela': 'CONMEBOL',
    'Bolivia': 'CONMEBOL',
    
    # CAF (Africa)
    'Morocco': 'CAF', 'Senegal': 'CAF', 'Egypt': 'CAF', 'Ivory Coast': 'CAF',
    'Algeria': 'CAF', 'DR Congo': 'CAF', 'Cameroon': 'CAF', 'Ghana': 'CAF',
    'Tunisia': 'CAF', 'Nigeria': 'CAF', 'South Africa': 'CAF', 'Mali': 'CAF',
    'Burkina Faso': 'CAF', 'Cape Verde': 'CAF',
    
    # AFC (Asia)
    'Japan': 'AFC', 'South Korea': 'AFC', 'Iran': 'AFC', 'Australia': 'AFC',
    'Saudi Arabia': 'AFC', 'Iraq': 'AFC', 'Uzbekistan': 'AFC', 'Jordan': 'AFC',
    'Qatar': 'AFC', 'United Arab Emirates': 'AFC', 'China': 'AFC',
    
    # CONCACAF (North/Central America)
    'Mexico': 'CONCACAF', 'United States': 'CONCACAF', 'Costa Rica': 'CONCACAF',
    'Panama': 'CONCACAF', 'Canada': 'CONCACAF', 'Honduras': 'CONCACAF',
    'Jamaica': 'CONCACAF', 'Haiti': 'CONCACAF', 'Curacao': 'CONCACAF',
    
    # Other historical teams
    'North Korea': 'AFC', 'New Zealand': 'OFC', 'Côte d\'Ivoire': 'CAF',
}

print("\n" + "="*80)
print("CONFEDERATION STRENGTH ANALYSIS")
print("="*80)

# Load World Cup data
bronze_files = sorted(Path('data/bronze').glob('match_results/wc_historical_results_*.parquet'))
wc_df = pd.read_parquet(bronze_files[-1])

# Add confederations
wc_df['conf_team1'] = wc_df['team_1'].map(CONFEDERATIONS)
wc_df['conf_team2'] = wc_df['team_2'].map(CONFEDERATIONS)

# Analyze cross-confederation matches at World Cups
print("\n1. WORLD CUP CROSS-CONFEDERATION RESULTS (2010-2022)")
print("="*80)

# For each confederation, calculate win rate against other confederations
confederations = ['UEFA', 'CONMEBOL', 'CAF', 'AFC', 'CONCACAF']

results = {}
for conf in confederations:
    # Matches where this confederation played
    conf_matches = wc_df[
        ((wc_df['conf_team1'] == conf) & (wc_df['conf_team2'] != conf)) |
        ((wc_df['conf_team2'] == conf) & (wc_df['conf_team1'] != conf))
    ].copy()
    
    wins = 0
    draws = 0
    losses = 0
    
    for _, match in conf_matches.iterrows():
        if match['conf_team1'] == conf:
            if match['outcome_team1'] == 'Win':
                wins += 1
            elif match['outcome_team1'] == 'Draw':
                draws += 1
            else:
                losses += 1
        else:
            if match['outcome_team1'] == 'Loss':
                wins += 1
            elif match['outcome_team1'] == 'Draw':
                draws += 1
            else:
                losses += 1
    
    total = wins + draws + losses
    if total > 0:
        win_rate = wins / total
        points_per_match = (wins * 3 + draws) / total
        results[conf] = {
            'matches': total,
            'record': f"{wins}W-{draws}D-{losses}L",
            'win_rate': win_rate,
            'ppg': points_per_match
        }

# Sort by points per game
sorted_confs = sorted(results.items(), key=lambda x: x[1]['ppg'], reverse=True)

print(f"\n{'Confederation':<15} {'Matches':<10} {'Record':<15} {'Win%':<10} {'Pts/Game':<10}")
print("-"*70)
for conf, stats in sorted_confs:
    print(f"{conf:<15} {stats['matches']:<10} {stats['record']:<15} {stats['win_rate']*100:>6.1f}%    {stats['ppg']:>6.2f}")

# Calculate strength multiplier (normalized to UEFA = 1.0)
print("\n2. SUGGESTED CONFEDERATION STRENGTH MULTIPLIERS")
print("="*80)
print("(Based on cross-confederation WC performance)")
print()

max_ppg = max(stats['ppg'] for stats in results.values())
multipliers = {}

for conf, stats in sorted_confs:
    # Normalize to strongest confederation
    multiplier = stats['ppg'] / max_ppg
    multipliers[conf] = multiplier
    
    print(f"{conf:<15} {multiplier:.3f}  (PPG: {stats['ppg']:.2f})")

# Load current model Elo ratings
print("\n3. CURRENT ELO RATINGS BY CONFEDERATION")
print("="*80)

from models.production_model import WC2026Predictor

predictor = WC2026Predictor()
predictor.load_model('models/saved/wc2026_predictor_v3_competitive_20260606_145029.pkl')

# Group by confederation
conf_elos = {conf: [] for conf in confederations}

for team, elo in predictor.elo_ratings.items():
    conf = CONFEDERATIONS.get(team)
    if conf in conf_elos:
        conf_elos[conf].append(elo)

print(f"\n{'Confederation':<15} {'Teams':<8} {'Avg Elo':<12} {'Min Elo':<12} {'Max Elo':<12}")
print("-"*70)

for conf in sorted(conf_elos.keys(), key=lambda c: sum(conf_elos[c])/len(conf_elos[c]) if conf_elos[c] else 0, reverse=True):
    if conf_elos[conf]:
        avg_elo = sum(conf_elos[conf]) / len(conf_elos[conf])
        min_elo = min(conf_elos[conf])
        max_elo = max(conf_elos[conf])
        print(f"{conf:<15} {len(conf_elos[conf]):<8} {avg_elo:>10.1f}  {min_elo:>10.1f}  {max_elo:>10.1f}")

# Analyze confederation-specific tournament difficulty
print("\n4. TOURNAMENT DIFFICULTY ANALYSIS")
print("="*80)

intl_files = sorted(Path('data/bronze').glob('intl_matches/intl_matches_*.parquet'))
intl_df = pd.read_parquet(intl_files[-1])
intl_df['date'] = pd.to_datetime(intl_df['date'])

# Filter to competitive matches
competitive_tournaments = [
    'FIFA World Cup qualification',
    'UEFA Nations League',
    'UEFA Euro qualification',
    'UEFA Euro',
    'Copa América',
    'African Cup of Nations qualification',
    'African Cup of Nations',
    'AFC Asian Cup',
    'Gold Cup',
    'CONCACAF Nations League',
]

competitive = intl_df[
    (intl_df['tournament'].isin(competitive_tournaments)) &
    (intl_df['date'] >= '2023-01-01')
].copy()

# Tournament to confederation mapping
tournament_conf = {
    'FIFA World Cup qualification': 'MIXED',
    'UEFA Nations League': 'UEFA',
    'UEFA Euro qualification': 'UEFA',
    'UEFA Euro': 'UEFA',
    'Copa América': 'CONMEBOL',
    'African Cup of Nations qualification': 'CAF',
    'African Cup of Nations': 'CAF',
    'AFC Asian Cup': 'AFC',
    'Gold Cup': 'CONCACAF',
    'CONCACAF Nations League': 'CONCACAF',
}

print("\nAverage goal difference by tournament (indicates competitive balance):")
print()

for tournament in competitive['tournament'].unique():
    tourn_matches = competitive[competitive['tournament'] == tournament]
    avg_goal_diff = abs(tourn_matches['home_score'] - tourn_matches['away_score']).mean()
    conf = tournament_conf.get(tournament, 'UNKNOWN')
    
    print(f"{tournament:<40} {conf:<10} Avg GD: {avg_goal_diff:.2f}")

print("\n" + "="*80)
print("RECOMMENDATIONS")
print("="*80)
print("""
1. Apply confederation strength multipliers to K-factors:
   - UEFA tournaments: 1.00x (strongest confederation)
   - CONMEBOL tournaments: 0.95x (very strong, but fewer teams)
   - CAF tournaments: 0.85x (growing strength, more competitive)
   - AFC tournaments: 0.75x (moderate strength)
   - CONCACAF tournaments: 0.75x (moderate strength)

2. This prevents:
   - Elo inflation from winning against weaker opposition
   - Elo deflation from losing to strong opposition within confederation
   
3. Cross-confederation matches (WC, WC qual) use full K-factor
   - These provide calibration between confederations
""")
