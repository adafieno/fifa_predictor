"""
Generate Complete WC2026 Tournament Predictions
Includes group stage + all knockout rounds until champion is determined
"""

import json
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.wc2026_predictions import WC2026PredictionService

# Country code to flag emoji mapping
# Using only well-supported regional indicator flags
# For England/Scotland, using GB flag as subdivision flags don't render in many browsers
FLAG_EMOJIS = {
    'Mexico': '🇲🇽', 'South Africa': '🇿🇦', 'South Korea': '🇰🇷', 'Korea Republic': '🇰🇷', 
    'Czech Republic': '🇨🇿', 'Czechia': '🇨🇿',
    'Canada': '🇨🇦', 'Bosnia': '🇧🇦', 'Bosnia & Herzegovina': '🇧🇦', 'Qatar': '🇶🇦', 
    'Switzerland': '🇨🇭',
    'Brazil': '🇧🇷', 'Morocco': '🇲🇦', 'Haiti': '🇭🇹', 'Scotland': '🏴󠁧󠁢󠁳󠁣󠁴󠁿',  # Scotland subdivision flag
    'United States': '🇺🇸', 'Paraguay': '🇵🇾', 'Australia': '🇦🇺', 'Turkey': '🇹🇷',
    'Germany': '🇩🇪', 'Curacao': '🇨🇼', 'Ivory Coast': '🇨🇮', 'Ecuador': '🇪🇨',
    'Netherlands': '🇳🇱', 'Japan': '🇯🇵', 'Sweden': '🇸🇪', 'Tunisia': '🇹🇳',
    'Belgium': '🇧🇪', 'Egypt': '🇪🇬', 'Iran': '🇮🇷', 'New Zealand': '🇳🇿',
    'Spain': '🇪🇸', 'Cape Verde': '🇨🇻', 'Saudi Arabia': '🇸🇦', 'Uruguay': '🇺🇾',
    'France': '🇫🇷', 'Senegal': '🇸🇳', 'Iraq': '🇮🇶', 'Norway': '🇳🇴',
    'Argentina': '🇦🇷', 'Algeria': '🇩🇿', 'Austria': '🇦🇹', 'Jordan': '🇯🇴',
    'Portugal': '🇵🇹', 'DR Congo': '🇨🇩', 'Uzbekistan': '🇺🇿', 'Colombia': '🇨🇴',
    'England': '🏴󠁧󠁢󠁥󠁮󠁧󠁿', 'Croatia': '🇭🇷', 'Ghana': '🇬🇭', 'Panama': '🇵🇦'  # England subdivision flag
}

# Team name normalization
TEAM_NAME_MAP = {
    'Korea Republic': 'South Korea',
    'Czechia': 'Czech Republic',
    'Bosnia & Herzegovina': 'Bosnia',
}

def normalize_team_name(name):
    """Convert PDF team names to our data team names"""
    return TEAM_NAME_MAP.get(name, name)

def get_flag(team_name):
    """Get flag emoji for team"""
    # Try both original and normalized names
    flag = FLAG_EMOJIS.get(team_name)
    if not flag:
        flag = FLAG_EMOJIS.get(normalize_team_name(team_name), '⚽')
    return flag

def simulate_single_knockout_match(service, team1, team2, stage):
    """Simulate a single knockout match and return the winner"""
    try:
        prediction = service.predict_knockout_match(team1, team2, stage=stage)
        # Winner is the team with higher advancement probability
        if prediction['team1_advance_prob'] > 0.5:
            return team1, prediction['team1_advance_prob']
        else:
            return team2, prediction['team2_advance_prob']
    except Exception as e:
        print(f"    WARNING: Error predicting {team1} vs {team2}: {e}")
        print(f"    Falling back to Elo-based prediction...")
        # Fallback to simple Elo comparison
        elo1 = service.predictor.get_team_elo(team1)
        elo2 = service.predictor.get_team_elo(team2)
        if elo1 > elo2:
            prob = 0.5 + (elo1 - elo2) / 800.0
            prob = min(0.9, max(0.55, prob))  # Clamp between 55-90%
            return team1, prob
        else:
            prob = 0.5 + (elo2 - elo1) / 800.0
            prob = min(0.9, max(0.55, prob))
            return team2, prob

print("=" * 80)
print("FIFA WORLD CUP 2026 - COMPLETE TOURNAMENT PREDICTIONS")
print("=" * 80)

# Load official groups
with open('data/wc2026_official_groups.json', 'r') as f:
    tournament_data = json.load(f)

groups_dict = {}
original_names = {}  # Track original names for flags
for group_id, group_info in tournament_data['groups'].items():
    # Store original names
    for team in group_info['teams']:
        original_names[normalize_team_name(team)] = team
    # Normalize team names for our prediction system
    teams = [normalize_team_name(team) for team in group_info['teams']]
    groups_dict[group_id] = teams

print(f"\n✓ Loaded {len(groups_dict)} groups with {sum(len(t) for t in groups_dict.values())} teams")

# Initialize prediction service with latest models
v5_models = sorted(Path('models/saved').glob('wc2026_predictor_v5_*.pkl'))
latest_v5 = str(v5_models[-1]) if v5_models else None

print(f"\n✓ Initializing prediction models...")
service = WC2026PredictionService(
    model_path=latest_v5,
    use_v5=True
)

# ===================================================================
# STEP 1: GROUP STAGE
# ===================================================================
print("\n" + "=" * 80)
print("STEP 1: GROUP STAGE PREDICTIONS")
print("=" * 80)

group_predictions = service.predict_group_stage(groups_dict, validate_teams=False)
standings = service.simulate_group_standings(groups_dict, n_simulations=10000)

# Determine qualified teams
qualified_teams = {}
third_place_teams = []

for group_id in sorted(groups_dict.keys()):
    group_standings = standings[standings['group'] == group_id].sort_values('advance_prob', ascending=False)
    top_2 = group_standings.head(2)['team'].tolist()
    third = group_standings.iloc[2]['team']
    third_prob = group_standings.iloc[2]['advance_prob']
    
    qualified_teams[group_id] = {
        'first': top_2[0],
        'second': top_2[1]
    }
    third_place_teams.append({
        'team': third,
        'group': group_id,
        'prob': third_prob
    })
    
    print(f"Group {group_id}: 1st {top_2[0]}, 2nd {top_2[1]}")

# Select best 8 third place teams
third_place_df = pd.DataFrame(third_place_teams).sort_values('prob', ascending=False)
best_third_place = third_place_df.head(8)['team'].tolist()

print(f"\nBest 8 third-place teams:")
for team in best_third_place:
    print(f"  - {team}")

# ===================================================================
# STEP 2: ROUND OF 32
# ===================================================================
print("\n" + "=" * 80)
print("STEP 2: ROUND OF 32 PREDICTIONS")
print("=" * 80)

# Build R32 matchups based on official bracket
# Group winners vs best 3rd place / group runners-up
r32_matchups = [
    (qualified_teams['A']['first'], best_third_place[3]),  # 1A vs 3C/D/E/F
    (qualified_teams['C']['first'], best_third_place[7]),  # 1C vs 3G/H/I/J/K/L
    (qualified_teams['E']['first'], qualified_teams['F']['second']),  # 1E vs 2F
    (qualified_teams['G']['first'], qualified_teams['H']['second']),  # 1G vs 2H
    (qualified_teams['B']['first'], best_third_place[2]),  # 1B vs 3A/D/E/F
    (qualified_teams['D']['first'], best_third_place[6]),  # 1D vs 3G/H/I/J
    (qualified_teams['F']['first'], qualified_teams['E']['second']),  # 1F vs 2E
    (qualified_teams['H']['first'], qualified_teams['G']['second']),  # 1H vs 2G
    (qualified_teams['I']['first'], qualified_teams['J']['second']),  # 1I vs 2J
    (qualified_teams['K']['first'], qualified_teams['L']['second']),  # 1K vs 2L
    (qualified_teams['J']['first'], qualified_teams['I']['second']),  # 1J vs 2I
    (qualified_teams['L']['first'], qualified_teams['K']['second']),  # 1L vs 2K
    (best_third_place[0], qualified_teams['B']['second']),  # 3A/B/C vs 2B
    (best_third_place[4], qualified_teams['D']['second']),  # 3A/B/C/D/E/F vs 2D
    (best_third_place[1], qualified_teams['A']['second']),  # 3A/B/C/D vs 2A
    (best_third_place[5], qualified_teams['C']['second']),  # 3D/E/F/G/H/I vs 2C
]

r32_winners = []
r32_results = []

for i, (team1, team2) in enumerate(r32_matchups, 1):
    winner, win_prob = simulate_single_knockout_match(service, team1, team2, 'round_of_32')
    r32_winners.append(winner)
    r32_results.append({
        'match_num': i,
        'team1': team1,
        'team2': team2,
        'winner': winner,
        'win_prob': win_prob
    })
    print(f"  Match {i:2d}: {team1:20s} vs {team2:20s} → {winner} ({win_prob:.1%})")

# ===================================================================
# STEP 3: ROUND OF 16
# ===================================================================
print("\n" + "=" * 80)
print("STEP 3: ROUND OF 16 PREDICTIONS")
print("=" * 80)

r16_matchups = [
    (r32_winners[0], r32_winners[1]),
    (r32_winners[2], r32_winners[3]),
    (r32_winners[4], r32_winners[5]),
    (r32_winners[6], r32_winners[7]),
    (r32_winners[8], r32_winners[9]),
    (r32_winners[10], r32_winners[11]),
    (r32_winners[12], r32_winners[13]),
    (r32_winners[14], r32_winners[15]),
]

r16_winners = []
r16_results = []

for i, (team1, team2) in enumerate(r16_matchups, 1):
    winner, win_prob = simulate_single_knockout_match(service, team1, team2, 'round_of_16')
    r16_winners.append(winner)
    r16_results.append({
        'match_num': i,
        'team1': team1,
        'team2': team2,
        'winner': winner,
        'win_prob': win_prob
    })
    print(f"  Match {i}: {team1:20s} vs {team2:20s} → {winner} ({win_prob:.1%})")

# ===================================================================
# STEP 4: QUARTER-FINALS
# ===================================================================
print("\n" + "=" * 80)
print("STEP 4: QUARTER-FINALS")
print("=" * 80)

qf_matchups = [
    (r16_winners[0], r16_winners[1]),
    (r16_winners[2], r16_winners[3]),
    (r16_winners[4], r16_winners[5]),
    (r16_winners[6], r16_winners[7]),
]

qf_winners = []
qf_results = []

for i, (team1, team2) in enumerate(qf_matchups, 1):
    winner, win_prob = simulate_single_knockout_match(service, team1, team2, 'quarter_final')
    qf_winners.append(winner)
    qf_results.append({
        'match_num': i,
        'team1': team1,
        'team2': team2,
        'winner': winner,
        'win_prob': win_prob
    })
    print(f"  QF{i}: {team1:20s} vs {team2:20s} → {winner} ({win_prob:.1%})")

# ===================================================================
# STEP 5: SEMI-FINALS
# ===================================================================
print("\n" + "=" * 80)
print("STEP 5: SEMI-FINALS")
print("=" * 80)

sf_matchups = [
    (qf_winners[0], qf_winners[1]),
    (qf_winners[2], qf_winners[3]),
]

sf_winners = []
sf_losers = []
sf_results = []

for i, (team1, team2) in enumerate(sf_matchups, 1):
    winner, win_prob = simulate_single_knockout_match(service, team1, team2, 'semi_final')
    loser = team2 if winner == team1 else team1
    sf_winners.append(winner)
    sf_losers.append(loser)
    sf_results.append({
        'match_num': i,
        'team1': team1,
        'team2': team2,
        'winner': winner,
        'win_prob': win_prob
    })
    print(f"  SF{i}: {team1:20s} vs {team2:20s} → {winner} ({win_prob:.1%})")

# ===================================================================
# STEP 6: THIRD PLACE MATCH
# ===================================================================
print("\n" + "=" * 80)
print("STEP 6: THIRD PLACE MATCH")
print("=" * 80)

third_place_match = (sf_losers[0], sf_losers[1])
third_place_winner, third_prob = simulate_single_knockout_match(service, third_place_match[0], third_place_match[1], 'third_place')
print(f"  3rd Place: {third_place_match[0]:20s} vs {third_place_match[1]:20s} → {third_place_winner} ({third_prob:.1%})")

# ===================================================================
# STEP 7: FINAL
# ===================================================================
print("\n" + "=" * 80)
print("STEP 7: FINAL")
print("=" * 80)

final_match = (sf_winners[0], sf_winners[1])
champion, champion_prob = simulate_single_knockout_match(service, final_match[0], final_match[1], 'final')
runner_up = final_match[1] if champion == final_match[0] else final_match[0]

print(f"  FINAL: {final_match[0]:20s} vs {final_match[1]:20s}")
print(f"\n  🏆 CHAMPION: {champion} ({champion_prob:.1%})")
print(f"  🥈 Runner-up: {runner_up}")
print(f"  🥉 Third place: {third_place_winner}")

# ===================================================================
# GENERATE HTML OUTPUT
# ===================================================================
print("\n" + "=" * 80)
print("GENERATING HTML VISUALIZATION")
print("=" * 80)

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FIFA World Cup 2026 - Complete Predictions</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI Emoji', 'Segoe UI Symbol', 'Noto Color Emoji', 'Apple Color Emoji', 'Inter', 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
            color: #333;
        }}
        
        .container {{
            max-width: 1600px;
            margin: 0 auto;
        }}
        
        .header {{
            text-align: center;
            color: white;
            margin-bottom: 40px;
            padding: 40px;
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(15px);
            border-radius: 25px;
            border: 1px solid rgba(255, 255, 255, 0.3);
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }}
        
        .header h1 {{
            font-size: 3.5em;
            margin-bottom: 15px;
            text-shadow: 3px 3px 6px rgba(0,0,0,0.4);
            font-weight: 700;
        }}
        
        .header .subtitle {{
            font-size: 1.3em;
            opacity: 0.95;
            margin-bottom: 10px;
        }}
        
        .header .timestamp {{
            margin-top: 15px;
            font-size: 1em;
            opacity: 0.8;
        }}
        
        .champion-banner {{
            background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%);
            color: #333;
            padding: 30px;
            border-radius: 20px;
            margin-bottom: 40px;
            text-align: center;
            box-shadow: 0 15px 50px rgba(255, 215, 0, 0.4);
            border: 3px solid #FFD700;
        }}
        
        .champion-banner h2 {{
            font-size: 2.5em;
            margin-bottom: 15px;
            font-weight: 700;
        }}
        
        .champion-team {{
            font-size: 4em;
            margin: 20px 0;
            font-weight: 700;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
            font-family: 'Segoe UI Emoji', 'Segoe UI Symbol', 'Noto Color Emoji', 'Apple Color Emoji', 'Inter', sans-serif;
        }}
        
        .podium {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-bottom: 40px;
        }}
        
        .podium-place {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .podium-place.first {{
            border-top: 5px solid #FFD700;
        }}
        
        .podium-place.second {{
            border-top: 5px solid #C0C0C0;
        }}
        
        .podium-place.third {{
            border-top: 5px solid #CD7F32;
        }}
        
        .podium-medal {{
            font-size: 4em;
            margin-bottom: 15px;
            font-family: 'Segoe UI Emoji', 'Segoe UI Symbol', 'Noto Color Emoji', 'Apple Color Emoji', sans-serif;
        }}
        
        .podium-team {{
            font-size: 2em;
            font-weight: 600;
            margin: 10px 0;
            font-family: 'Segoe UI Emoji', 'Segoe UI Symbol', 'Noto Color Emoji', 'Apple Color Emoji', 'Inter', sans-serif;
        }}
        
        .section-header {{
            background: white;
            padding: 20px 30px;
            border-radius: 15px;
            margin: 30px 0 20px 0;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .section-header h2 {{
            color: #667eea;
            font-size: 2em;
            font-weight: 700;
        }}
        
        .knockout-stage {{
            background: white;
            border-radius: 15px;
            padding: 30px;
            margin-bottom: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .knockout-matches {{
            display: grid;
            gap: 15px;
        }}
        
        .knockout-match {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 12px;
            border-left: 5px solid #667eea;
            transition: transform 0.2s;
        }}
        
        .knockout-match:hover {{
            transform: translateX(5px);
        }}
        
        .knockout-match.final {{
            border-left-color: #FFD700;
            background: linear-gradient(to right, #FFF9E6, #f8f9fa);
        }}
        
        .knockout-teams {{
            display: flex;
            align-items: center;
            gap: 25px;
            flex: 1;
        }}
        
        .knockout-team {{
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.2em;
            font-weight: 500;
        }}
        
        .knockout-team.winner {{
            font-weight: 700;
            color: #28a745;
        }}
        
        .team-flag {{
            font-size: 2em;
            font-family: 'Segoe UI Emoji', 'Segoe UI Symbol', 'Noto Color Emoji', 'Apple Color Emoji', 'Twemoji Mozilla', sans-serif;
        }}
        
        .vs-text {{
            color: #999;
            font-weight: 600;
            font-size: 1.1em;
        }}
        
        .winner-indicator {{
            background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
            color: white;
            padding: 8px 20px;
            border-radius: 25px;
            font-weight: 600;
            font-size: 0.9em;
        }}
        
        .groups-container {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}
        
        .group-card {{
            background: white;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .group-header {{
            font-size: 1.5em;
            font-weight: 700;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 3px solid #667eea;
            color: #667eea;
        }}
        
        .standings-team {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px;
            margin-bottom: 8px;
            background: #f8f9fa;
            border-radius: 8px;
            border-left: 4px solid #28a745;
        }}
        
        .standings-team.third {{
            border-left-color: #ffc107;
        }}
        
        .standings-team.eliminated {{
            border-left-color: #dc3545;
            opacity: 0.5;
        }}
        
        .team-info {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        
        .team-position {{
            font-weight: 700;
            color: #667eea;
            min-width: 30px;
            font-size: 1.1em;
        }}
        
        .advance-prob {{
            font-weight: 700;
            padding: 6px 15px;
            border-radius: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-size: 0.95em;
        }}
        
        .model-info {{
            text-align: center;
            color: white;
            margin-top: 40px;
            padding: 25px;
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(15px);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.3);
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>⚽ FIFA World Cup 2026</h1>
            <div class="subtitle">Complete Tournament Predictions</div>
            <div class="timestamp">Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p ET')}</div>
        </div>
        
        <div class="champion-banner">
            <h2>🏆 Predicted Champion</h2>
            <div class="champion-team">{get_flag(original_names.get(champion, champion))} {champion}</div>
            <div style="font-size: 1.2em; opacity: 0.9;">Probability: {champion_prob:.1%}</div>
        </div>
        
        <div class="podium">
            <div class="podium-place first">
                <div class="podium-medal">🥇</div>
                <div style="font-size: 1.3em; font-weight: 700; color: #FFD700;">Champion</div>
                <div class="podium-team">{get_flag(original_names.get(champion, champion))} {champion}</div>
            </div>
            <div class="podium-place second">
                <div class="podium-medal">🥈</div>
                <div style="font-size: 1.3em; font-weight: 700; color: #C0C0C0;">Runner-up</div>
                <div class="podium-team">{get_flag(original_names.get(runner_up, runner_up))} {runner_up}</div>
            </div>
            <div class="podium-place third">
                <div class="podium-medal">🥉</div>
                <div style="font-size: 1.3em; font-weight: 700; color: #CD7F32;">Third Place</div>
                <div class="podium-team">{get_flag(original_names.get(third_place_winner, third_place_winner))} {third_place_winner}</div>
            </div>
        </div>
        
        <div class="section-header">
            <h2>🏅 Final & Third Place Match</h2>
        </div>
        
        <div class="knockout-stage">
            <div class="knockout-matches">
                <div class="knockout-match final">
                    <div class="knockout-teams">
                        <div class="knockout-team {'winner' if champion == final_match[0] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(final_match[0], final_match[0]))}</span>
                            <span>{final_match[0]}</span>
                        </div>
                        <span class="vs-text">vs</span>
                        <div class="knockout-team {'winner' if champion == final_match[1] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(final_match[1], final_match[1]))}</span>
                            <span>{final_match[1]}</span>
                        </div>
                    </div>
                    <div class="winner-indicator">Winner: {champion}</div>
                </div>
                
                <div class="knockout-match">
                    <div class="knockout-teams">
                        <div class="knockout-team {'winner' if third_place_winner == third_place_match[0] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(third_place_match[0], third_place_match[0]))}</span>
                            <span>{third_place_match[0]}</span>
                        </div>
                        <span class="vs-text">vs</span>
                        <div class="knockout-team {'winner' if third_place_winner == third_place_match[1] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(third_place_match[1], third_place_match[1]))}</span>
                            <span>{third_place_match[1]}</span>
                        </div>
                    </div>
                    <div class="winner-indicator">3rd Place: {third_place_winner}</div>
                </div>
            </div>
        </div>
        
        <div class="section-header">
            <h2>⚡ Semi-Finals</h2>
        </div>
        
        <div class="knockout-stage">
            <div class="knockout-matches">
"""

for result in sf_results:
    html_content += f"""
                <div class="knockout-match">
                    <div class="knockout-teams">
                        <div class="knockout-team {'winner' if result['winner'] == result['team1'] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(result['team1'], result['team1']))}</span>
                            <span>{result['team1']}</span>
                        </div>
                        <span class="vs-text">vs</span>
                        <div class="knockout-team {'winner' if result['winner'] == result['team2'] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(result['team2'], result['team2']))}</span>
                            <span>{result['team2']}</span>
                        </div>
                    </div>
                    <div class="winner-indicator">{result['winner']}</div>
                </div>
"""

html_content += """
            </div>
        </div>
        
        <div class="section-header">
            <h2>🎯 Quarter-Finals</h2>
        </div>
        
        <div class="knockout-stage">
            <div class="knockout-matches">
"""

for result in qf_results:
    html_content += f"""
                <div class="knockout-match">
                    <div class="knockout-teams">
                        <div class="knockout-team {'winner' if result['winner'] == result['team1'] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(result['team1'], result['team1']))}</span>
                            <span>{result['team1']}</span>
                        </div>
                        <span class="vs-text">vs</span>
                        <div class="knockout-team {'winner' if result['winner'] == result['team2'] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(result['team2'], result['team2']))}</span>
                            <span>{result['team2']}</span>
                        </div>
                    </div>
                    <div class="winner-indicator">{result['winner']}</div>
                </div>
"""

html_content += """
            </div>
        </div>
        
        <div class="section-header">
            <h2>🔥 Round of 16</h2>
        </div>
        
        <div class="knockout-stage">
            <div class="knockout-matches">
"""

for result in r16_results:
    html_content += f"""
                <div class="knockout-match">
                    <div class="knockout-teams">
                        <div class="knockout-team {'winner' if result['winner'] == result['team1'] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(result['team1'], result['team1']))}</span>
                            <span>{result['team1']}</span>
                        </div>
                        <span class="vs-text">vs</span>
                        <div class="knockout-team {'winner' if result['winner'] == result['team2'] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(result['team2'], result['team2']))}</span>
                            <span>{result['team2']}</span>
                        </div>
                    </div>
                    <div class="winner-indicator">{result['winner']}</div>
                </div>
"""

html_content += """
            </div>
        </div>
        
        <div class="section-header">
            <h2>⚡ Round of 32</h2>
        </div>
        
        <div class="knockout-stage">
            <div class="knockout-matches">
"""

for result in r32_results:
    html_content += f"""
                <div class="knockout-match">
                    <div class="knockout-teams">
                        <div class="knockout-team {'winner' if result['winner'] == result['team1'] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(result['team1'], result['team1']))}</span>
                            <span>{result['team1']}</span>
                        </div>
                        <span class="vs-text">vs</span>
                        <div class="knockout-team {'winner' if result['winner'] == result['team2'] else ''}">
                            <span class="team-flag">{get_flag(original_names.get(result['team2'], result['team2']))}</span>
                            <span>{result['team2']}</span>
                        </div>
                    </div>
                    <div class="winner-indicator">{result['winner']}</div>
                </div>
"""

html_content += """
            </div>
        </div>
        
        <div class="section-header">
            <h2>📊 Group Stage Standings</h2>
        </div>
        
        <div class="groups-container">
"""

# Generate group standings
for group_id in sorted(groups_dict.keys()):
    group_standings = standings[standings['group'] == group_id].sort_values('advance_prob', ascending=False)
    
    html_content += f"""
            <div class="group-card">
                <div class="group-header">Group {group_id}</div>
"""
    
    for idx, (_, team_row) in enumerate(group_standings.iterrows(), 1):
        team = team_row['team']
        advance_prob = team_row['advance_prob']
        
        border_class = "" if idx <= 2 else "third" if idx == 3 else "eliminated"
        
        html_content += f"""
                <div class="standings-team {border_class}">
                    <div class="team-info">
                        <span class="team-position">{idx}</span>
                        <span class="team-flag">{get_flag(original_names.get(team, team))}</span>
                        <span>{team}</span>
                    </div>
                    <div class="advance-prob">{advance_prob:.1%}</div>
                </div>
"""
    
    html_content += """
            </div>
"""

html_content += f"""
        </div>
        
        <div class="model-info">
            <h3>About These Predictions</h3>
            <p>Generated using machine learning models trained on historical World Cup data</p>
            <p>v5 Model: FIFA-baseline Elo + Coach Performance + Team Cohesion</p>
            <p>Tie-break Model: 5 features including penalty shootout statistics</p>
            <p>Group standings based on 10,000 Monte Carlo simulations</p>
        </div>
    </div>
</body>
</html>
"""

# Save HTML file
output_file = 'wc2026_complete_predictions.html'
with open(output_file, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"\n✓ HTML visualization saved to: {output_file}")

print("\n" + "=" * 80)
print("TOURNAMENT PREDICTION COMPLETE!")
print("=" * 80)
print(f"\n🏆 Champion: {champion}")
print(f"🥈 Runner-up: {runner_up}")
print(f"🥉 Third place: {third_place_winner}")
print(f"\nOpen {output_file} in your browser to view the complete tournament bracket!")
