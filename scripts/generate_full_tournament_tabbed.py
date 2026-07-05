"""
Generate Complete WC2026 Tournament Predictions with Tabbed Interface
Includes SVG flag representations and phase-based tabs
"""

import json
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.wc2026_predictions import WC2026PredictionService

# Country codes for SVG flags
COUNTRY_CODES = {
    'Mexico': 'MEX', 'South Africa': 'RSA', 'South Korea': 'KOR', 'Korea Republic': 'KOR', 
    'Czech Republic': 'CZE', 'Czechia': 'CZE',
    'Canada': 'CAN', 'Bosnia': 'BIH', 'Bosnia & Herzegovina': 'BIH', 'Qatar': 'QAT', 
    'Switzerland': 'SUI',
    'Brazil': 'BRA', 'Morocco': 'MAR', 'Haiti': 'HAI', 'Scotland': 'SCO',
    'United States': 'USA', 'Paraguay': 'PAR', 'Australia': 'AUS', 'Turkey': 'TUR',
    'Germany': 'GER', 'Curacao': 'CUR', 'Ivory Coast': 'CIV', 'Ecuador': 'ECU',
    'Netherlands': 'NED', 'Japan': 'JPN', 'Sweden': 'SWE', 'Tunisia': 'TUN',
    'Belgium': 'BEL', 'Egypt': 'EGY', 'Iran': 'IRN', 'New Zealand': 'NZL',
    'Spain': 'ESP', 'Cape Verde': 'CPV', 'Saudi Arabia': 'KSA', 'Uruguay': 'URU',
    'France': 'FRA', 'Senegal': 'SEN', 'Iraq': 'IRQ', 'Norway': 'NOR',
    'Argentina': 'ARG', 'Algeria': 'ALG', 'Austria': 'AUT', 'Jordan': 'JOR',
    'Portugal': 'POR', 'DR Congo': 'COD', 'Uzbekistan': 'UZB', 'Colombia': 'COL',
    'England': 'ENG', 'Croatia': 'CRO', 'Ghana': 'GHA', 'Panama': 'PAN'
}

# Country flag colors (primary, secondary) for SVG generation
FLAG_COLORS = {
    'MEX': ('#006847', '#CE1126'), 'RSA': ('#007A4D', '#FFB81C'), 'KOR': ('#003478', '#CD2E3A'),
    'CZE': ('#11457E', '#D7141A'), 'CAN': ('#FF0000', '#FFFFFF'), 'BIH': ('#002395', '#FECB00'),
    'QAT': ('#8D1B3D', '#FFFFFF'), 'SUI': ('#FF0000', '#FFFFFF'), 'BRA': ('#009B3A', '#FEDF00'),
    'MAR': ('#C1272D', '#006233'), 'HAI': ('#00209F', '#D21034'), 'SCO': ('#0065BF', '#FFFFFF'),
    'USA': ('#B22234', '#3C3B6E'), 'PAR': ('#D52B1E', '#0038A8'), 'AUS': ('#012169', '#FFFFFF'),
    'TUR': ('#E30A17', '#FFFFFF'), 'GER': ('#000000', '#DD0000'), 'CUR': ('#002B7F', '#F9E814'),
    'CIV': ('#FF8200', '#00CD00'), 'ECU': ('#FFD100', '#034EA2'), 'NED': ('#FF4F00', '#21468B'),
    'JPN': ('#BC002D', '#FFFFFF'), 'SWE': ('#006AA7', '#FECC00'), 'TUN': ('#E70013', '#FFFFFF'),
    'BEL': ('#000000', '#FFD100'), 'EGY': ('#CE1126', '#000000'), 'IRN': ('#239F40', '#DA0000'),
    'NZL': ('#00247D', '#FFFFFF'), 'ESP': ('#AA151B', '#F1BF00'), 'CPV': ('#003893', '#FFD100'),
    'KSA': ('#165C32', '#FFFFFF'), 'URU': ('#0038A8', '#FCD116'), 'FRA': ('#002395', '#ED2939'),
    'SEN': ('#00853F', '#FDEF42'), 'IRQ': ('#CE1126', '#007A3D'), 'NOR': ('#BA0C2F', '#00205B'),
    'ARG': ('#74ACDF', '#FFFFFF'), 'ALG': ('#006233', '#D21034'), 'AUT': ('#ED2939', '#FFFFFF'),
    'JOR': ('#007A3D', '#CE1126'), 'POR': ('#006600', '#FF0000'), 'COD': ('#007FFF', '#F7D618'),
    'UZB': ('#0099B5', '#1EB53A'), 'COL': ('#FCD116', '#003893'), 'ENG': ('#C8102E', '#FFFFFF'),
    'CRO': ('#FF0000', '#FFFFFF'), 'GHA': ('#CE1126', '#006B3F'), 'PAN': ('#DA121A', '#0000FF')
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

def get_country_code(team_name):
    """Get country code for team"""
    code = COUNTRY_CODES.get(team_name)
    if not code:
        code = COUNTRY_CODES.get(normalize_team_name(team_name), '???')
    return code

def get_flag_svg(team_name, size=32):
    """Generate SVG flag representation"""
    code = get_country_code(team_name)
    colors = FLAG_COLORS.get(code, ('#999999', '#CCCCCC'))
    
    # Create a circular flag with gradient
    svg = f'''<svg width="{size}" height="{size}" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">
        <defs>
            <linearGradient id="grad_{code}" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" style="stop-color:{colors[0]};stop-opacity:1" />
                <stop offset="100%" style="stop-color:{colors[1]};stop-opacity:1" />
            </linearGradient>
        </defs>
        <circle cx="16" cy="16" r="14" fill="url(#grad_{code})" stroke="#fff" stroke-width="2"/>
        <text x="16" y="20" font-size="10" font-weight="bold" fill="#fff" text-anchor="middle" font-family="Arial">{code}</text>
    </svg>'''
    return svg

def simulate_single_knockout_match(service, team1, team2, stage):
    """Simulate a single knockout match and return the winner"""
    try:
        prediction = service.predict_knockout_match(team1, team2, stage=stage)
        if prediction['team1_advance_prob'] > 0.5:
            return team1, prediction['team1_advance_prob']
        else:
            return team2, prediction['team2_advance_prob']
    except Exception as e:
        print(f"    WARNING: Error predicting {team1} vs {team2}: {e}")
        print(f"    Falling back to Elo-based prediction...")
        elo1 = service.predictor.get_team_elo(team1)
        elo2 = service.predictor.get_team_elo(team2)
        if elo1 > elo2:
            prob = 0.5 + (elo1 - elo2) / 800.0
            prob = min(0.9, max(0.55, prob))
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
original_names = {}
for group_id, group_info in tournament_data['groups'].items():
    for team in group_info['teams']:
        original_names[normalize_team_name(team)] = team
    teams = [normalize_team_name(team) for team in group_info['teams']]
    groups_dict[group_id] = teams

print(f"\n✓ Loaded {len(groups_dict)} groups with {sum(len(t) for t in groups_dict.values())} teams")

# Initialize prediction service
v5_models = sorted(Path('models/saved').glob('wc2026_predictor_v5_*.pkl'))
latest_v5 = str(v5_models[-1]) if v5_models else None

print(f"\n✓ Initializing prediction models...")
service = WC2026PredictionService(
    model_path=latest_v5,
    use_v5=True
)

# STEP 1: GROUP STAGE
print("\n" + "=" * 80)
print("STEP 1: GROUP STAGE PREDICTIONS")
print("=" * 80)

group_predictions = service.predict_group_stage(groups_dict, validate_teams=False)
standings = service.simulate_group_standings(groups_dict, n_simulations=10000)

qualified_teams = {}
third_place_teams = []

for group_id in sorted(groups_dict.keys()):
    group_standings = standings[standings['group'] == group_id].sort_values('advance_prob', ascending=False)
    top_2 = group_standings.head(2)['team'].tolist()
    third = group_standings.iloc[2]['team']
    third_prob = group_standings.iloc[2]['advance_prob']
    
    qualified_teams[group_id] = {'first': top_2[0], 'second': top_2[1]}
    third_place_teams.append({'team': third, 'group': group_id, 'prob': third_prob})
    print(f"Group {group_id}: 1st {top_2[0]}, 2nd {top_2[1]}")

third_place_df = pd.DataFrame(third_place_teams).sort_values('prob', ascending=False)
best_third_place = third_place_df.head(8)['team'].tolist()

print(f"\nBest 8 third-place teams:")
for team in best_third_place:
    print(f"  - {team}")

# STEP 2: ROUND OF 32
print("\n" + "=" * 80)
print("STEP 2: ROUND OF 32 PREDICTIONS")
print("=" * 80)

r32_matchups = [
    (qualified_teams['A']['first'], best_third_place[3]),
    (qualified_teams['C']['first'], best_third_place[7]),
    (qualified_teams['E']['first'], qualified_teams['F']['second']),
    (qualified_teams['G']['first'], qualified_teams['H']['second']),
    (qualified_teams['B']['first'], best_third_place[2]),
    (qualified_teams['D']['first'], best_third_place[6]),
    (qualified_teams['F']['first'], qualified_teams['E']['second']),
    (qualified_teams['H']['first'], qualified_teams['G']['second']),
    (qualified_teams['I']['first'], qualified_teams['J']['second']),
    (qualified_teams['K']['first'], qualified_teams['L']['second']),
    (qualified_teams['J']['first'], qualified_teams['I']['second']),
    (qualified_teams['L']['first'], qualified_teams['K']['second']),
    (best_third_place[0], qualified_teams['B']['second']),
    (best_third_place[4], qualified_teams['D']['second']),
    (best_third_place[1], qualified_teams['A']['second']),
    (best_third_place[5], qualified_teams['C']['second']),
]

r32_winners = []
r32_results = []

for i, (team1, team2) in enumerate(r32_matchups, 1):
    winner, win_prob = simulate_single_knockout_match(service, team1, team2, 'round_of_32')
    r32_winners.append(winner)
    r32_results.append({'match_num': i, 'team1': team1, 'team2': team2, 'winner': winner, 'win_prob': win_prob})
    print(f"  Match {i:2d}: {team1:20s} vs {team2:20s} → {winner} ({win_prob:.1%})")

# STEP 3: ROUND OF 16
print("\n" + "=" * 80)
print("STEP 3: ROUND OF 16 PREDICTIONS")
print("=" * 80)

r16_matchups = [
    (r32_winners[0], r32_winners[1]), (r32_winners[2], r32_winners[3]),
    (r32_winners[4], r32_winners[5]), (r32_winners[6], r32_winners[7]),
    (r32_winners[8], r32_winners[9]), (r32_winners[10], r32_winners[11]),
    (r32_winners[12], r32_winners[13]), (r32_winners[14], r32_winners[15]),
]

r16_winners = []
r16_results = []

for i, (team1, team2) in enumerate(r16_matchups, 1):
    winner, win_prob = simulate_single_knockout_match(service, team1, team2, 'round_of_16')
    r16_winners.append(winner)
    r16_results.append({'match_num': i, 'team1': team1, 'team2': team2, 'winner': winner, 'win_prob': win_prob})
    print(f"  Match {i}: {team1:20s} vs {team2:20s} → {winner} ({win_prob:.1%})")

# STEP 4: QUARTER-FINALS
print("\n" + "=" * 80)
print("STEP 4: QUARTER-FINALS")
print("=" * 80)

qf_matchups = [
    (r16_winners[0], r16_winners[1]), (r16_winners[2], r16_winners[3]),
    (r16_winners[4], r16_winners[5]), (r16_winners[6], r16_winners[7]),
]

qf_winners = []
qf_results = []

for i, (team1, team2) in enumerate(qf_matchups, 1):
    winner, win_prob = simulate_single_knockout_match(service, team1, team2, 'quarter_final')
    qf_winners.append(winner)
    qf_results.append({'match_num': i, 'team1': team1, 'team2': team2, 'winner': winner, 'win_prob': win_prob})
    print(f"  QF{i}: {team1:20s} vs {team2:20s} → {winner} ({win_prob:.1%})")

# STEP 5: SEMI-FINALS
print("\n" + "=" * 80)
print("STEP 5: SEMI-FINALS")
print("=" * 80)

sf_matchups = [(qf_winners[0], qf_winners[1]), (qf_winners[2], qf_winners[3])]
sf_winners = []
sf_losers = []
sf_results = []

for i, (team1, team2) in enumerate(sf_matchups, 1):
    winner, win_prob = simulate_single_knockout_match(service, team1, team2, 'semi_final')
    loser = team2 if winner == team1 else team1
    sf_winners.append(winner)
    sf_losers.append(loser)
    sf_results.append({'match_num': i, 'team1': team1, 'team2': team2, 'winner': winner, 'win_prob': win_prob})
    print(f"  SF{i}: {team1:20s} vs {team2:20s} → {winner} ({win_prob:.1%})")

# STEP 6: THIRD PLACE & FINAL
print("\n" + "=" * 80)
print("STEP 6: THIRD PLACE MATCH & FINAL")
print("=" * 80)

third_place_match = (sf_losers[0], sf_losers[1])
third_place_winner, third_prob = simulate_single_knockout_match(service, third_place_match[0], third_place_match[1], 'third_place')
print(f"  3rd Place: {third_place_match[0]:20s} vs {third_place_match[1]:20s} → {third_place_winner} ({third_prob:.1%})")

final_match = (sf_winners[0], sf_winners[1])
champion, champion_prob = simulate_single_knockout_match(service, final_match[0], final_match[1], 'final')
runner_up = final_match[1] if champion == final_match[0] else final_match[0]

print(f"  FINAL: {final_match[0]:20s} vs {final_match[1]:20s}")
print(f"\n  🏆 CHAMPION: {champion} ({champion_prob:.1%})")
print(f"  🥈 Runner-up: {runner_up}")
print(f"  🥉 Third place: {third_place_winner}")

# ===================================================================
# GENERATE TABBED HTML OUTPUT
# ===================================================================
print("\n" + "=" * 80)
print("GENERATING TABBED HTML VISUALIZATION")
print("=" * 80)

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FIFA World Cup 2026 - Complete Predictions</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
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
            margin-bottom: 30px;
            padding: 30px;
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(15px);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.3);
            box-shadow: 0 15px 40px rgba(0,0,0,0.3);
        }}
        
        .header h1 {{
            font-size: 2.8em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.4);
            font-weight: 700;
        }}
        
        .header .subtitle {{
            font-size: 1.1em;
            opacity: 0.95;
        }}
        
        /* Tab Navigation */
        .tab-nav {{
            display: flex;
            gap: 10px;
            margin-bottom: 25px;
            flex-wrap: wrap;
            justify-content: center;
        }}
        
        .tab-button {{
            background: rgba(255, 255, 255, 0.2);
            color: white;
            border: 2px solid rgba(255, 255, 255, 0.3);
            padding: 12px 24px;
            border-radius: 10px;
            cursor: pointer;
            font-size: 1em;
            font-weight: 600;
            transition: all 0.3s;
            backdrop-filter: blur(10px);
        }}
        
        .tab-button:hover {{
            background: rgba(255, 255, 255, 0.3);
            transform: translateY(-2px);
        }}
        
        .tab-button.active {{
            background: white;
            color: #667eea;
            box-shadow: 0 5px 15px rgba(0,0,0,0.3);
        }}
        
        .tab-content {{
            display: none;
        }}
        
        .tab-content.active {{
            display: block;
            animation: fadeIn 0.4s;
        }}
        
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        
        /* Champion Banner */
        .champion-banner {{
            background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%);
            color: #333;
            padding: 30px;
            border-radius: 20px;
            margin-bottom: 30px;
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
            font-size: 3.5em;
            margin: 15px 0;
            font-weight: 700;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 15px;
        }}
        
        .podium {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .podium-place {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .podium-place.first {{ border-top: 5px solid #FFD700; }}
        .podium-place.second {{ border-top: 5px solid #C0C0C0; }}
        .podium-place.third {{ border-top: 5px solid #CD7F32; }}
        
        .podium-medal {{
            font-size: 3.5em;
            margin-bottom: 10px;
        }}
        
        .podium-team {{
            font-size: 1.8em;
            font-weight: 600;
            margin: 10px 0;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
        }}
        
        /* Knockout Stages */
        .section-header {{
            background: white;
            padding: 15px 25px;
            border-radius: 12px;
            margin: 20px 0 15px 0;
            box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        }}
        
        .section-header h2 {{
            color: #667eea;
            font-size: 1.8em;
            font-weight: 700;
        }}
        
        .knockout-stage {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            margin-bottom: 25px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        }}
        
        .knockout-matches {{
            display: grid;
            gap: 12px;
        }}
        
        .knockout-match {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 18px;
            background: #f8f9fa;
            border-radius: 10px;
            border-left: 4px solid #667eea;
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
            gap: 20px;
            flex: 1;
        }}
        
        .knockout-team {{
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.1em;
            font-weight: 500;
        }}
        
        .knockout-team.winner {{
            font-weight: 700;
            color: #28a745;
        }}
        
        .vs-text {{
            color: #999;
            font-weight: 600;
            font-size: 1em;
        }}
        
        .winner-indicator {{
            background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
            color: white;
            padding: 6px 18px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.85em;
        }}
        
        /* Group Stage */
        .groups-container {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .group-card {{
            background: white;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        }}
        
        .group-header {{
            font-size: 1.4em;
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
            padding: 10px;
            margin-bottom: 6px;
            background: #f8f9fa;
            border-radius: 8px;
            border-left: 4px solid #28a745;
        }}
        
        .standings-team.third {{ border-left-color: #ffc107; }}
        .standings-team.eliminated {{ border-left-color: #dc3545; opacity: 0.5; }}
        
        .team-info {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        
        .team-position {{
            font-weight: 700;
            color: #667eea;
            min-width: 25px;
            font-size: 1em;
        }}
        
        .advance-prob {{
            font-weight: 700;
            padding: 5px 12px;
            border-radius: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-size: 0.85em;
        }}
        
        .model-info {{
            text-align: center;
            color: white;
            margin-top: 30px;
            padding: 20px;
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(15px);
            border-radius: 15px;
            border: 1px solid rgba(255, 255, 255, 0.3);
        }}
        
        .flag-svg {{
            display: inline-block;
            vertical-align: middle;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>⚽ FIFA World Cup 2026</h1>
            <div class="subtitle">Complete Tournament Predictions</div>
            <div style="margin-top: 10px; opacity: 0.85;">Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p ET')}</div>
        </div>
        
        <!-- Tab Navigation -->
        <div class="tab-nav">
            <button class="tab-button active" onclick="showTab('group-stage')">📊 Group Stage</button>
            <button class="tab-button" onclick="showTab('round-32')">⚡ Round of 32</button>
            <button class="tab-button" onclick="showTab('round-16')">🔥 Round of 16</button>
            <button class="tab-button" onclick="showTab('quarterfinals')">🎯 Quarter-Finals</button>
            <button class="tab-button" onclick="showTab('semifinals')">⚡ Semi-Finals</button>
            <button class="tab-button" onclick="showTab('final')">🏆 Final</button>
        </div>
        
        <!-- GROUP STAGE TAB -->
        <div id="group-stage" class="tab-content active">
            <div class="section-header">
                <h2>📊 Group Stage Predictions</h2>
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
        orig_name = original_names.get(team, team)
        
        html_content += f"""
                    <div class="standings-team {border_class}">
                        <div class="team-info">
                            <span class="team-position">{idx}</span>
                            <span class="flag-svg">{get_flag_svg(orig_name, 28)}</span>
                            <span>{team}</span>
                        </div>
                        <div class="advance-prob">{advance_prob:.1%}</div>
                    </div>
"""
    
    html_content += """
                </div>
"""

html_content += """
            </div>
        </div>
        
        <!-- ROUND OF 32 TAB -->
        <div id="round-32" class="tab-content">
            <div class="knockout-stage">
                <div class="knockout-matches">
"""

for result in r32_results:
    orig1 = original_names.get(result['team1'], result['team1'])
    orig2 = original_names.get(result['team2'], result['team2'])
    html_content += f"""
                    <div class="knockout-match">
                        <div class="knockout-teams">
                            <div class="knockout-team {'winner' if result['winner'] == result['team1'] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig1, 32)}</span>
                                <span>{result['team1']}</span>
                            </div>
                            <span class="vs-text">vs</span>
                            <div class="knockout-team {'winner' if result['winner'] == result['team2'] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig2, 32)}</span>
                                <span>{result['team2']}</span>
                            </div>
                        </div>
                        <div class="winner-indicator">Winner: {result['winner']}</div>
                    </div>
"""

html_content += """
                </div>
            </div>
        </div>
        
        <!-- ROUND OF 16 TAB -->
        <div id="round-16" class="tab-content">
            <div class="knockout-stage">
                <div class="knockout-matches">
"""

for result in r16_results:
    orig1 = original_names.get(result['team1'], result['team1'])
    orig2 = original_names.get(result['team2'], result['team2'])
    html_content += f"""
                    <div class="knockout-match">
                        <div class="knockout-teams">
                            <div class="knockout-team {'winner' if result['winner'] == result['team1'] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig1, 32)}</span>
                                <span>{result['team1']}</span>
                            </div>
                            <span class="vs-text">vs</span>
                            <div class="knockout-team {'winner' if result['winner'] == result['team2'] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig2, 32)}</span>
                                <span>{result['team2']}</span>
                            </div>
                        </div>
                        <div class="winner-indicator">Winner: {result['winner']}</div>
                    </div>
"""

html_content += """
                </div>
            </div>
        </div>
        
        <!-- QUARTER-FINALS TAB -->
        <div id="quarterfinals" class="tab-content">
            <div class="knockout-stage">
                <div class="knockout-matches">
"""

for result in qf_results:
    orig1 = original_names.get(result['team1'], result['team1'])
    orig2 = original_names.get(result['team2'], result['team2'])
    html_content += f"""
                    <div class="knockout-match">
                        <div class="knockout-teams">
                            <div class="knockout-team {'winner' if result['winner'] == result['team1'] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig1, 32)}</span>
                                <span>{result['team1']}</span>
                            </div>
                            <span class="vs-text">vs</span>
                            <div class="knockout-team {'winner' if result['winner'] == result['team2'] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig2, 32)}</span>
                                <span>{result['team2']}</span>
                            </div>
                        </div>
                        <div class="winner-indicator">Winner: {result['winner']}</div>
                    </div>
"""

html_content += """
                </div>
            </div>
        </div>
        
        <!-- SEMI-FINALS TAB -->
        <div id="semifinals" class="tab-content">
            <div class="knockout-stage">
                <div class="knockout-matches">
"""

for result in sf_results:
    orig1 = original_names.get(result['team1'], result['team1'])
    orig2 = original_names.get(result['team2'], result['team2'])
    html_content += f"""
                    <div class="knockout-match">
                        <div class="knockout-teams">
                            <div class="knockout-team {'winner' if result['winner'] == result['team1'] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig1, 32)}</span>
                                <span>{result['team1']}</span>
                            </div>
                            <span class="vs-text">vs</span>
                            <div class="knockout-team {'winner' if result['winner'] == result['team2'] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig2, 32)}</span>
                                <span>{result['team2']}</span>
                            </div>
                        </div>
                        <div class="winner-indicator">Winner: {result['winner']}</div>
                    </div>
"""

html_content += """
                </div>
            </div>
        </div>
        
        <!-- FINAL TAB -->
        <div id="final" class="tab-content">
            <div class="champion-banner">
                <h2>🏆 Predicted Champion</h2>
                <div class="champion-team">
"""
orig_champion = original_names.get(champion, champion)
html_content += f"""                    <span class="flag-svg">{get_flag_svg(orig_champion, 64)}</span>
                    <span>{champion}</span>
                </div>
                <div style="font-size: 1.2em; opacity: 0.9;">Probability: {champion_prob:.1%}</div>
            </div>
            
            <div class="podium">
                <div class="podium-place first">
                    <div class="podium-medal">🥇</div>
                    <div style="font-size: 1.2em; font-weight: 700; color: #FFD700;">Champion</div>
                    <div class="podium-team">
                        <span class="flag-svg">{get_flag_svg(orig_champion, 40)}</span>
                        <span>{champion}</span>
                    </div>
                </div>
                <div class="podium-place second">
                    <div class="podium-medal">🥈</div>
                    <div style="font-size: 1.2em; font-weight: 700; color: #C0C0C0;">Runner-up</div>
                    <div class="podium-team">
"""
orig_runner = original_names.get(runner_up, runner_up)
html_content += f"""                        <span class="flag-svg">{get_flag_svg(orig_runner, 40)}</span>
                        <span>{runner_up}</span>
                    </div>
                </div>
                <div class="podium-place third">
                    <div class="podium-medal">🥉</div>
                    <div style="font-size: 1.2em; font-weight: 700; color: #CD7F32;">Third Place</div>
                    <div class="podium-team">
"""
orig_third = original_names.get(third_place_winner, third_place_winner)
html_content += f"""                        <span class="flag-svg">{get_flag_svg(orig_third, 40)}</span>
                        <span>{third_place_winner}</span>
                    </div>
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
"""
orig_f1 = original_names.get(final_match[0], final_match[0])
orig_f2 = original_names.get(final_match[1], final_match[1])
html_content += f"""                                <span class="flag-svg">{get_flag_svg(orig_f1, 32)}</span>
                                <span>{final_match[0]}</span>
                            </div>
                            <span class="vs-text">vs</span>
                            <div class="knockout-team {'winner' if champion == final_match[1] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig_f2, 32)}</span>
                                <span>{final_match[1]}</span>
                            </div>
                        </div>
                        <div class="winner-indicator">🏆 Champion: {champion}</div>
                    </div>
                    
                    <div class="knockout-match">
                        <div class="knockout-teams">
                            <div class="knockout-team {'winner' if third_place_winner == third_place_match[0] else ''}">
"""
orig_t1 = original_names.get(third_place_match[0], third_place_match[0])
orig_t2 = original_names.get(third_place_match[1], third_place_match[1])
html_content += f"""                                <span class="flag-svg">{get_flag_svg(orig_t1, 32)}</span>
                                <span>{third_place_match[0]}</span>
                            </div>
                            <span class="vs-text">vs</span>
                            <div class="knockout-team {'winner' if third_place_winner == third_place_match[1] else ''}">
                                <span class="flag-svg">{get_flag_svg(orig_t2, 32)}</span>
                                <span>{third_place_match[1]}</span>
                            </div>
                        </div>
                        <div class="winner-indicator">🥉 Third Place: {third_place_winner}</div>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="model-info">
            <h3>About These Predictions</h3>
            <p>Machine learning models trained on historical World Cup data</p>
            <p>v5 Model: FIFA Elo + Coach Performance + Team Cohesion</p>
            <p>Tie-break Model: 5 features including penalty shootout statistics</p>
            <p>Group standings based on 10,000 Monte Carlo simulations</p>
        </div>
    </div>
    
    <script>
        function showTab(tabId) {{
            // Hide all tabs
            const tabs = document.querySelectorAll('.tab-content');
            tabs.forEach(tab => tab.classList.remove('active'));
            
            // Remove active from all buttons
            const buttons = document.querySelectorAll('.tab-button');
            buttons.forEach(btn => btn.classList.remove('active'));
            
            // Show selected tab
            document.getElementById(tabId).classList.add('active');
            
            // Activate clicked button
            event.target.classList.add('active');
        }}
    </script>
</body>
</html>
"""

# Save HTML file
output_file = 'wc2026_complete_predictions.html'
with open(output_file, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"\n✓ Tabbed HTML visualization saved to: {output_file}")
print("\n" + "=" * 80)
print("TOURNAMENT PREDICTION COMPLETE!")
print("=" * 80)
print(f"\n🏆 Champion: {champion}")
print(f"🥈 Runner-up: {runner_up}")
print(f"🥉 Third place: {third_place_winner}")
print(f"\nOpen {output_file} to explore predictions phase by phase!")
