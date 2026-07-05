"""
Generate Complete WC2026 Tournament Predictions
Outputs interactive HTML with all predictions embedded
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
FLAG_EMOJIS = {
    'Mexico': '🇲🇽', 'South Africa': '🇿🇦', 'Korea Republic': '🇰🇷', 'Czechia': '🇨🇿',
    'Canada': '🇨🇦', 'Bosnia & Herzegovina': '🇧🇦', 'Qatar': '🇶🇦', 'Switzerland': '🇨🇭',
    'Brazil': '🇧🇷', 'Morocco': '🇲🇦', 'Haiti': '🇭🇹', 'Scotland': '🏴󐁧󐁢󐁳󐁣󐁴󐁿',
    'United States': '🇺🇸', 'Paraguay': '🇵🇾', 'Australia': '🇦🇺', 'Turkey': '🇹🇷',
    'Germany': '🇩🇪', 'Curacao': '🇨🇼', 'Ivory Coast': '🇨🇮', 'Ecuador': '🇪🇨',
    'Netherlands': '🇳🇱', 'Japan': '🇯🇵', 'Sweden': '🇸🇪', 'Tunisia': '🇹🇳',
    'Belgium': '🇧🇪', 'Egypt': '🇪🇬', 'Iran': '🇮🇷', 'New Zealand': '🇳🇿',
    'Spain': '🇪🇸', 'Cape Verde': '🇨🇻', 'Saudi Arabia': '🇸🇦', 'Uruguay': '🇺🇾',
    'France': '🇫🇷', 'Senegal': '🇸🇳', 'Iraq': '🇮🇶', 'Norway': '🇳🇴',
    'Argentina': '🇦🇷', 'Algeria': '🇩🇿', 'Austria': '🇦🇹', 'Jordan': '🇯🇴',
    'Portugal': '🇵🇹', 'DR Congo': '🇨🇩', 'Uzbekistan': '🇺🇿', 'Colombia': '🇨🇴',
    'England': '🏴󠁧󠁢󠁥󠁮󠁧󠁿', 'Croatia': '🇭🇷', 'Ghana': '🇬🇭', 'Panama': '🇵🇦'
}

# Team name normalization (PDF uses different names than our data)
TEAM_NAME_MAP = {
    'Korea Republic': 'South Korea',
    'Czechia': 'Czech Republic',
    'Bosnia & Herzegovina': 'Bosnia',
    'United States': 'United States',
    'Ivory Coast': 'Ivory Coast',
    'DR Congo': 'DR Congo',
    'Cape Verde': 'Cape Verde'
}

def normalize_team_name(name):
    """Convert PDF team names to our data team names"""
    return TEAM_NAME_MAP.get(name, name)

def get_flag(team_name):
    """Get flag emoji for team"""
    return FLAG_EMOJIS.get(team_name, '⚽')

print("=" * 80)
print("FIFA WORLD CUP 2026 - FULL TOURNAMENT PREDICTIONS")
print("=" * 80)

# Load official groups
with open('data/wc2026_official_groups.json', 'r') as f:
    tournament_data = json.load(f)

groups_dict = {}
for group_id, group_info in tournament_data['groups'].items():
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

# Generate group stage predictions
print("\n" + "=" * 80)
print("GENERATING GROUP STAGE PREDICTIONS")
print("=" * 80)

group_predictions = service.predict_group_stage(groups_dict, validate_teams=False)

# Simulate group standings
print("\n" + "=" * 80)
print("SIMULATING GROUP STANDINGS (10,000 iterations)")
print("=" * 80)

standings = service.simulate_group_standings(groups_dict, n_simulations=10000)

# Generate HTML output
print("\n" + "=" * 80)
print("GENERATING HTML VISUALIZATION")
print("=" * 80)

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FIFA World Cup 2026 Predictions</title>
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
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        
        .header {{
            text-align: center;
            color: white;
            margin-bottom: 40px;
            padding: 30px;
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.2);
        }}
        
        .header h1 {{
            font-size: 3em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        
        .header .subtitle {{
            font-size: 1.2em;
            opacity: 0.9;
        }}
        
        .header .timestamp {{
            margin-top: 10px;
            font-size: 0.9em;
            opacity: 0.7;
        }}
        
        .groups-container {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(450px, 1fr));
            gap: 25px;
            margin-bottom: 40px;
        }}
        
        .group-card {{
            background: white;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            transition: transform 0.3s ease;
        }}
        
        .group-card:hover {{
            transform: translateY(-5px);
        }}
        
        .group-header {{
            font-size: 1.8em;
            font-weight: bold;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 3px solid #667eea;
            color: #667eea;
        }}
        
        .match {{
            margin-bottom: 15px;
            padding: 12px;
            background: #f8f9fa;
            border-radius: 10px;
            border-left: 4px solid #667eea;
        }}
        
        .match-teams {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }}
        
        .team {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 1.1em;
            font-weight: 500;
        }}
        
        .team-flag {{
            font-size: 1.5em;
        }}
        
        .vs {{
            color: #999;
            font-weight: bold;
        }}
        
        .probabilities {{
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 8px;
            margin-top: 8px;
        }}
        
        .prob-bar {{
            text-align: center;
            padding: 4px 8px;
            border-radius: 5px;
            font-size: 0.85em;
            font-weight: 600;
        }}
        
        .prob-win {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }}
        
        .prob-draw {{
            background: #e9ecef;
            color: #495057;
        }}
        
        .prob-loss {{
            background: #f8d7da;
            color: #721c24;
        }}
        
        .standings-section {{
            background: white;
            border-radius: 15px;
            padding: 25px;
            margin-top: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}
        
        .standings-header {{
            font-size: 2em;
            font-weight: bold;
            margin-bottom: 20px;
            color: #667eea;
            text-align: center;
        }}
        
        .standings-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 20px;
        }}
        
        .standings-group {{
            background: #f8f9fa;
            border-radius: 10px;
            padding: 15px;
        }}
        
        .standings-group-title {{
            font-size: 1.3em;
            font-weight: bold;
            margin-bottom: 12px;
            color: #667eea;
        }}
        
        .standings-team {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px;
            margin-bottom: 8px;
            background: white;
            border-radius: 8px;
            border-left: 4px solid #28a745;
        }}
        
        .standings-team.third {{
            border-left-color: #ffc107;
        }}
        
        .standings-team.eliminated {{
            border-left-color: #dc3545;
            opacity: 0.6;
        }}
        
        .team-info {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        
        .team-position {{
            font-weight: bold;
            color: #667eea;
            min-width: 25px;
        }}
        
        .advance-prob {{
            font-weight: bold;
            padding: 5px 12px;
            border-radius: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-size: 0.9em;
        }}
        
        .elo-badge {{
            font-size: 0.8em;
            color: #999;
            margin-left: 10px;
        }}
        
        .model-info {{
            text-align: center;
            color: white;
            margin-top: 30px;
            padding: 20px;
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            border: 1px solid rgba(255, 255, 255, 0.2);
        }}
        
        .model-info h3 {{
            margin-bottom: 10px;
        }}
        
        .model-info p {{
            opacity: 0.8;
            line-height: 1.6;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>⚽ FIFA World Cup 2026</h1>
            <div class="subtitle">AI-Powered Tournament Predictions</div>
            <div class="timestamp">Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p ET')}</div>
        </div>
        
        <div class="groups-container">
"""

# Generate group predictions
for group_id in sorted(groups_dict.keys()):
    teams = groups_dict[group_id]
    html_content += f"""
            <div class="group-card">
                <div class="group-header">Group {group_id}</div>
"""
    
    # Get all matches for this group
    group_matches = group_predictions[group_predictions['group'] == group_id]
    
    for _, match in group_matches.iterrows():
        team1 = match['team1']
        team2 = match['team2']
        p_win = match['probabilities']['team1_win']
        p_draw = match['probabilities']['draw']
        p_loss = match['probabilities']['team1_loss']
        
        # Get original team names for flags
        team1_original = next((t for t in tournament_data['groups'][group_id]['teams'] 
                              if normalize_team_name(t) == team1), team1)
        team2_original = next((t for t in tournament_data['groups'][group_id]['teams'] 
                              if normalize_team_name(t) == team2), team2)
        
        html_content += f"""
                <div class="match">
                    <div class="match-teams">
                        <div class="team">
                            <span class="team-flag">{get_flag(team1_original)}</span>
                            <span>{team1}</span>
                        </div>
                        <span class="vs">vs</span>
                        <div class="team">
                            <span>{team2}</span>
                            <span class="team-flag">{get_flag(team2_original)}</span>
                        </div>
                    </div>
                    <div class="probabilities">
                        <div class="prob-bar prob-win">{team1[:12]}: {p_win:.1%}</div>
                        <div class="prob-bar prob-draw">Draw: {p_draw:.1%}</div>
                        <div class="prob-bar prob-loss">{team2[:12]}: {p_loss:.1%}</div>
                    </div>
                </div>
"""
    
    html_content += """
            </div>
"""

html_content += """
        </div>
        
        <div class="standings-section">
            <div class="standings-header">📊 Projected Group Standings</div>
            <div class="subtitle" style="text-align: center; color: #666; margin-bottom: 20px;">
                Based on 10,000 Monte Carlo simulations
            </div>
            <div class="standings-grid">
"""

# Generate standings for each group
for group_id in sorted(groups_dict.keys()):
    group_standings = standings[standings['group'] == group_id].sort_values('advance_prob', ascending=False)
    
    html_content += f"""
                <div class="standings-group">
                    <div class="standings-group-title">Group {group_id}</div>
"""
    
    for idx, (_, team_row) in enumerate(group_standings.iterrows(), 1):
        team = team_row['team']
        advance_prob = team_row['advance_prob']
        elo = team_row['elo']
        
        # Get original team name for flag
        team_original = next((t for t in tournament_data['groups'][group_id]['teams'] 
                            if normalize_team_name(t) == team), team)
        
        # Determine border color
        if idx <= 2:
            border_class = ""
        elif idx == 3:
            border_class = "third"
        else:
            border_class = "eliminated"
        
        html_content += f"""
                    <div class="standings-team {border_class}">
                        <div class="team-info">
                            <span class="team-position">{idx}</span>
                            <span class="team-flag">{get_flag(team_original)}</span>
                            <span>{team}</span>
                            <span class="elo-badge">Elo: {elo:.0f}</span>
                        </div>
                        <div class="advance-prob">{advance_prob:.1%}</div>
                    </div>
"""
    
    html_content += """
                </div>
"""

html_content += f"""
            </div>
        </div>
        
        <div class="model-info">
            <h3>🤖 Model Information</h3>
            <p>
                Predictions generated using <strong>WC2026 Predictor v5</strong> with enhanced tie-break model v2.<br>
                Features: FIFA-baseline Elo ratings, coach performance, team cohesion, goalkeeper penalty stats, historical shootout data.<br>
                Training: 48 matches from 2022 WC group stage | Validation: 60.4% accuracy, 0.976 log loss.<br>
                Tie-break model: 73.5% training accuracy, 80% validation on known shootouts (2010-2022 WC).<br>
                <em>Updated: {datetime.now().strftime('%B %d, %Y')}</em>
            </p>
        </div>
    </div>
</body>
</html>
"""

# Save HTML file
output_path = 'wc2026_predictions.html'
with open(output_path, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f"\n✓ HTML visualization saved to: {output_path}")
print("\n" + "=" * 80)
print("PREDICTION SUMMARY")
print("=" * 80)

# Print top 5 favorites to advance from each group
for group_id in sorted(groups_dict.keys()):
    group_standings = standings[standings['group'] == group_id].sort_values('advance_prob', ascending=False)
    print(f"\nGroup {group_id} - Top 2 favorites:")
    for idx, (_, row) in enumerate(group_standings.head(2).iterrows(), 1):
        print(f"  {idx}. {row['team']:20s} {row['advance_prob']:5.1%} (Elo: {row['elo']:.0f})")

print("\n" + "=" * 80)
print("✓ PREDICTIONS COMPLETE")
print("=" * 80)
print(f"\nOpen {output_path} in your browser to view interactive predictions!")
