"""Extract coach WC data from LLM-read Wikipedia pages"""
import pandas as pd
from datetime import datetime

# 2022 WC Coaches (manually extracted from fetch_webpage)
# placement: 1=Champion, 2=Runner-up, 3=Third, 4=Fourth, 0=Participated (exact position unknown)
wc_2022_coaches = {
    'Gustavo Alfaro': {'team': 'Ecuador', 'year': 2022, 'placement': 0},  # Group stage
    'Louis van Gaal': {'team': 'Netherlands', 'year': 2022, 'placement': 0},  # Quarter-finals
    'Félix Sánchez': {'team': 'Qatar', 'year': 2022, 'placement': 0},  # Group stage
    'Gareth Southgate': {'team': 'England', 'year': 2022, 'placement': 0},  # Quarter-finals
    'Carlos Queiroz': {'team': 'Iran', 'year': 2022, 'placement': 0},  # Group stage
    'Gregg Berhalter': {'team': 'United States', 'year': 2022, 'placement': 0},  # Round of 16
    'Rob Page': {'team': 'Wales', 'year': 2022, 'placement': 0},  # Group stage
    'Lionel Scaloni': {'team': 'Argentina', 'year': 2022, 'placement': 1},  # CHAMPION
    'Gerardo Martino': {'team': 'Mexico', 'year': 2022, 'placement': 0},  # Group stage
    'Czesław Michniewicz': {'team': 'Poland', 'year': 2022, 'placement': 0},  # Round of 16
    'Hervé Renard': {'team': 'Saudi Arabia', 'year': 2022, 'placement': 0},  # Group stage
    'Graham Arnold': {'team': 'Australia', 'year': 2022, 'placement': 0},  # Round of 16
    'Kasper Hjulmand': {'team': 'Denmark', 'year': 2022, 'placement': 0},  # Group stage
    'Didier Deschamps': {'team': 'France', 'year': 2022, 'placement': 2},  # RUNNER-UP
    'Jalel Kadri': {'team': 'Tunisia', 'year': 2022, 'placement': 0},  # Group stage
    'Luis Fernando Suárez': {'team': 'Costa Rica', 'year': 2022, 'placement': 0},  # Group stage
    'Hans-Dieter Flick': {'team': 'Germany', 'year': 2022, 'placement': 0},  # Group stage
    'Hajime Moriyasu': {'team': 'Japan', 'year': 2022, 'placement': 0},  # Round of 16
    'Luis Enrique': {'team': 'Spain', 'year': 2022, 'placement': 0},  # Round of 16
    'Roberto Martínez': {'team': 'Belgium', 'year': 2022, 'placement': 0},  # Group stage
    'John Herdman': {'team': 'Canada', 'year': 2022, 'placement': 0},  # Group stage
    'Zlatko Dalić': {'team': 'Croatia', 'year': 2022, 'placement': 3},  # THIRD PLACE
    'Walid Regragui': {'team': 'Morocco', 'year': 2022, 'placement': 4},  # FOURTH PLACE
    'Tite': {'team': 'Brazil', 'year': 2022, 'placement': 0},  # Quarter-finals
    'Rigobert Song': {'team': 'Cameroon', 'year': 2022, 'placement': 0},  # Group stage
    'Dragan Stojković': {'team': 'Serbia', 'year': 2022, 'placement': 0},  # Group stage
    'Murat Yakin': {'team': 'Switzerland', 'year': 2022, 'placement': 0},  # Round of 16
    'Otto Addo': {'team': 'Ghana', 'year': 2022, 'placement': 0},  # Group stage
    'Fernando Santos': {'team': 'Portugal', 'year': 2022, 'placement': 0},  # Quarter-finals
    'Paulo Bento': {'team': 'South Korea', 'year': 2022, 'placement': 0},  # Round of 16
    'Diego Alonso': {'team': 'Uruguay', 'year': 2022, 'placement': 0},  # Group stage
    'Senegal - Aliou Cissé': {'team': 'Senegal', 'year': 2022, 'placement': 0},  # Round of 16 (missed earlier)
}

# Build comprehensive coach WC database
coach_wc_history = {}

# Add 2022 data
for coach, data in wc_2022_coaches.items():
    clean_name = coach.replace('Senegal - ', '')
    if clean_name not in coach_wc_history:
        coach_wc_history[clean_name] = []
    coach_wc_history[clean_name].append({
        'year': data['year'],
        'team': data['team'],
        'placement': data['placement']
    })

# Add historical data for repeat coaches
# Didier Deschamps
coach_wc_history['Didier Deschamps'].append({'year': 2018, 'team': 'France', 'placement': 1})  # CHAMPION 2018
coach_wc_history['Didier Deschamps'].append({'year': 2014, 'team': 'France', 'placement': 0})  # Quarter-finals

# Zlatko Dalić
coach_wc_history['Zlatko Dalić'].append({'year': 2018, 'team': 'Croatia', 'placement': 2})  # RUNNER-UP 2018

# Roberto Martínez
coach_wc_history['Roberto Martínez'].append({'year': 2018, 'team': 'Belgium', 'placement': 3})  # THIRD PLACE 2018

# Carlos Queiroz (coached at multiple WCs)
coach_wc_history['Carlos Queiroz'].append({'year': 2018, 'team': 'Iran', 'placement': 0})
coach_wc_history['Carlos Queiroz'].append({'year': 2014, 'team': 'Iran', 'placement': 0})
coach_wc_history['Carlos Queiroz'].append({'year': 2010, 'team': 'Portugal', 'placement': 0})

# Javier Aguirre (Mexico 2002, 2010; Japan 2014?)
if 'Javier Aguirre' not in coach_wc_history:
    coach_wc_history['Javier Aguirre'] = []
coach_wc_history['Javier Aguirre'].append({'year': 2002, 'team': 'Mexico', 'placement': 0})
coach_wc_history['Javier Aguirre'].append({'year': 2010, 'team': 'Mexico', 'placement': 0})

# Calculate aggregated stats
coach_summary = {}
for coach, history in coach_wc_history.items():
    # Find best result (1=best, 4=fourth, 0=participated but position unknown)
    # Ignore 0 when finding best result, only consider actual placements 1-4
    placements = [entry['placement'] for entry in history if entry['placement'] > 0]
    best_result = min(placements) if placements else 0
    
    wc_count = len(history)
    years = [str(entry['year']) for entry in history]
    teams = [f"{entry['team']} ({entry['year']})" for entry in history]
    
    coach_summary[coach] = {
        'wc_appearances': wc_count,
        'wc_best_result_numeric': best_result,
        'wc_years': ', '.join(years),
        'wc_teams': '; '.join(teams)
    }

# Load WC2026 coaches
current_df = pd.read_parquet('data/bronze/head_coaches/head_coaches_20260606_091023.parquet')

# Match with WC2026 coaches
results = []
for _, row in current_df.iterrows():
    team_name = row['team_name']
    coach_name = row['head_coach']
    
    if coach_name in coach_summary:
        data = coach_summary[coach_name]
        results.append({
            'team_name': team_name,
            'head_coach': coach_name,
            'coach_wc_appearances': data['wc_appearances'],
            'coach_wc_best_result_numeric': data['wc_best_result_numeric'],
            'coach_wc_years': data['wc_years'],
            'coach_wc_previous_teams': data['wc_teams']
        })
        print(f"✓ {coach_name} ({team_name}): {data['wc_appearances']} WC, best={data['wc_best_result_numeric']}")
    else:
        results.append({
            'team_name': team_name,
            'head_coach': coach_name,
            'coach_wc_appearances': 0,
            'coach_wc_best_result_numeric': 0,
            'coach_wc_years': None,
            'coach_wc_previous_teams': None
        })

# Save
output_file = f"data/bronze/head_coaches/head_coaches_wc_experience_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
output_df = pd.DataFrame(results)
output_df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\n{'='*60}")
print(f"✓ Saved {len(output_df)} coach records")
print(f"  File: {output_file}")
print(f"  Coaches with WC experience: {sum(1 for r in results if r['coach_wc_appearances'] > 0)}")
print(f"{'='*60}")

# Show coaches with experience from OTHER teams
print("\nCoaches with WC experience from DIFFERENT nations:")
for r in results:
    if r['coach_wc_appearances'] > 0 and r['coach_wc_previous_teams']:
        print(f"  {r['head_coach']} ({r['team_name']}): Previously coached {r['coach_wc_previous_teams']}")
