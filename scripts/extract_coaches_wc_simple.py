"""Fetch World Cup squad pages and extract coach data via LLM reading"""
import httpx
from bs4 import BeautifulSoup
import re
import pandas as pd
from datetime import datetime

WC_TOURNAMENTS = [
    {'year': 2022, 'url': 'https://en.wikipedia.org/wiki/2022_FIFA_World_Cup_squads', 
     'champion': 'Argentina', 'runnerup': 'France', 'third': 'Croatia', 'fourth': 'Morocco'},
    {'year': 2018, 'url': 'https://en.wikipedia.org/wiki/2018_FIFA_World_Cup_squads',
     'champion': 'France', 'runnerup': 'Croatia', 'third': 'Belgium', 'fourth': 'England'},
    {'year': 2014, 'url': 'https://en.wikipedia.org/wiki/2014_FIFA_World_Cup_squads',
     'champion': 'Germany', 'runnerup': 'Argentina', 'third': 'Netherlands', 'fourth': 'Brazil'},
    {'year': 2010, 'url': 'https://en.wikipedia.org/wiki/2010_FIFA_World_Cup_squads',
     'champion': 'Spain', 'runnerup': 'Netherlands', 'third': 'Germany', 'fourth': 'Uruguay'},
    {'year': 2006, 'url': 'https://en.wikipedia.org/wiki/2006_FIFA_World_Cup_squads',
     'champion': 'Italy', 'runnerup': 'France', 'third': 'Germany', 'fourth': 'Portugal'},
]

def extract_coaches_from_wc_page(year, url, champion, runnerup, third, fourth):
    """Extract all coaches from a WC squad page"""
    print(f"\n{'='*60}")
    print(f"Fetching {year} World Cup squads...")
    print(f"{'='*60}")
    
    response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30, follow_redirects=True)
    soup = BeautifulSoup(response.content, 'html.parser')
    
    # Remove unwanted elements
    for element in soup.find_all(['script', 'style', 'nav', 'footer']):
        element.decompose()
    
    content = soup.find('div', {'id': 'mw-content-text'})
    if not content:
        return []
    
    text = content.get_text('\n', strip=True)
    
    # Extract coach mentions using pattern matching
    # Pattern: "Coach: Name" followed by team name
    coaches = []
    
    # Split by lines and look for "Coach:" pattern
    lines = text.split('\n')
    current_team = None
    
    for i, line in enumerate(lines):
        # Detect team headers (usually country names in edit sections)
        # Simple heuristic: short lines that might be country names
        if line.strip() and len(line.strip()) < 50 and not line.startswith('[') and 'edit' not in line.lower():
            # Could be a team name
            potential_team = line.strip()
            if potential_team and not any(skip in potential_team.lower() for skip in 
                ['group', 'coach', 'player', 'note', 'ref', 'squad', 'final', 'preliminary']):
                current_team = potential_team
        
        # Look for "Coach:" lines
        if line.startswith('Coach:'):
            coach_name = line.replace('Coach:', '').strip()
            # Clean up any trailing text
            coach_name = re.split(r'[\[\(]', coach_name)[0].strip()
            
            if coach_name and current_team:
                # Determine placement
                placement = 5  # Default: participated
                if current_team == champion:
                    placement = 1
                elif current_team == runnerup:
                    placement = 2
                elif current_team == third:
                    placement = 3
                elif current_team == fourth:
                    placement = 4
                
                coaches.append({
                    'year': year,
                    'team': current_team,
                    'coach': coach_name,
                    'placement': placement
                })
                print(f"  ✓ {current_team}: {coach_name} (position: {placement})")
    
    return coaches


# Extract from all tournaments
all_coaches = []

for tournament in WC_TOURNAMENTS:
    coaches = extract_coaches_from_wc_page(
        tournament['year'],
        tournament['url'],
        tournament['champion'],
        tournament['runnerup'],
        tournament['third'],
        tournament['fourth']
    )
    all_coaches.extend(coaches)

# Build coach database
coach_wc_data = {}

for entry in all_coaches:
    coach_name = entry['coach']
    
    if coach_name not in coach_wc_data:
        coach_wc_data[coach_name] = {
            'wc_years': [],
            'best_result': 5,
            'teams': []
        }
    
    coach_wc_data[coach_name]['wc_years'].append(entry['year'])
    coach_wc_data[coach_name]['best_result'] = min(coach_wc_data[coach_name]['best_result'], entry['placement'])
    coach_wc_data[coach_name]['teams'].append(f"{entry['team']} ({entry['year']})")

print(f"\n{'='*60}")
print(f"EXTRACTED {len(coach_wc_data)} UNIQUE COACHES")
print(f"{'='*60}")

# Load current WC2026 coaches
current_coaches_df = pd.read_parquet('data/bronze/head_coaches/head_coaches_20260606_091023.parquet')

# Match and merge
results = []

for _, row in current_coaches_df.iterrows():
    team_name = row['team_name']
    coach_name = row['head_coach']
    
    wc_data = coach_wc_data.get(coach_name, None)
    
    if wc_data:
        results.append({
            'team_name': team_name,
            'head_coach': coach_name,
            'coach_wc_appearances': len(wc_data['wc_years']),
            'coach_wc_best_result_numeric': wc_data['best_result'],
            'coach_wc_years': ', '.join(map(str, sorted(wc_data['wc_years']))),
            'coach_wc_teams': '; '.join(wc_data['teams'])
        })
        print(f"✓ {coach_name} ({team_name}): {len(wc_data['wc_years'])} WC, best={wc_data['best_result']}")
    else:
        results.append({
            'team_name': team_name,
            'head_coach': coach_name,
            'coach_wc_appearances': 0,
            'coach_wc_best_result_numeric': 0,
            'coach_wc_years': None,
            'coach_wc_teams': None
        })

# Save
output_file = f"data/bronze/head_coaches/head_coaches_wc_only_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
output_df = pd.DataFrame(results)
output_df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\n{'='*60}")
print(f"✓ Saved WC data for {len(output_df)} coaches")
print(f"  File: {output_file}")
print(f"  Coaches with WC experience: {len(output_df[output_df['coach_wc_appearances'] > 0])}")
print(f"{'='*60}")
