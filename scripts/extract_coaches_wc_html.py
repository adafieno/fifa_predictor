"""Extract coach data from WC squad pages using HTML structure"""
import httpx
from bs4 import BeautifulSoup
import re
import pandas as pd
from datetime import datetime
from collections import defaultdict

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

def extract_coaches_from_wc(year, url, champion, runnerup, third, fourth):
    """Extract coaches using HTML structure"""
    print(f"\nFetching {year} World Cup...")
    
    response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30, follow_redirects=True)
    soup = BeautifulSoup(response.content, 'html.parser')
    
    coaches = []
    
    # Find all h3 headers (country sections)
    for header in soup.find_all('h3'):
        team_name = header.get_text(strip=True).replace('[edit]', '').strip()
        
        # Skip non-country headers
        if any(skip in team_name.lower() for skip in ['group', 'note', 'reference', 'external']):
            continue
        
        # Look for coach info after this header
        next_el = header.find_next_sibling()
        coach_name = None
        
        while next_el and next_el.name not in ['h2', 'h3']:
            if next_el.name == 'p':
                text = next_el.get_text()
                # Look for "Coach:" pattern
                match = re.search(r'Coach:\s*([A-ZÀ-ÿ][^\n\[\(]+)', text)
                if match:
                    coach_name = match.group(1).strip()
                    break
            next_el = next_el.find_next_sibling()
        
        if coach_name and team_name:
            # Determine placement
            placement = 5
            if team_name == champion:
                placement = 1
            elif team_name == runnerup:
                placement = 2
            elif team_name == third:
                placement = 3
            elif team_name == fourth:
                placement = 4
            
            coaches.append({
                'year': year,
                'team': team_name,
                'coach': coach_name,
                'placement': placement
            })
            print(f"  ✓ {team_name}: {coach_name} (pos: {placement})")
    
    return coaches


# Extract all
all_coaches = []
for tournament in WC_TOURNAMENTS:
    coaches = extract_coaches_from_wc(**tournament)
    all_coaches.extend(coaches)

# Aggregate by coach
coach_db = defaultdict(lambda: {'years': [], 'best': 5, 'teams': []})

for entry in all_coaches:
    name = entry['coach']
    coach_db[name]['years'].append(entry['year'])
    coach_db[name]['best'] = min(coach_db[name]['best'], entry['placement'])
    coach_db[name]['teams'].append(f"{entry['team']} ({entry['year']})")

print(f"\n{'='*60}")
print(f"Found {len(coach_db)} unique coaches across all WCs")
print(f"{'='*60}")

# Match with current WC2026 coaches
current_df = pd.read_parquet('data/bronze/head_coaches/head_coaches_20260606_091023.parquet')

results = []
for _, row in current_df.iterrows():
    wc_data = coach_db.get(row['head_coach'])
    
    if wc_data:
        results.append({
            'team_name': row['team_name'],
            'head_coach': row['head_coach'],
            'coach_wc_appearances': len(wc_data['years']),
            'coach_wc_best_result_numeric': wc_data['best'],
            'coach_wc_years': ', '.join(map(str, sorted(wc_data['years']))),
            'coach_wc_teams': '; '.join(wc_data['teams'])
        })
    else:
        results.append({
            'team_name': row['team_name'],
            'head_coach': row['head_coach'],
            'coach_wc_appearances': 0,
            'coach_wc_best_result_numeric': 0,
            'coach_wc_years': None,
            'coach_wc_teams': None
        })

output_file = f"data/bronze/head_coaches/head_coaches_wc_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
pd.DataFrame(results).to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\n✓ Saved: {output_file}")
print(f"  Coaches with WC experience: {sum(1 for r in results if r['coach_wc_appearances'] > 0)}")
