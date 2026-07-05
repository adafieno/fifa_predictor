"""Extract coach WC data from FIFA World Cup squad pages"""
import pandas as pd
import httpx
from bs4 import BeautifulSoup
import re
import time
from datetime import datetime
from collections import defaultdict

# World Cup tournaments to scrape (most recent first)
WC_TOURNAMENTS = [
    {'year': 2022, 'url': 'https://en.wikipedia.org/wiki/2022_FIFA_World_Cup_squads'},
    {'year': 2018, 'url': 'https://en.wikipedia.org/wiki/2018_FIFA_World_Cup_squads'},
    {'year': 2014, 'url': 'https://en.wikipedia.org/wiki/2014_FIFA_World_Cup_squads'},
    {'year': 2010, 'url': 'https://en.wikipedia.org/wiki/2010_FIFA_World_Cup_squads'},
    {'year': 2006, 'url': 'https://en.wikipedia.org/wiki/2006_FIFA_World_Cup_squads'},
    {'year': 2002, 'url': 'https://en.wikipedia.org/wiki/2002_FIFA_World_Cup_squads'},
    {'year': 1998, 'url': 'https://en.wikipedia.org/wiki/1998_FIFA_World_Cup_squads'},
]

# Final standings URLs to get placements
WC_STANDINGS = {
    2022: 'https://en.wikipedia.org/wiki/2022_FIFA_World_Cup',
    2018: 'https://en.wikipedia.org/wiki/2018_FIFA_World_Cup',
    2014: 'https://en.wikipedia.org/wiki/2014_FIFA_World_Cup',
    2010: 'https://en.wikipedia.org/wiki/2010_FIFA_World_Cup',
    2006: 'https://en.wikipedia.org/wiki/2006_FIFA_World_Cup',
    2002: 'https://en.wikipedia.org/wiki/2002_FIFA_World_Cup',
    1998: 'https://en.wikipedia.org/wiki/1998_FIFA_World_Cup',
}

def get_wc_standings(year):
    """Get final standings (Champion, Runner-up, Third place, Fourth place) for a WC"""
    url = WC_STANDINGS.get(year)
    if not url:
        return {}
    
    try:
        response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30, follow_redirects=True)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        standings = {}
        
        # Look for tournament bracket or final standings table
        # Pattern: find "Final" or "Final standings" sections
        for header in soup.find_all(['h2', 'h3']):
            header_text = header.get_text().lower()
            if 'final' in header_text or 'knockout' in header_text:
                # Look for the results in nearby tables or text
                next_element = header.find_next_sibling()
                while next_element and next_element.name not in ['h2', 'h3']:
                    if next_element.name == 'table':
                        # Parse table for final results
                        rows = next_element.find_all('tr')
                        for row in rows:
                            cells = row.find_all(['td', 'th'])
                            for cell in cells:
                                # Look for team links
                                link = cell.find('a', href=re.compile(r'wiki/.*_national_football_team'))
                                if link:
                                    team_name = link.get('title', '').replace(' national football team', '')
                                    # Simple heuristic: first team found in final section is likely champion
                                    if team_name and team_name not in standings:
                                        position = len(standings) + 1
                                        standings[team_name] = position
                    next_element = next_element.find_next_sibling()
        
        # Alternative: Look for explicit "Winners", "Runners-up", "Third place" sections
        for link in soup.find_all('a', href=re.compile(r'wiki/.*_national_football_team')):
            parent_th = link.find_parent('th')
            if parent_th:
                th_text = parent_th.get_text().lower()
                team_name = link.get('title', '').replace(' national football team', '')
                
                if 'champion' in th_text or 'winner' in th_text:
                    standings[team_name] = 1
                elif 'runner' in th_text:
                    standings[team_name] = 2
                elif 'third' in th_text:
                    standings[team_name] = 3
                elif 'fourth' in th_text:
                    standings[team_name] = 4
        
        return standings
        
    except Exception as e:
        print(f"  Warning: Could not get standings for {year}: {e}")
        return {}


def extract_coaches_from_wc(year, url):
    """Extract all coaches from a World Cup squad page"""
    print(f"\nScraping {year} World Cup...")
    
    try:
        response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30, follow_redirects=True)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        coaches = []
        
        # Get standings for this WC
        standings = get_wc_standings(year)
        print(f"  Found standings for {len(standings)} teams")
        
        # Find all team sections (usually h3 headers with country names)
        for header in soup.find_all(['h2', 'h3']):
            # Check if this is a country header
            header_text = header.get_text(strip=True)
            
            # Skip non-country headers
            if any(skip in header_text.lower() for skip in ['group', 'content', 'navigation', 'references', 'external']):
                continue
            
            # Look for coach info after this header
            next_element = header.find_next_sibling()
            team_name = None
            coach_name = None
            
            while next_element and next_element.name not in ['h2', 'h3']:
                # Look for coach/manager mention
                if next_element.name in ['p', 'div', 'table']:
                    text = next_element.get_text()
                    
                    # Pattern: "Coach: Name" or "Manager: Name"
                    coach_match = re.search(r'(?:Coach|Manager):\s*([A-ZÀ-ÿ][A-Za-zÀ-ÿ\s\'-]+?)(?:\n|\(|$)', text)
                    if coach_match:
                        coach_name = coach_match.group(1).strip()
                        team_name = header_text.strip()
                        break
                
                next_element = next_element.find_next_sibling()
            
            if coach_name and team_name:
                # Determine placement
                placement = standings.get(team_name, 5)  # 5 = participated but no medal
                
                coaches.append({
                    'year': year,
                    'team': team_name,
                    'coach': coach_name,
                    'placement': placement
                })
                print(f"  ✓ {team_name}: {coach_name} (position: {placement})")
        
        return coaches
        
    except Exception as e:
        print(f"  Error scraping {year}: {e}")
        return []


print("="*80)
print("EXTRACTING COACH DATA FROM FIFA WORLD CUP SQUAD PAGES")
print("="*80)

all_coaches = []

for tournament in WC_TOURNAMENTS:
    coaches = extract_coaches_from_wc(tournament['year'], tournament['url'])
    all_coaches.extend(coaches)
    time.sleep(1)

# Build coach database by aggregating all appearances
coach_db = defaultdict(lambda: {
    'wc_years': [],
    'best_result': 5,  # 1=Champion, 2=Runner-up, 3=Third, 4=Fourth, 5=Participated
    'teams': set()
})

for entry in all_coaches:
    coach_name = entry['coach']
    coach_db[coach_name]['wc_years'].append(entry['year'])
    coach_db[coach_name]['best_result'] = min(coach_db[coach_name]['best_result'], entry['placement'])
    coach_db[coach_name]['teams'].add(entry['team'])

print(f"\n{'='*80}")
print(f"FOUND {len(coach_db)} UNIQUE COACHES")
print(f"{'='*80}")

# Load current WC2026 coach list
current_coaches_df = pd.read_parquet('data/bronze/head_coaches/head_coaches_20260606_091023.parquet')

# Match current coaches with WC database
results = []
for _, row in current_coaches_df.iterrows():
    team_name = row['team_name']
    coach_name = row['head_coach']
    
    wc_data = coach_db.get(coach_name)
    
    if wc_data:
        wc_apps = len(wc_data['wc_years'])
        best_result = wc_data['best_result']
        prev_teams = ', '.join(wc_data['teams'] - {team_name})
        
        results.append({
            'team_name': team_name,
            'head_coach': coach_name,
            'coach_wc_appearances': wc_apps,
            'coach_wc_best_result_numeric': best_result,
            'coach_wc_years': str(sorted(wc_data['wc_years'])),
            'coach_wc_previous_teams': prev_teams if prev_teams else None
        })
        print(f"✓ {coach_name} ({team_name}): {wc_apps} WC, best={best_result}")
    else:
        results.append({
            'team_name': team_name,
            'head_coach': coach_name,
            'coach_wc_appearances': 0,
            'coach_wc_best_result_numeric': 0,
            'coach_wc_years': None,
            'coach_wc_previous_teams': None
        })

# Save WC-specific data
output_file = f"data/bronze/head_coaches/head_coaches_wc_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
output_df = pd.DataFrame(results)
output_df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\n{'='*80}")
print(f"✓ Saved {len(output_df)} coach records")
print(f"  File: {output_file}")
print(f"  Coaches with WC experience: {len(output_df[output_df['coach_wc_appearances'] > 0])}")
print(f"{'='*80}")
