"""Automated coach data extraction from Wikipedia with improved parsing"""
import pandas as pd
import httpx
from bs4 import BeautifulSoup
import re
import time
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')

def extract_coach_data(coach_name, team_name):
    """Extract coach World Cup and managerial data from Wikipedia"""
    result = {
        'team_name': team_name,
        'head_coach': coach_name,
        'coach_wc_appearances': 0,
        'coach_wc_best_result_numeric': 0,  # 1=Champions, 2=Runners-up, 3=Third, 4=Fourth, 5=Participated
        'coach_wins': 0,
        'coach_draws': 0,
        'coach_losses': 0,
        'coach_total_matches': 0,
        'extraction_notes': ''
    }
    
    try:
        # Try multiple URL patterns for disambiguation
        search_name = coach_name.strip().replace(' ', '_')
        urls_to_try = [
            f'https://en.wikipedia.org/wiki/{search_name}',
            f'https://en.wikipedia.org/wiki/{search_name}_(football_manager)',
            f'https://en.wikipedia.org/wiki/{search_name}_(footballer)',
            f'https://en.wikipedia.org/wiki/{search_name}_(footballer,_born_1961)',
            f'https://en.wikipedia.org/wiki/{search_name}_(footballer,_born_1962)',
            f'https://en.wikipedia.org/wiki/{search_name}_(footballer,_born_1963)',
            f'https://en.wikipedia.org/wiki/{search_name}_(footballer,_born_1964)',
            f'https://en.wikipedia.org/wiki/{search_name}_(footballer,_born_1965)',
        ]
        
        response = None
        for url in urls_to_try:
            try:
                response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30, follow_redirects=True)
                if response.status_code == 200:
                    break
            except:
                continue
        
        if not response or response.status_code != 200:
            raise ValueError(f"Could not find Wikipedia page for {coach_name}")
        
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # 1. Extract World Cup achievements from infobox medal record
        # Look for WC data from ANY national team the coach has managed
        infobox = soup.find('table', class_='infobox')
        if infobox:
            for row in infobox.find_all('tr'):
                th = row.find('th')
                if th and 'medal record' in th.get_text().lower():
                    text = th.get_text()
                    parts = re.split(r'Representing', text, flags=re.IGNORECASE)
                    
                    wc_years = {}
                    for part in parts:
                        # Accept ANY "as manager" or "as coach" section, regardless of which team
                        if 'as manager' in part.lower() or 'as coach' in part.lower():
                            # Find FIFA World Cup section
                            wc_match = re.search(
                                r'FIFA World Cup(.*?)(?:UEFA|Copa|CONMEBOL|African|Asian|Gold Cup|$)', 
                                part, 
                                re.DOTALL | re.IGNORECASE
                            )
                            
                            if wc_match:
                                wc_section = wc_match.group(1)
                                
                                # Extract labeled results with numeric mapping
                                for match in re.finditer(r'(Winner|Champion|Runner-up|Third place|Fourth place)\s*(\d{4})', wc_section, re.IGNORECASE):
                                    result_type = match.group(1).lower()
                                    year = int(match.group(2))
                                    
                                    if 'winner' in result_type or 'champion' in result_type:
                                        wc_years[year] = 1  # Champions
                                    elif 'runner' in result_type:
                                        wc_years[year] = 2  # Runners-up
                                    elif 'third' in result_type:
                                        wc_years[year] = 3  # Third place
                                    elif 'fourth' in result_type:
                                        wc_years[year] = 4  # Fourth place
                                
                                # Check for unlabeled years or tournament names (e.g., "2018 Russia")
                                # Pattern: year followed by optional country name
                                unlabeled = re.findall(r'(\d{4})\s*(?:[A-Z][a-z]+)?', wc_section)
                                for year_str in unlabeled:
                                    year = int(year_str)
                                    if year not in wc_years and 1990 <= year <= 2026:
                                        wc_years[year] = 5  # Participated (no medal info)
                    
                    if wc_years:
                        result['coach_wc_appearances'] = len(wc_years)
                        # Best result is lowest number (1=best)
                        result['coach_wc_best_result_numeric'] = min(wc_years.values())
                        
                        result['extraction_notes'] += f"WC years: {sorted(wc_years.keys())}; "
        
        # 2. Extract national team W-D-L from managerial tables
        best_match = None
        best_match_total = 0
        previous_national_teams = []
        
        for table in soup.find_all('table', class_='wikitable'):
            # Look for rows containing the national team name
            rows = table.find_all('tr')
            for row in rows:
                cells = row.find_all(['td', 'th'])
                if not cells or len(cells) < 4:
                    continue
                
                first_cell = cells[0].get_text(strip=True)
                
                # Check if this is ANY national team (not club)
                # National teams typically don't have club suffixes
                is_club = any(club_word in first_cell for club_word in 
                             ['FC', 'United', 'City', 'Athletic', 'Rovers', 'Wanderers', 
                # Only match the EXACT current team name or "TeamName Total"
                is_current_team = (first_cell == team_name or first_cell == f"{team_name} Total")
                is_national_team = (not is_club and first_cell not in ['Team', 'Total', ''] and len(first_cell) > 2)
                
                # Only extract W-D-L for the CURRENT team
                if is_current_team:
                    # Try to extract W-D-L
                    numeric_cells = []
                    for cell in cells[1:]:
                        text = cell.get_text(strip=True)
                        # Skip date/text
                        if any(word in text.lower() for word in ['present', 'july', 'june', 'january', 'february', 'march', 'april', 'may', 'august', 'september', 'october', 'november', 'december']):
                            continue
                        try:
                            num = int(text)
                            numeric_cells.append(num)
                        except:
                            continue
                    
                    # Parse based on format: G, W, D, L
                    if len(numeric_cells) >= 4:
                        total_matches = numeric_cells[0]
                        
                        # Sanity check: national team coaches rarely have >500 matches
                        if total_matches <= 500:
                            # Prefer "TeamName Total" over just "TeamName"
                            if 'Total' in first_cell or total_matches > best_match_total:
                                best_match = {
                                    'total': numeric_cells[0],
                                    'wins': numeric_cells[1],
                                    'draws': numeric_cells[2],
                                    'losses': numeric_cells[3],
                                    'type': first_cell
                                }
                                    'type': first_cell
                            }
                            best_match_total = total_matches
                        
                        # Track other national teams for reference
                        if is_national_team and not is_current_team and 'Total' not in first_cell:
                            previous_national_teams.append(first_cell)
        
        if best_match:
            result['coach_total_matches'] = best_match['total']
            result['coach_wins'] = best_match['wins']
            result['coach_draws'] = best_match['draws']
            result['coach_losses'] = best_match['losses']
            result['extraction_notes'] += f"Found {best_match['type']} with W-D-L"
        
        # 3. If coach has WC appearances from previous team, note it
        if result['coach_wc_appearances'] > 0 and previous_national_teams:
            result['extraction_notes'] += f"; Prev teams: {', '.join(set(previous_national_teams))}"
        
        # 4. If no W-D-L found but WC data exists
        if result['coach_total_matches'] == 0 and result['coach_wc_appearances'] > 0:
            result['extraction_notes'] += "; No W-D-L for current team"
        
    except Exception as e:
        result['extraction_notes'] = f"Error: {str(e)[:100]}"
    
    return result


# Load coach list
coaches_df = pd.read_parquet('data/bronze/head_coaches/head_coaches_20260606_091023.parquet')

print("="*80)
print(f"EXTRACTING DATA FOR {len(coaches_df)} COACHES (IMPROVED)")
print("="*80)

results = []

for idx, row in coaches_df.iterrows():
    team_name = row['team_name']
    coach_name = row['head_coach']
    
    print(f"[{idx+1}/{len(coaches_df)}] {coach_name} ({team_name})...", end=' ')
    
    coach_data = extract_coach_data(coach_name, team_name)
    results.append(coach_data)
    
    wc_label = f"WC:{coach_data['coach_wc_appearances']}"
    if coach_data['coach_wc_best_result_numeric'] > 0:
        wc_label += f"(best:{coach_data['coach_wc_best_result_numeric']})"
    print(f"✓ {wc_label} W:{coach_data['coach_wins']}")
    
    time.sleep(0.5)  # Rate limiting

# Save to CSV
output_file = f"data/bronze/head_coaches/head_coaches_llm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
output_df = pd.DataFrame(results)
output_df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\n{'='*80}")
print(f"✓ Saved {len(output_df)} coach records")
print(f"  File: {output_file}")
print(f"{'='*80}")

# Show summary
print(f"\nSummary:")
print(f"  Coaches with WC experience: {len(output_df[output_df['coach_wc_appearances'] > 0])}")
print(f"  Coaches with W-D-L data: {len(output_df[output_df['coach_total_matches'] > 0])}")
print(f"\nBest Result Distribution:")
for i in range(1, 6):
    count = len(output_df[output_df['coach_wc_best_result_numeric'] == i])
    if count > 0:
        labels = {1: 'Champions', 2: 'Runners-up', 3: 'Third place', 4: 'Fourth place', 5: 'Participated'}
        print(f"  {labels[i]}: {count}")
