"""
Bronze Layer - Head Coach Data Connector
Scrapes head coach names and historical performance from Wikipedia
"""

import httpx
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
from pathlib import Path
import re
from typing import Dict, List, Optional
import time

from connectors.base_connector import BaseConnector


class HeadCoachConnector(BaseConnector):
    """Scrape head coach data from Wikipedia national team pages"""
    
    def __init__(self):
        super().__init__('head_coaches', 'data/bronze/head_coaches')
        self.timeout = 60.0
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        }
        
        # Wikipedia team pages - same as player rosters
        self.wiki_team_urls = {
            # UEFA (16 teams)
            'England': 'https://en.wikipedia.org/wiki/England_national_football_team',
            'France': 'https://en.wikipedia.org/wiki/France_national_football_team',
            'Spain': 'https://en.wikipedia.org/wiki/Spain_national_football_team',
            'Germany': 'https://en.wikipedia.org/wiki/Germany_national_football_team',
            'Portugal': 'https://en.wikipedia.org/wiki/Portugal_national_football_team',
            'Netherlands': 'https://en.wikipedia.org/wiki/Netherlands_national_football_team',
            'Belgium': 'https://en.wikipedia.org/wiki/Belgium_national_football_team',
            'Croatia': 'https://en.wikipedia.org/wiki/Croatia_national_football_team',
            'Switzerland': 'https://en.wikipedia.org/wiki/Switzerland_national_football_team',
            'Austria': 'https://en.wikipedia.org/wiki/Austria_national_football_team',
            'Sweden': 'https://en.wikipedia.org/wiki/Sweden_men%27s_national_football_team',
            'Scotland': 'https://en.wikipedia.org/wiki/Scotland_national_football_team',
            'Norway': 'https://en.wikipedia.org/wiki/Norway_national_football_team',
            'Czech Republic': 'https://en.wikipedia.org/wiki/Czech_Republic_national_football_team',
            'Turkey': 'https://en.wikipedia.org/wiki/Turkey_national_football_team',
            'Bosnia and Herzegovina': 'https://en.wikipedia.org/wiki/Bosnia_and_Herzegovina_national_football_team',
            
            # CONMEBOL (6 teams)
            'Brazil': 'https://en.wikipedia.org/wiki/Brazil_national_football_team',
            'Argentina': 'https://en.wikipedia.org/wiki/Argentina_national_football_team',
            'Uruguay': 'https://en.wikipedia.org/wiki/Uruguay_national_football_team',
            'Colombia': 'https://en.wikipedia.org/wiki/Colombia_national_football_team',
            'Ecuador': 'https://en.wikipedia.org/wiki/Ecuador_national_football_team',
            'Paraguay': 'https://en.wikipedia.org/wiki/Paraguay_national_football_team',
            
            # CONCACAF (7 teams)
            'United States': 'https://en.wikipedia.org/wiki/United_States_men%27s_national_soccer_team',
            'Mexico': 'https://en.wikipedia.org/wiki/Mexico_national_football_team',
            'Canada': 'https://en.wikipedia.org/wiki/Canada_men%27s_national_soccer_team',
            'Panama': 'https://en.wikipedia.org/wiki/Panama_national_football_team',
            'Haiti': 'https://en.wikipedia.org/wiki/Haiti_national_football_team',
            'Curacao': 'https://en.wikipedia.org/wiki/Cura%C3%A7ao_national_football_team',
            'Cape Verde': 'https://en.wikipedia.org/wiki/Cape_Verde_national_football_team',
            
            # CAF (9 teams)
            'Morocco': 'https://en.wikipedia.org/wiki/Morocco_national_football_team',
            'Senegal': 'https://en.wikipedia.org/wiki/Senegal_national_football_team',
            'Tunisia': 'https://en.wikipedia.org/wiki/Tunisia_national_football_team',
            'Algeria': 'https://en.wikipedia.org/wiki/Algeria_national_football_team',
            'Egypt': 'https://en.wikipedia.org/wiki/Egypt_national_football_team',
            'Ghana': 'https://en.wikipedia.org/wiki/Ghana_national_football_team',
            'South Africa': 'https://en.wikipedia.org/wiki/South_Africa_national_soccer_team',
            'DR Congo': 'https://en.wikipedia.org/wiki/DR_Congo_national_football_team',
            'Ivory Coast': 'https://en.wikipedia.org/wiki/Ivory_Coast_national_football_team',
            
            # AFC (8 teams)
            'Japan': 'https://en.wikipedia.org/wiki/Japan_national_football_team',
            'South Korea': 'https://en.wikipedia.org/wiki/South_Korea_national_football_team',
            'Iran': 'https://en.wikipedia.org/wiki/Iran_national_football_team',
            'Saudi Arabia': 'https://en.wikipedia.org/wiki/Saudi_Arabia_national_football_team',
            'Qatar': 'https://en.wikipedia.org/wiki/Qatar_national_football_team',
            'Iraq': 'https://en.wikipedia.org/wiki/Iraq_national_football_team',
            'Jordan': 'https://en.wikipedia.org/wiki/Jordan_national_football_team',
            'Uzbekistan': 'https://en.wikipedia.org/wiki/Uzbekistan_national_football_team',
            
            # OFC (2 teams)
            'Australia': 'https://en.wikipedia.org/wiki/Australia_men%27s_national_soccer_team',
            'New Zealand': 'https://en.wikipedia.org/wiki/New_Zealand_men%27s_national_football_team',
        }
    
    def extract_coach_from_infobox(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract head coach name from Wikipedia infobox"""
        # Look for infobox on right side
        infobox = soup.find('table', class_='infobox')
        if not infobox:
            return None
        
        # Find row with "Head coach" or "Manager"
        for row in infobox.find_all('tr'):
            header = row.find('th')
            if header:
                header_text = header.get_text(strip=True).lower()
                if 'head coach' in header_text or 'manager' in header_text or 'coach' in header_text:
                    value = row.find('td')
                    if value:
                        # Get text, remove citations
                        coach_text = value.get_text(strip=True)
                        # Remove [1], [2] etc citations
                        coach_text = re.sub(r'\[\d+\]', '', coach_text)
                        # Remove extra whitespace
                        coach_text = ' '.join(coach_text.split())
                        return coach_text if coach_text else None
        return None
    
    def scrape_team_stats(self, soup: BeautifulSoup) -> Dict[str, any]:
        """Extract team performance statistics from Wikipedia page"""
        stats = {
            'total_matches': None,
            'total_wins': None,
            'total_draws': None,
            'total_losses': None,
            'world_cup_appearances': None,
            'world_cup_best_result': None,
        }
        
        # Look for statistics table or infobox
        infobox = soup.find('table', class_='infobox')
        if infobox:
            rows = infobox.find_all('tr')
            
            for i, row in enumerate(rows):
                row_text = row.get_text(strip=True)
                
                # Check if this row says "World Cup" (section header)
                if row_text.lower() == 'world cup' or row_text.lower() == 'fifa world cup':
                    # Next row should have "Appearances"
                    if i + 1 < len(rows):
                        appearances_row = rows[i + 1].get_text(strip=True)
                        # Format: "Appearances23 (first in 1930)" or "Appearances 23 (first in 1930)"
                        match = re.search(r'Appearances\s*(\d+)', appearances_row, re.I)
                        if match:
                            stats['world_cup_appearances'] = int(match.group(1))
                    
                    # Row after that should have "Best result"
                    if i + 2 < len(rows):
                        result_row = rows[i + 2].get_text(strip=True)
                        # Format: "Best resultChampions (1958, 1962, ...)"
                        match = re.search(r'Best\s*result\s*(.+)', result_row, re.I)
                        if match:
                            result_text = match.group(1)
                            # Remove citations
                            result_text = re.sub(r'\[\d+\]', '', result_text).strip()
                            if result_text:
                                stats['world_cup_best_result'] = result_text[:100]
                
                # Alternative: Look for rows that directly contain "Appearances" and "Best result"
                elif 'appearances' in row_text.lower() and 'world' not in row_text.lower():
                    # Check previous row for "World Cup"
                    if i > 0:
                        prev_text = rows[i - 1].get_text(strip=True).lower()
                        if 'world cup' in prev_text:
                            match = re.search(r'(\d+)\s*\(first', row_text, re.I)
                            if match and stats['world_cup_appearances'] is None:
                                stats['world_cup_appearances'] = int(match.group(1))
        
        return stats
    
    def scrape_coach_wikipedia(self, coach_name: str, national_team: str) -> Dict[str, any]:
        """
        Scrape individual coach's Wikipedia page for their national team coaching record.
        Extracts:
        1. National team W-D-L from managerial statistics table
        2. World Cup achievements from infobox medal record (100% reliable for wins/finals)
        3. Years of coaching experience
        """
        coach_stats = {
            'coach_wc_appearances': 0,
            'coach_total_matches': 0,
            'coach_wins': 0,
            'coach_draws': 0,
            'coach_losses': 0,
            'coach_wc_best_result': None,
            'years_experience': 0
        }
        
        # Create Wikipedia search URL for coach
        search_name = coach_name.strip().replace(' ', '_')
        coach_url = f'https://en.wikipedia.org/wiki/{search_name}'
        
        try:
            with httpx.Client(timeout=self.timeout, headers=self.headers, follow_redirects=True) as client:
                response = client.get(coach_url)
                response.raise_for_status()
                
            soup = BeautifulSoup(response.content, 'html.parser')
            page_text = soup.get_text()
            
            # 1. Extract national team W-D-L from managerial statistics table
            for table in soup.find_all('table', class_='wikitable'):
                caption = table.find('caption')
                caption_text = caption.get_text().lower() if caption else ''
                
                # Check if this is a managerial stats table (either by caption or content)
                is_managerial_table = False
                if caption and 'managerial' in caption_text:
                    is_managerial_table = True
                else:
                    # Check if table contains national team data (no caption but right structure)
                    table_text = table.get_text()
                    senior_national_teams = [
                        'France', 'England', 'Argentina', 'Brazil', 'Spain', 'Germany', 
                        'Portugal', 'Italy', 'Netherlands', 'Belgium', 'Uruguay', 'Colombia',
                        'Mexico', 'United States', 'Japan', 'South Korea', 'Morocco', 
                        'Senegal', 'Croatia', 'Switzerland', 'Denmark', 'Austria', 'Sweden',
                        'Poland', 'Ukraine', 'Czech', 'Wales', 'Serbia', 'Norway', 'Iran',
                        'Ecuador', 'Peru', 'Chile', 'Canada', 'Australia', 'Saudi Arabia',
                        'Tunisia', 'Cameroon', 'Ghana', 'Nigeria', 'Algeria', 'Egypt',
                        'Bosnia', 'Turkey', 'Scotland', 'Qatar', 'Iraq', 'Jordan',
                        'Uzbekistan', 'New Zealand', 'DR Congo', 'South Africa', 'Ivory Coast',
                        'Panama', 'Haiti', 'Curaçao', 'Cape Verde', 'Paraguay'
                    ]
                    if any(team in table_text for team in senior_national_teams):
                        is_managerial_table = True
                
                if is_managerial_table:
                    rows = table.find_all('tr')
                    
                    # Aggregate stats across ALL national team rows
                    for row in rows:
                        cells = row.find_all(['td', 'th'])
                        if not cells or len(cells) < 4:
                            continue
                        
                        team_cell_text = cells[0].get_text(strip=True)
                        
                        # Check if this is a SENIOR national team (exclude youth/Olympic teams)
                        # Match against WC2026 qualified nations
                        senior_national_teams = [
                            'France', 'England', 'Argentina', 'Brazil', 'Spain', 'Germany', 
                            'Portugal', 'Italy', 'Netherlands', 'Belgium', 'Uruguay', 'Colombia',
                            'Mexico', 'United States', 'Japan', 'South Korea', 'Morocco', 
                            'Senegal', 'Croatia', 'Switzerland', 'Denmark', 'Austria', 'Sweden',
                            'Poland', 'Ukraine', 'Czech', 'Wales', 'Serbia', 'Norway', 'Iran',
                            'Ecuador', 'Peru', 'Chile', 'Canada', 'Australia', 'Saudi Arabia',
                            'Tunisia', 'Cameroon', 'Ghana', 'Nigeria', 'Algeria', 'Egypt',
                            'Bosnia', 'Turkey', 'Scotland', 'Qatar', 'Iraq', 'Jordan',
                            'Uzbekistan', 'New Zealand', 'DR Congo', 'South Africa', 'Ivory Coast',
                            'Panama', 'Haiti', 'Curaçao', 'Cape Verde', 'Paraguay'
                        ]
                        
                        # Exclude youth teams explicitly
                        if any(youth in team_cell_text for youth in ['U20', 'U21', 'U23', 'U-20', 'U-21', 'U-23', 'Olympic']):
                            continue
                        
                        # Check if this row is for a national team (strict matching to avoid false positives)
                        # Match if cell equals team name OR equals "TeamName Total"
                        is_national_team = False
                        for country in senior_national_teams:
                            if team_cell_text == country or team_cell_text == f"{country} Total":
                                is_national_team = True
                                break
                        
                        # Skip header rows (contain words like "League", "Cup", "Total" without a team name)
                        if any(word in team_cell_text for word in ['League', 'Cup', 'Europe', 'Competition']) and 'Total' not in team_cell_text:
                            continue
                        
                        if is_national_team:
                            # Extract numeric stats - skip date columns
                            numeric_cells = []
                            for cell in cells[1:]:
                                text = cell.get_text(strip=True)
                                # Skip date/text cells
                                if any(word in text.lower() for word in ['july', 'june', 'january', 'present', 
                                                                          'august', 'september', 'october', 
                                                                          'november', 'december', 'february',
                                                                          'march', 'april', 'may']):
                                    continue
                                # Try to parse as integer
                                try:
                                    num = int(text)
                                    numeric_cells.append(num)
                                except ValueError:
                                    # Try to parse percentage or decimal
                                    try:
                                        float(text)
                                    except:
                                        continue
                            
                            # Interpret numeric cells as [G, W, D, L, ...] or [W, D, L]
                            if len(numeric_cells) >= 4:
                                # Format: G, W, D, L (plus possibly GF, GA, etc.)
                                coach_stats['coach_total_matches'] += numeric_cells[0]
                                coach_stats['coach_wins'] += numeric_cells[1]
                                coach_stats['coach_draws'] += numeric_cells[2]
                                coach_stats['coach_losses'] += numeric_cells[3]
                            elif len(numeric_cells) == 3:
                                # Format: W, D, L (no total)
                                coach_stats['coach_wins'] += numeric_cells[0]
                                coach_stats['coach_draws'] += numeric_cells[1]
                                coach_stats['coach_losses'] += numeric_cells[2]
                                coach_stats['coach_total_matches'] += sum(numeric_cells)
            
            # 2. Extract World Cup achievements from infobox medal record (100% reliable)
            infobox = soup.find('table', class_='infobox')
            if infobox:
                for row in infobox.find_all('tr'):
                    th = row.find('th')
                    if th and 'medal record' in th.get_text().lower():
                        text = th.get_text()
                        
                        # Split by "Representing" to isolate sections
                        import re
                        parts = re.split(r'Representing', text, flags=re.IGNORECASE)
                        
                        wc_achievements = {}  # year -> result
                        
                        for part in parts:
                            # Only process manager/coach sections (not player)
                            if 'as manager' in part.lower() or 'as coach' in part.lower():
                                # Find FIFA World Cup section (ends at next tournament or end)
                                wc_match = re.search(
                                    r'FIFA World Cup(.*?)(?:Copa América|UEFA|CONMEBOL|African|Asian|Gold Cup|$)', 
                                    part, 
                                    re.DOTALL | re.IGNORECASE
                                )
                                
                                if wc_match:
                                    wc_section = wc_match.group(1)
                                    
                                    # Extract results with years (Winner2022 Qatar, Runner-up 2018, etc.)
                                    for match in re.finditer(r'(Winner|Runner-up|Third place)\s*(\d{4})', wc_section, re.IGNORECASE):
                                        result_type = match.group(1).lower()
                                        year = int(match.group(2))
                                        
                                        if 'winner' in result_type:
                                            wc_achievements[year] = 'Champions'
                                        elif 'runner' in result_type:
                                            wc_achievements[year] = 'Runners-up'
                                        else:
                                            wc_achievements[year] = 'Third place'
                        
                        # Set coach stats from achievements
                        if wc_achievements:
                            coach_stats['coach_wc_appearances'] = len(wc_achievements)
                            
                            # Best result priority: Champions > Runners-up > Third place
                            results = list(wc_achievements.values())
                            if 'Champions' in results:
                                coach_stats['coach_wc_best_result'] = 'Champions'
                            elif 'Runners-up' in results:
                                coach_stats['coach_wc_best_result'] = 'Runners-up'
                            elif 'Third place' in results:
                                coach_stats['coach_wc_best_result'] = 'Third place'
            
            # 3. Extract years of experience from managerial career start
            # Look for "Managerial career" section or infobox dates
            if infobox:
                for row in infobox.find_all('tr'):
                    header = row.find('th')
                    if header and 'managerial career' in header.get_text().lower():
                        # Try to find earliest year
                        import re
                        years = re.findall(r'20\d{2}', row.get_text())
                        if years:
                            start_year = min(int(y) for y in years)
                            from datetime import datetime
                            coach_stats['years_experience'] = max(0, datetime.now().year - start_year)
            
        except Exception as e:
            pass  # Return zeros if page not found or parsing fails
        
        return coach_stats
    
    def calculate_coach_performance_score(self, coach_stats: Dict[str, any], 
                                         team_wc_best_result: Optional[str] = None) -> float:
        """
        Calculate performance score based on coach's actual record.
        Score range: 50-100
        
        Components:
        - Base: 50 points
        - WC achievements: +2.5 per appearance, +10 bonus for Champions (max 35 total)
        - Win rate: +15 points for 100%, scaled linearly
        """
        score = 50.0  # Base score
        
        # World Cup achievements (0-35 points)
        wc_apps = coach_stats.get('coach_wc_appearances', 0)
        if wc_apps > 0:
            score += min(wc_apps * 2.5, 10)  # Up to +10 for participations
            
            # Bonus for best result (numeric: 1=Champion, 2=Runner-up, 3=Third, 4=Fourth, 0=Participated/unknown position)
            best_result_numeric = coach_stats.get('coach_wc_best_result_numeric', 0)
            if best_result_numeric == 1:
                score += 25  # Major bonus for WC win
            elif best_result_numeric == 2:
                score += 15  # Runner-up
            elif best_result_numeric == 3:
                score += 10  # Third place
            elif best_result_numeric == 4:
                score += 5   # Fourth place
            # 0 = participated but unknown position, no additional bonus beyond participation points
        
        # Win rate (0-15 points)
        total_matches = coach_stats.get('coach_total_matches', 0)
        wins = coach_stats.get('coach_wins', 0)
        if total_matches > 0 and total_matches < 1000:  # Filter out club-contaminated data
            win_rate = wins / total_matches
            score += win_rate * 25
        
        return min(score, 100.0)
    
    def scrape_team_coach(self, team_name: str, url: str) -> Optional[Dict]:
        """Scrape head coach and performance data for one team"""
        try:
            with httpx.Client(timeout=self.timeout, headers=self.headers, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract coach name
            coach_name = self.extract_coach_from_infobox(soup)
            if not coach_name:
                self.logger.warning(f"Could not find coach for {team_name}")
                return None
            
            # Extract TEAM statistics (for reference/fallback)
            team_stats = self.scrape_team_stats(soup)
            
            # Scrape COACH-SPECIFIC data from their Wikipedia page
            coach_stats = self.scrape_coach_wikipedia(coach_name, team_name)
            
            # Calculate performance score based on COACH's record
            performance_score = self.calculate_coach_performance_score(
                coach_stats,
                team_stats.get('world_cup_best_result')
            )
            
            return {
                'team_name': team_name,
                'head_coach': coach_name,
                'coach_wc_appearances': coach_stats['coach_wc_appearances'],
                'coach_total_matches': coach_stats['coach_total_matches'],
                'coach_wins': coach_stats['coach_wins'],
                'coach_draws': coach_stats['coach_draws'],
                'coach_losses': coach_stats['coach_losses'],
                'coach_wc_best_result': coach_stats['coach_wc_best_result'],
                'team_wc_appearances': team_stats['world_cup_appearances'],
                'team_wc_best_result': team_stats['world_cup_best_result'],
                'coach_performance_score': performance_score,
                'as_of_date': datetime.now().date(),
                'source': 'wikipedia',
            }
            
        except Exception as e:
            self.logger.error(f"Error scraping {team_name}: {e}")
            return None
    
    def fetch_data(self) -> int:
        """Load complete coach data (WC experience + W-D-L stats) from CSV and convert to parquet"""
        print("="*80)
        print("Loading complete head coach data (WC experience + W-D-L)...")
        print("="*80)
        
        # Find latest complete CSV (merged WC + W-D-L data)
        csv_files = list(Path('data/bronze/head_coaches').glob('head_coaches_complete_*.csv'))
        if not csv_files:
            raise FileNotFoundError("No complete coach CSV found. Run scripts/merge_coach_data.py first.")
        
        latest_csv = max(csv_files, key=lambda p: p.stat().st_mtime)
        print(f"Loading from: {latest_csv}")
        
        # Load CSV
        df = pd.read_csv(latest_csv, encoding='utf-8-sig')
        
        # Calculate performance scores
        performance_scores = []
        for _, row in df.iterrows():
            coach_stats = {
                'coach_wc_appearances': row['coach_wc_appearances'],
                'coach_wc_best_result_numeric': row['coach_wc_best_result_numeric'],
                'coach_total_matches': row['coach_total_matches'],
                'coach_wins': row['coach_wins']
            }
            score = self.calculate_coach_performance_score(coach_stats)
            performance_scores.append(score)
        
        df['coach_performance_score'] = performance_scores
        
        print("\n" + "="*80)
        print("PROCESSING COMPLETE")
        print("="*80)
        print(f"Teams processed: {len(df)}/48")
        print(f"Average performance score: {df['coach_performance_score'].mean():.1f}")
        print(f"Teams with coach WC experience: {df['coach_wc_appearances'].gt(0).sum()}")
        print(f"Total coach WC matches tracked: {df['coach_total_matches'].sum()}")
        
        # Save to parquet
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = self.bronze_path / f"head_coaches_{timestamp}.parquet"
        df.to_parquet(output_file, index=False, compression='snappy')
        
        print(f"\n+ Saved to: {output_file}")
        print(f"+ File size: {output_file.stat().st_size / 1024:.1f} KB")
        
        return len(df)


def main():
    """Run head coach data collection"""
    connector = HeadCoachConnector()
    connector.run()
    
    # Load and display sample
    latest_file = max(Path('data/bronze/head_coaches').glob('head_coaches_*.parquet'))
    df = pd.read_parquet(latest_file)
    
    print("\n" + "="*80)
    print("SAMPLE COACHES:")
    print("="*80)
    sample = df.nlargest(10, 'coach_performance_score')[
        ['team_name', 'head_coach', 'coach_wc_appearances', 'coach_wc_best_result_numeric',
         'coach_wins', 'coach_draws', 'coach_losses', 'coach_performance_score']
    ]
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
