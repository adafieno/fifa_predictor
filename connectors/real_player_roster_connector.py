"""
Real Player Roster Connector - Scrape actual player data from public sources
Collects real player names, ages, positions, caps from Wikipedia squad pages
"""
import httpx
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import re
from bs4 import BeautifulSoup
import time

from connectors.base_connector import BaseConnector


class RealPlayerRosterConnector(BaseConnector):
    """Scrape real player rosters from Wikipedia and other free sources"""
    
    def __init__(self):
        super().__init__('real_player_rosters', 'data/bronze/real_player_rosters')
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        }
        
        # Wikipedia squad page templates - WC2026 QUALIFIED TEAMS ONLY (48 teams)
        self.wiki_squad_urls = {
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
            'Sweden': 'https://en.wikipedia.org/wiki/Sweden_men%27s_national_football_team',  # Fixed URL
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
            
            # CONCACAF (7 teams - Costa Rica did NOT qualify)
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
        
        # Team name mappings (Wikipedia -> FIFA dataset)
        self.team_name_mapping = {
            'USA': 'United States',
            'Korea Republic': 'South Korea',  # Wikipedia uses 'Korea Republic', FIFA uses 'South Korea'
        }
    
    def parse_age_from_birth_date(self, birth_text: str, reference_date: datetime = None) -> int:
        """Extract age from birth date text like '(1995-06-24) 24 June 1995 (age 30)'"""
        if reference_date is None:
            reference_date = datetime.now()
        
        # Try to extract age directly from "(age XX)" pattern
        age_match = re.search(r'\(age (\d+)\)', birth_text)
        if age_match:
            return int(age_match.group(1))
        
        # Try to extract birth year and calculate
        year_match = re.search(r'(\d{4})', birth_text)
        if year_match:
            birth_year = int(year_match.group(1))
            return reference_date.year - birth_year
        
        return None
    
    def parse_caps_goals(self, caps_text: str) -> tuple:
        """Parse caps and goals from text like '45 (3)' -> (45, 3)"""
        if not caps_text or caps_text == '-':
            return (0, 0)
        
        # Pattern: "45 (3)" or just "45"
        match = re.search(r'(\d+)\s*\((\d+)\)', caps_text)
        if match:
            return (int(match.group(1)), int(match.group(2)))
        
        # Just caps, no goals
        match = re.search(r'(\d+)', caps_text)
        if match:
            return (int(match.group(1)), 0)
        
        return (0, 0)
    
    def scrape_team_roster(self, team_name: str, url: str) -> List[Dict]:
        """Scrape roster data from Wikipedia team page"""
        print(f"  Scraping {team_name}...", end=' ')
        
        try:
            response = httpx.get(url, headers=self.headers, timeout=30.0, follow_redirects=True)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            players = []
            
            # Find section with "Current squad" or similar heading
            squad_section = None
            for heading in soup.find_all(['h2', 'h3']):
                heading_text = heading.get_text().lower()
                if any(keyword in heading_text for keyword in ['current squad', 'squad', 'recent call', 'player']):
                    squad_section = heading
                    break
            
            # Find wikitable AFTER the squad section
            tables = []
            if squad_section:
                # Get tables after the squad heading
                current = squad_section.find_next('table')
                while current and current.name == 'table':
                    if 'wikitable' in current.get('class', []):
                        tables.append(current)
                        break  # Only take the first wikitable after squad heading
                    current = current.find_next_sibling('table')
            
            # Fallback: if no squad section found, look for wikitables with player-like columns
            if not tables:
                for table in soup.find_all('table', {'class': 'wikitable'}):
                    header_row = table.find('tr')
                    if header_row:
                        header_text = header_row.get_text().lower()
                        # Look for typical player roster column headers
                        if all(keyword in header_text for keyword in ['pos', 'player', 'date']):
                            tables.append(table)
                            break  # Only take the first matching table
            
            for table in tables[:1]:  # Process only the first matching table
                rows = table.find_all('tr')
                
                # Check header row for column positions
                header_row = rows[0] if rows else None
                if not header_row:
                    continue
                
                header_cells = header_row.find_all(['th', 'td'])
                header_texts = [cell.get_text(strip=True).lower() for cell in header_cells]
                
                # Find column indices
                name_col = next((i for i, h in enumerate(header_texts) if 'player' in h or 'name' in h), None)
                pos_col = next((i for i, h in enumerate(header_texts) if 'pos' in h), None)
                age_col = next((i for i, h in enumerate(header_texts) if 'birth' in h or 'age' in h), None)
                caps_col = next((i for i, h in enumerate(header_texts) if 'cap' in h), None)
                club_col = next((i for i, h in enumerate(header_texts) if 'club' in h), None)
                
                if not (name_col and pos_col):
                    continue  # Not a player roster table
                
                for row in rows[1:]:  # Skip header
                    cells = row.find_all(['td', 'th'])
                    
                    if len(cells) < 3:
                        continue
                    
                    try:
                        # Extract player name
                        name_cell = cells[name_col] if name_col < len(cells) else None
                        if not name_cell:
                            continue
                        
                        player_name = name_cell.get_text(strip=True)
                        
                        # Skip if name looks like a manager/staff (common patterns)
                        if not player_name or len(player_name) < 3:
                            continue
                        if any(keyword in player_name.lower() for keyword in ['manager', 'coach', 'assistant', 'director', '(caretaker)']):
                            continue
                        if player_name in ['Malaysia', 'India', 'Thailand', 'Vietnam']:  # Country names
                            continue
                        
                        # Position
                        pos_cell = cells[pos_col] if pos_col and pos_col < len(cells) else None
                        position_text = pos_cell.get_text(strip=True) if pos_cell else ''
                        position = self.normalize_position(position_text)
                        
                        if not position:
                            continue  # Skip if no valid position
                        
                        # Birth date/age
                        age_cell = cells[age_col] if age_col and age_col < len(cells) else None
                        age_text = age_cell.get_text(strip=True) if age_cell else ''
                        age = self.parse_age_from_birth_date(age_text)
                        
                        # Caps and goals
                        caps_cell = cells[caps_col] if caps_col and caps_col < len(cells) else None
                        caps_text = caps_cell.get_text(strip=True) if caps_cell else ''
                        caps, goals = self.parse_caps_goals(caps_text)
                        
                        # Club
                        club_cell = cells[club_col] if club_col and club_col < len(cells) else None
                        club_text = club_cell.get_text(strip=True) if club_cell else 'Unknown'
                        
                        player_data = {
                            'player_name': player_name,
                            'team_name': self.team_name_mapping.get(team_name, team_name),
                            'position': position,
                            'age': age,
                            'international_caps': caps,
                            'international_goals': goals,
                            'current_club': club_text[:100],  # Limit length
                        }
                        
                        # Only add if we have minimum data
                        if age and age > 0 and position:
                            players.append(player_data)
                    
                    except Exception as e:
                        # Skip problematic rows
                        continue
            
            print(f"✓ {len(players)} players")
            return players
        
        except Exception as e:
            print(f"✗ Error: {str(e)[:50]}")
            return []
    
    def normalize_position(self, pos_text: str) -> str:
        """Normalize position abbreviations"""
        pos_text = pos_text.upper().strip()
        
        if 'GK' in pos_text:
            return 'GK'
        elif any(x in pos_text for x in ['DF', 'DEF', 'CB', 'LB', 'RB']):
            return 'DEF'
        elif any(x in pos_text for x in ['MF', 'MID', 'CM', 'CDM', 'CAM', 'LM', 'RM']):
            return 'MID'
        elif any(x in pos_text for x in ['FW', 'FOR', 'ST', 'CF', 'LW', 'RW']):
            return 'FWD'
        else:
            return 'MID'  # Default
    
    def calculate_injury_likelihood(self, age: int, position: str, caps: int = 0, 
                                   recent_injuries: int = 0) -> Dict:
        """Calculate injury risk score (same formula as before)"""
        # Age factor (0-35 points)
        if age < 23:
            age_factor = 5
        elif age < 26:
            age_factor = 10
        elif age < 29:
            age_factor = 15
        elif age < 32:
            age_factor = 25
        else:
            age_factor = 35
        
        # Position factor (0-25 points)
        position_factors = {
            'GK': 5,
            'DEF': 20,
            'MID': 25,
            'FWD': 18,
        }
        position_factor = position_factors.get(position, 20)
        
        # Workload factor based on caps (0-20 points)
        if caps < 10:
            workload_factor = 2
        elif caps < 30:
            workload_factor = 5
        elif caps < 60:
            workload_factor = 10
        elif caps < 100:
            workload_factor = 15
        else:
            workload_factor = 20
        
        # Injury history (0-15 points)
        injury_history_factor = min(recent_injuries * 5, 15)
        
        # Total score
        total_score = age_factor + position_factor + workload_factor + injury_history_factor
        
        # Categorize
        if total_score < 25:
            category = 'Low'
        elif total_score < 45:
            category = 'Medium'
        elif total_score < 65:
            category = 'High'
        else:
            category = 'Very High'
        
        return {
            'injury_risk_score': total_score,
            'injury_risk_category': category,
            'age_factor': age_factor,
            'position_factor': position_factor,
            'workload_factor': workload_factor,
            'injury_history_factor': injury_history_factor,
        }
    
    def fetch_data(self) -> pd.DataFrame:
        """Scrape real player rosters from Wikipedia"""
        print("\n" + "="*80)
        print("Fetching REAL player rosters from Wikipedia...")
        print("="*80)
        
        all_players = []
        
        # Scrape each team (with rate limiting)
        for i, (team, url) in enumerate(self.wiki_squad_urls.items(), 1):
            players = self.scrape_team_roster(team, url)
            all_players.extend(players)
            
            # Rate limiting - be nice to Wikipedia
            if i < len(self.wiki_squad_urls):
                time.sleep(1)  # 1 second between requests
        
        print(f"\n✓ Total players scraped: {len(all_players)}")
        
        if len(all_players) < 100:
            print("\n⚠ Warning: Low player count. Wikipedia scraping may have failed.")
            print("  This could be due to page structure changes or network issues.")
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame(all_players)
        
        # ========== DATA CLEANING ==========
        print("\nCleaning data...")
        
        original_count = len(df)
        
        # Remove invalid ages (must be between 17 and 40 for active players)
        before = len(df)
        df = df[(df['age'] >= 17) & (df['age'] <= 40)]
        print(f"  • Removed {before - len(df)} players with invalid ages")
        
        # Remove kit manufacturers and position codes
        before = len(df)
        invalid_names = ['Nike', 'Adidas', 'Puma', 'Umbro', 'Topper', 'Athleta', 
                        '1GK', '2DF', '3MF', '4FW', 'Unknown']
        df = df[~df['player_name'].isin(invalid_names)]
        print(f"  • Removed {before - len(df)} kit manufacturers/position codes")
        
        # Remove entries where name starts with digit + position code (e.g., "1GK", "23DF")
        before = len(df)
        df = df[~df['player_name'].str.match(r'^\d+(GK|DF|MF|FW|DEF|MID|FWD)$', case=False, na=False)]
        print(f"  • Removed {before - len(df)} position code entries")
        
        # Limit squad size to 30 players per team (keep most-capped players)
        before = len(df)
        df = (df.sort_values('international_caps', ascending=False)
              .groupby('team_name')
              .head(30)
              .reset_index(drop=True))
        print(f"  • Limited to 30 players per team (removed {before - len(df)} players)")
        
        print(f"\n✓ Cleaned dataset: {len(df)} players from {original_count}")
        
        # Calculate injury risk for each player
        print("\nCalculating injury risk scores...")
        injury_data = df.apply(
            lambda row: self.calculate_injury_likelihood(
                row['age'],
                row['position'],
                row['international_caps'],
                0  # We don't have recent injury data from Wikipedia
            ),
            axis=1
        )
        
        injury_df = pd.DataFrame(injury_data.tolist())
        df = pd.concat([df, injury_df], axis=1)
        
        # Add metadata
        df['as_of_date'] = datetime.now().strftime('%Y-%m-%d')
        df['source'] = 'Wikipedia'
        df['player_id'] = range(1, len(df) + 1)
        
        # Reorder columns
        column_order = [
            'player_id', 'player_name', 'team_name', 'position', 'age',
            'international_caps', 'international_goals', 'current_club',
            'injury_risk_score', 'injury_risk_category',
            'age_factor', 'position_factor', 'workload_factor', 'injury_history_factor',
            'as_of_date', 'source'
        ]
        df = df[column_order]
        
        # Summary statistics
        print(f"\nDataset summary:")
        print(f"  • Players: {len(df)}")
        print(f"  • Teams: {df['team_name'].nunique()}")
        print(f"  • Avg age: {df['age'].mean():.1f} years")
        print(f"  • Age range: {df['age'].min()}-{df['age'].max()}")
        print(f"  • Avg caps: {df['international_caps'].mean():.1f}")
        print(f"  • Squad sizes: {df.groupby('team_name').size().min()}-{df.groupby('team_name').size().max()} players")
        print(f"  • Position distribution:")
        print(f"    {df['position'].value_counts().to_dict()}")
        
        return df
    
    def calculate_team_metrics(self, player_df: pd.DataFrame) -> pd.DataFrame:
        """Calculate team-level aggregations"""
        print("\nCalculating team-level metrics...")
        
        team_metrics = player_df.groupby('team_name').agg({
            'injury_risk_score': ['mean', 'max', 'std'],
            'age': ['mean', 'min', 'max', 'std'],
            'international_caps': ['mean', 'sum'],
            'international_goals': ['sum'],
            'player_id': 'count',
        }).reset_index()
        
        # Flatten column names
        team_metrics.columns = [
            'team_name',
            'injury_risk_score_mean',
            'injury_risk_score_max',
            'injury_risk_score_std',
            'age_mean',
            'age_min',
            'age_max',
            'age_std',
            'international_caps_mean',
            'international_caps_sum',
            'international_goals_sum',
            'squad_size',
        ]
        
        # Add categorical variables
        team_metrics['team_injury_risk_category'] = team_metrics['injury_risk_score_mean'].apply(
            lambda x: 'Low' if x < 25 else ('Medium' if x < 45 else ('High' if x < 65 else 'Very High'))
        )
        
        team_metrics['age_profile'] = team_metrics['age_mean'].apply(
            lambda x: 'Young' if x < 25 else ('Prime' if x < 27 else ('Experienced' if x < 30 else 'Veteran'))
        )
        
        print(f"  ✓ Calculated metrics for {len(team_metrics)} teams")
        
        return team_metrics
    
    def run(self):
        """Main execution"""
        print("\n" + "="*80)
        print("REAL PLAYER ROSTER CONNECTOR")
        print("="*80)
        print("Data source: Wikipedia team squad pages")
        print("Note: Wikipedia scraping may take 1-2 minutes due to rate limiting")
        
        start_time = datetime.now()
        
        # Fetch player data
        player_df = self.fetch_data()
        
        if player_df is None:
            print("\n✗ Failed to fetch player data")
            return
        
        # Calculate team metrics
        team_metrics = self.calculate_team_metrics(player_df)
        
        # Save files
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        player_file = self.bronze_path / f"real_player_rosters_{timestamp}.parquet"
        team_file = self.bronze_path / f"real_team_metrics_{timestamp}.parquet"
        
        player_df.to_parquet(player_file, compression='snappy', index=False)
        team_metrics.to_parquet(team_file, compression='snappy', index=False)
        
        print(f"\n✓ Saved player rosters: {player_file.name}")
        print(f"  {len(player_df)} rows × {len(player_df.columns)} columns")
        
        print(f"\n✓ Saved team metrics: {team_file.name}")
        print(f"  {len(team_metrics)} rows × {len(team_metrics.columns)} columns")
        
        # Log pipeline run
        duration = (datetime.now() - start_time).total_seconds()
        self.log_pipeline_run(
            status='success',
            rows_processed=len(player_df)
        )
        
        print(f"\n✓ Completed in {duration:.2f} seconds")
        print("="*80)


if __name__ == '__main__':
    connector = RealPlayerRosterConnector()
    connector.run()
