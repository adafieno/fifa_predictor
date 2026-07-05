"""Search for World Cup history tables on national team pages"""
import httpx
from bs4 import BeautifulSoup
import pandas as pd
import sys

sys.stdout.reconfigure(encoding='utf-8')

def find_wc_history_table(team_name: str, team_url: str):
    """Find World Cup history table on national team Wikipedia page"""
    response = httpx.get(team_url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30)
    soup = BeautifulSoup(response.content, 'html.parser')
    
    print(f"\n{'='*80}")
    print(f"{team_name.upper()}")
    print('='*80)
    
    # Look for tables with World Cup history
    for table in soup.find_all('table', class_='wikitable'):
        caption = table.find('caption')
        caption_text = caption.get_text() if caption else ''
        
        # Check if this is a WC history table
        if 'world cup' in caption_text.lower() or 'fifa world cup' in caption_text.lower():
            print(f"\n✓ Found table: {caption_text}")
            
            # Try to parse as DataFrame
            try:
                # Get all rows
                rows = []
                for tr in table.find_all('tr'):
                    cells = [td.get_text(strip=True) for td in tr.find_all(['th', 'td'])]
                    if cells:
                        rows.append(cells)
                
                if len(rows) > 1:
                    print(f"  Rows: {len(rows)}")
                    print(f"  Sample header: {rows[0]}")
                    if len(rows) > 1:
                        print(f"  Sample data: {rows[1]}")
                    
                    # Check if "Manager" or "Coach" column exists
                    header = [str(h).lower() for h in rows[0]]
                    if 'manager' in header or 'coach' in header or 'head coach' in header:
                        print(f"  ✓✓ HAS MANAGER/COACH COLUMN!")
                        
                        # Show a few examples
                        for i, row in enumerate(rows[1:6]):
                            if len(row) > 2:
                                print(f"    {row}")
                        
                        return True
            except Exception as e:
                print(f"  Error parsing: {e}")
    
    return False


# Test with teams whose coaches we're verifying
test_teams = [
    ('Argentina', 'https://en.wikipedia.org/wiki/Argentina_national_football_team'),
    ('France', 'https://en.wikipedia.org/wiki/France_national_football_team'),
    ('England', 'https://en.wikipedia.org/wiki/England_national_football_team'),
]

print("="*80)
print("SEARCHING FOR WORLD CUP HISTORY TABLES WITH COACH DATA")
print("="*80)

found_count = 0
for team_name, url in test_teams:
    if find_wc_history_table(team_name, url):
        found_count += 1

print(f"\n{'='*80}")
print(f"Found {found_count}/{len(test_teams)} teams with WC history tables containing coach data")
print('='*80)
