"""Fetch one coach's Wikipedia page for LLM processing"""
import pandas as pd
import httpx
from bs4 import BeautifulSoup
import sys

sys.stdout.reconfigure(encoding='utf-8')

def fetch_coach_page(coach_name):
    """Fetch and format a coach's Wikipedia page for LLM analysis"""
    search_name = coach_name.strip().replace(' ', '_')
    url = f'https://en.wikipedia.org/wiki/{search_name}'
    
    response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30, follow_redirects=True)
    soup = BeautifulSoup(response.content, 'html.parser')
    
    # Extract infobox
    infobox = soup.find('table', class_='infobox')
    infobox_text = infobox.get_text('\n', strip=True) if infobox else ''
    
    # Extract tables
    tables_text = ''
    for table in soup.find_all('table', class_='wikitable'):
        tables_text += '\n' + table.get_text('\n', strip=True) + '\n---\n'
    
    return {
        'infobox': infobox_text,
        'tables': tables_text
    }

# Load coach list
coaches_df = pd.read_parquet('data/bronze/head_coaches/head_coaches_20260606_091023.parquet')

# Get specific coach from command line or default to first
import sys
if len(sys.argv) > 1:
    coach_idx = int(sys.argv[1])
else:
    coach_idx = 0

coach = coaches_df.iloc[coach_idx]
print(f"Coach: {coach['head_coach']} ({coach['team_name']})")
print(f"Index: {coach_idx}/{len(coaches_df)-1}")
print("="*80)

data = fetch_coach_page(coach['head_coach'])
print("\nINFOBOX:")
print(data['infobox'][:2000])
print("\n\nTABLES:")
print(data['tables'][:3000])
