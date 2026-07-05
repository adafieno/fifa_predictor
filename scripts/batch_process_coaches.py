"""Process all coaches with batched LLM analysis"""
import pandas as pd
import httpx
from bs4 import BeautifulSoup
import time
import sys
import json

sys.stdout.reconfigure(encoding='utf-8')

def fetch_coach_data(coach_name):
    """Fetch Wikipedia page content"""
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
        tables_text += '\n' + table.get_text('\n', strip=True) + '\n---TABLE---\n'
    
    return {
        'infobox': infobox_text[:2500],
        'tables': tables_text[:4000]
    }

# Load coach list
coaches_df = pd.read_parquet('data/bronze/head_coaches/head_coaches_20260606_091023.parquet')

# Get batch parameters
batch_start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 5

batch_end = min(batch_start + batch_size, len(coaches_df))

print(f"Processing coaches {batch_start} to {batch_end-1} of {len(coaches_df)}")
print("="*80)

for idx in range(batch_start, batch_end):
    coach = coaches_df.iloc[idx]
    
    print(f"\n\n{'='*80}")
    print(f"[{idx}] {coach['head_coach']} ({coach['team_name']})")
    print('='*80)
    
    try:
        data = fetch_coach_data(coach['head_coach'])
        
        print("\n--- INFOBOX (Medal Record) ---")
        print(data['infobox'])
        
        print("\n\n--- MANAGERIAL TABLES ---")
        print(data['tables'])
        
        time.sleep(1)
        
    except Exception as e:
        print(f"ERROR: {e}")

print(f"\n\n{'='*80}")
print(f"Ready for LLM extraction for batch {batch_start}-{batch_end-1}")
print("="*80)
