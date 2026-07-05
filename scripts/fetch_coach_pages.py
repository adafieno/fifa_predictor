"""Fetch all coach Wikipedia pages for LLM processing"""
import pandas as pd
import httpx
from bs4 import BeautifulSoup
import time
import sys

sys.stdout.reconfigure(encoding='utf-8')

# Load current coach list
coaches_df = pd.read_parquet('data/bronze/head_coaches/head_coaches_20260606_091023.parquet')

print("="*80)
print(f"FETCHING WIKIPEDIA CONTENT FOR {len(coaches_df)} COACHES")
print("="*80)

coach_pages = []

for idx, row in coaches_df.iterrows():
    team_name = row['team_name']
    coach_name = row['head_coach']
    
    print(f"\n[{idx+1}/{len(coaches_df)}] {coach_name} ({team_name})")
    
    try:
        # Fetch Wikipedia page
        search_name = coach_name.strip().replace(' ', '_')
        url = f'https://en.wikipedia.org/wiki/{search_name}'
        
        response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30, follow_redirects=True)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Extract relevant sections
        # 1. Infobox text (contains medal records)
        infobox = soup.find('table', class_='infobox')
        infobox_text = infobox.get_text('\n') if infobox else ''
        
        # 2. Career section
        career_text = ''
        for heading in soup.find_all(['h2', 'h3']):
            heading_text = heading.get_text().lower()
            if any(keyword in heading_text for keyword in ['managerial', 'career', 'coaching']):
                # Get text from this section until next heading
                content = []
                for sibling in heading.find_next_siblings():
                    if sibling.name in ['h2', 'h3']:
                        break
                    content.append(sibling.get_text('\n'))
                    if len(content) > 10:  # Limit content
                        break
                career_text += '\n'.join(content)
                break
        
        # 3. All wikitables (managerial statistics)
        tables_text = ''
        for table in soup.find_all('table', class_='wikitable'):
            tables_text += '\n' + table.get_text('\n') + '\n---\n'
        
        coach_pages.append({
            'team_name': team_name,
            'coach_name': coach_name,
            'url': url,
            'infobox': infobox_text[:1000],  # First 1000 chars
            'career': career_text[:1000],
            'tables': tables_text[:2000]  # First 2000 chars of tables
        })
        
        print(f"  ✓ Fetched ({len(infobox_text)} chars infobox, {len(tables_text)} chars tables)")
        
        time.sleep(0.5)  # Rate limiting
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        coach_pages.append({
            'team_name': team_name,
            'coach_name': coach_name,
            'url': url,
            'infobox': '',
            'career': '',
            'tables': '',
            'error': str(e)
        })

# Save raw data
output_df = pd.DataFrame(coach_pages)
output_df.to_csv('data/bronze/coach_wikipedia_raw.csv', index=False, encoding='utf-8-sig')

print(f"\n{'='*80}")
print(f"✓ Saved raw Wikipedia content for {len(output_df)} coaches")
print(f"  File: data/bronze/coach_wikipedia_raw.csv")
print(f"{'='*80}")
