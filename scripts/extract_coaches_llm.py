"""Extract coach data from Wikipedia using LLM analysis"""
import pandas as pd
import httpx
from bs4 import BeautifulSoup
import time
import sys
import csv

sys.stdout.reconfigure(encoding='utf-8')

# Load current coach list
coaches_df = pd.read_parquet('data/bronze/head_coaches/head_coaches_20260606_091023.parquet')

print("="*80)
print(f"EXTRACTING COACH DATA VIA LLM ANALYSIS FOR {len(coaches_df)} COACHES")
print("="*80)

results = []

for idx, row in coaches_df.iterrows():
    team_name = row['team_name']
    coach_name = row['head_coach']
    
    print(f"\n{'='*80}")
    print(f"[{idx+1}/{len(coaches_df)}] {coach_name} ({team_name})")
    print('='*80)
    
    try:
        # Fetch Wikipedia page
        search_name = coach_name.strip().replace(' ', '_')
        url = f'https://en.wikipedia.org/wiki/{search_name}'
        
        response = httpx.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30, follow_redirects=True)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Extract infobox
        infobox = soup.find('table', class_='infobox')
        infobox_text = infobox.get_text('\n', strip=True) if infobox else ''
        
        # Extract all tables
        tables_text = ''
        for table in soup.find_all('table', class_='wikitable'):
            tables_text += '\n' + table.get_text('\n', strip=True) + '\n---TABLE BREAK---\n'
        
        # Display for LLM analysis
        print("\n--- INFOBOX (Medal Record & Career Info) ---")
        print(infobox_text[:1500])
        
        print("\n--- MANAGERIAL STATISTICS TABLES ---")
        print(tables_text[:2500])
        
        print("\n" + "="*80)
        print("EXTRACT:")
        print("  1. World Cup appearances as HEAD COACH (integer)")
        print("  2. Best WC result (Champions/Runners-up/Third place/None)")
        print("  3. National team W-D-L (format: Wins,Draws,Losses or leave blank)")
        print("="*80)
        
        # Get input from user (simulating LLM extraction)
        wc_apps = input("WC appearances: ").strip()
        wc_result = input("Best result: ").strip()
        wdl = input("W-D-L (format: W,D,L): ").strip()
        
        # Parse W-D-L
        wins, draws, losses = 0, 0, 0
        if wdl:
            parts = wdl.split(',')
            if len(parts) == 3:
                wins = int(parts[0].strip())
                draws = int(parts[1].strip())
                losses = int(parts[2].strip())
        
        results.append({
            'team_name': team_name,
            'head_coach': coach_name,
            'coach_wc_appearances': int(wc_apps) if wc_apps else 0,
            'coach_wc_best_result': wc_result if wc_result and wc_result.lower() != 'none' else None,
            'coach_wins': wins,
            'coach_draws': draws,
            'coach_losses': losses,
            'coach_total_matches': wins + draws + losses,
            'source': 'wikipedia_llm_extracted'
        })
        
        time.sleep(0.5)
        
    except KeyboardInterrupt:
        print("\n\nStopping... Saving progress so far.")
        break
    except Exception as e:
        print(f"  ✗ Error: {e}")
        results.append({
            'team_name': team_name,
            'head_coach': coach_name,
            'coach_wc_appearances': 0,
            'coach_wc_best_result': None,
            'coach_wins': 0,
            'coach_draws': 0,
            'coach_losses': 0,
            'coach_total_matches': 0,
            'source': 'error'
        })

# Save to CSV
output_file = 'data/bronze/head_coaches_llm_extracted.csv'
output_df = pd.DataFrame(results)
output_df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\n{'='*80}")
print(f"✓ Saved {len(output_df)} coach records to {output_file}")
print(f"{'='*80}")
