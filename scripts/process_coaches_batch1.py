"""Process coach Wikipedia data with LLM analysis - Batch 1 (first 10 coaches)"""
import pandas as pd
import sys

sys.stdout.reconfigure(encoding='utf-8')

# Load raw data
raw_df = pd.read_csv('data/bronze/coach_wikipedia_raw.csv', encoding='utf-8-sig')

print("="*80)
print("COACH WIKIPEDIA DATA FOR LLM PROCESSING")
print("="*80)
print(f"\nTotal coaches: {len(raw_df)}")
print("\nProcessing first 10 coaches for demonstration...")
print("="*80)

# Process first 10 coaches
for idx in range(min(10, len(raw_df))):
    row = raw_df.iloc[idx]
    
    print(f"\n{'='*80}")
    print(f"[{idx+1}] {row['coach_name']} ({row['team_name']})")
    print('='*80)
    
    print("\n--- INFOBOX ---")
    print(row['infobox'][:800] if pd.notna(row['infobox']) else "No infobox")
    
    print("\n--- TABLES ---")
    print(row['tables'][:1200] if pd.notna(row['tables']) else "No tables")
    
    print("\n" + "-"*80)
    print("PLEASE EXTRACT:")
    print("  1. World Cup appearances as HEAD COACH (count)")
    print("  2. Best World Cup result as HEAD COACH (Champions/Runners-up/Third place/None)")
    print("  3. Managerial record for NATIONAL TEAM (format: Games-Wins-Draws-Losses)")
    print("-"*80)
    
    input("\nPress Enter to see next coach...")
