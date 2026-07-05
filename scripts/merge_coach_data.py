"""Merge WC experience with W-D-L data"""
import pandas as pd
from datetime import datetime
from pathlib import Path

# Load both datasets (automatically find latest files)
wc_files = list(Path('data/bronze/head_coaches').glob('head_coaches_wc_experience_*.csv'))
if not wc_files:
    raise FileNotFoundError("No WC experience CSV found")
latest_wc = max(wc_files, key=lambda p: p.stat().st_mtime)

wdl_files = list(Path('data/bronze/head_coaches').glob('head_coaches_llm_*.csv'))
if not wdl_files:
    raise FileNotFoundError("No W-D-L CSV found")
latest_wdl = max(wdl_files, key=lambda p: p.stat().st_mtime)

print(f"Loading WC experience from: {latest_wc}")
print(f"Loading W-D-L data from: {latest_wdl}")

wc_df = pd.read_csv(latest_wc)
wdl_df = pd.read_csv(latest_wdl)

# Merge on team_name and head_coach
merged = pd.merge(
    wc_df[['team_name', 'head_coach', 'coach_wc_appearances', 'coach_wc_best_result_numeric', 'coach_wc_years', 'coach_wc_previous_teams']],
    wdl_df[['team_name', 'head_coach', 'coach_wins', 'coach_draws', 'coach_losses', 'coach_total_matches']],
    on=['team_name', 'head_coach'],
    how='left'
)

# Fill NaN values for coaches without W-D-L data
merged['coach_wins'] = merged['coach_wins'].fillna(0).astype(int)
merged['coach_draws'] = merged['coach_draws'].fillna(0).astype(int)
merged['coach_losses'] = merged['coach_losses'].fillna(0).astype(int)
merged['coach_total_matches'] = merged['coach_total_matches'].fillna(0).astype(int)

# Save merged file
output_file = f"data/bronze/head_coaches/head_coaches_complete_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
merged.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"✓ Merged data for {len(merged)} coaches")
print(f"  File: {output_file}")
print(f"  Coaches with WC experience: {len(merged[merged['coach_wc_appearances'] > 0])}")
print(f"  Coaches with W-D-L data: {len(merged[merged['coach_total_matches'] > 0])}")

# Show key coaches
print(f"\n{'='*80}")
print("KEY COACHES WITH WC EXPERIENCE FROM OTHER NATIONS:")
print(f"{'='*80}")

key_coaches = merged[merged['coach_wc_appearances'] > 0].copy()
for _, row in key_coaches.iterrows():
    print(f"\n{row['head_coach']} ({row['team_name']}):")
    print(f"  WC Appearances: {row['coach_wc_appearances']} ({row['coach_wc_years']})")
    print(f"  Best WC Result: {row['coach_wc_best_result_numeric']} (1=Champion, 2=Runner-up, 3=Third, 4=Fourth, 0=Participated)")
    print(f"  Previous WC Teams: {row['coach_wc_previous_teams']}")
    print(f"  Current Team W-D-L: {row['coach_wins']}-{row['coach_draws']}-{row['coach_losses']} ({row['coach_total_matches']} matches)")
