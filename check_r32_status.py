import pandas as pd

# Load knockout bracket feed
kb = pd.read_csv('data/raw/wc2026_knockout_bracket_feed.csv')

# Get R32 matches
r32_matches = kb[kb['round'] == 'round_of_32'].copy()

print('=' * 80)
print('ROUND OF 32 - CURRENT STATUS (as of 2026-07-03)')
print('=' * 80)

completed = r32_matches[r32_matches['status'].str.contains('FINAL|COMPLETE', case=False, na=False)]
scheduled = r32_matches[r32_matches['status'] == 'STATUS_SCHEDULED']

print(f'\nCompleted Matches: {len(completed)}/16')
for _, row in completed.iterrows():
    h, a = row['home_team'], row['away_team']
    match_num = int(row['match_number'])
    print(f'  {match_num}. {h} vs {a}')

print(f'\nScheduled Matches: {len(scheduled)}/16')
for _, row in scheduled.iterrows():
    h, a = row['home_team'], row['away_team']
    date = row['event_date_utc'][:10] if pd.notna(row['event_date_utc']) else 'TBD'
    match_num = int(row['match_number'])
    print(f'  {match_num}. {h} vs {a} ({date})')

