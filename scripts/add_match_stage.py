"""
Add match_stage column to historical World Cup results

World Cup structure:
- 32 teams, 8 groups of 4
- Group stage: 48 matches (each group has 6 matches: 4 teams × 3 matches / 2)
- Round of 16: 8 matches
- Quarter-finals: 4 matches
- Semi-finals: 2 matches
- 3rd place: 1 match
- Final: 1 match
Total: 48 + 8 + 4 + 2 + 1 + 1 = 64 matches per tournament
"""

import pandas as pd
from pathlib import Path

def add_match_stage():
    """Add match_stage column to historical results"""
    
    csv_path = Path("data/raw/match_results/wc_historical_results.csv")
    df = pd.read_csv(csv_path)
    
    print(f"Total matches: {len(df)}")
    print(f"Matches per tournament: {df['tournament'].value_counts()}")
    
    # Sort by tournament and date to ensure chronological order
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['tournament', 'date']).reset_index(drop=True)
    
    # Add match_stage based on match number within each tournament
    stages = []
    
    for tournament in df['tournament'].unique():
        mask = df['tournament'] == tournament
        tournament_matches = mask.sum()
        
        print(f"\n{tournament}: {tournament_matches} matches")
        
        match_num = 0
        for idx in df[mask].index:
            match_num += 1
            
            if match_num <= 48:
                stage = 'group'
            elif match_num <= 56:  # 48 + 8
                stage = 'round_of_16'
            elif match_num <= 60:  # 56 + 4
                stage = 'quarter_final'
            elif match_num <= 62:  # 60 + 2
                stage = 'semi_final'
            elif match_num == 63:
                stage = 'third_place'
            elif match_num == 64:
                stage = 'final'
            else:
                stage = 'unknown'
            
            stages.append(stage)
    
    df['match_stage'] = stages
    
    # Show distribution
    print(f"\nMatch stage distribution:")
    print(df.groupby('match_stage').size())
    
    # Show draws by stage
    print(f"\nDraws by match stage:")
    print(df.groupby('match_stage')['outcome_team1'].apply(lambda x: (x == 'Draw').sum()))
    
    # Show specific knockout draws (these went to extra time/penalties)
    print(f"\n{'='*80}")
    print("KNOCKOUT DRAWS (went to extra time/penalties):")
    print(f"{'='*80}")
    knockout_draws = df[(df['match_stage'] != 'group') & (df['outcome_team1'] == 'Draw')]
    if len(knockout_draws) > 0:
        print(knockout_draws[['tournament', 'date', 'team_1', 'team_2', 'team_1_score', 'team_2_score', 'match_stage']].to_string(index=False))
        print(f"\n⚠️  These {len(knockout_draws)} knockout 'draws' are 90-min results.")
        print("    Actual winners determined by extra time + penalties (not in data).")
    
    # Save
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Saved updated CSV with match_stage column")
    
    return df

if __name__ == "__main__":
    df = add_match_stage()
