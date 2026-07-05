import pandas as pd

# Load actual group stage results
results = pd.read_csv('data/raw/wc2026_group_stage_actual_results.csv')

# Build standings for each group
groups = {}
for group_id in sorted(results['group'].unique()):
    group_matches = results[results['group'] == group_id]
    teams = set(group_matches['team1'].tolist() + group_matches['team2'].tolist())
    
    points = {t: 0 for t in teams}
    goal_diff = {t: 0 for t in teams}
    goals_for = {t: 0 for t in teams}
    
    for _, row in group_matches.iterrows():
        t1, t2, s1, s2 = row['team1'], row['team2'], row['team1_score'], row['team2_score']
        goals_for[t1] += s1
        goals_for[t2] += s2
        goal_diff[t1] += s1 - s2
        goal_diff[t2] += s2 - s1
        
        if s1 > s2:
            points[t1] += 3
        elif s2 > s1:
            points[t2] += 3
        else:
            points[t1] += 1
            points[t2] += 1
    
    ordered = sorted(teams, key=lambda t: (points[t], goal_diff[t], goals_for[t]), reverse=True)
    groups[group_id] = {
        'first': ordered[0],
        'second': ordered[1],
        'third': ordered[2],
        'third_pts': points[ordered[2]],
        'third_gd': goal_diff[ordered[2]]
    }
    
    print(f'Group {group_id}: 1st={ordered[0]:20s} 2nd={ordered[1]:20s} 3rd={ordered[2]:20s} (pts={points[ordered[2]]}, gd={goal_diff[ordered[2]]})')

# Get all qualified teams
qualified = set()
thirds = []
for gid in sorted(groups.keys()):
    qualified.add(groups[gid]['first'])
    qualified.add(groups[gid]['second'])
    thirds.append({
        'team': groups[gid]['third'],
        'group': gid,
        'pts': groups[gid]['third_pts'],
        'gd': groups[gid]['third_gd']
    })

# Sort thirds and get best 8
thirds_sorted = sorted(thirds, key=lambda t: (t['pts'], t['gd']), reverse=True)
best_8_thirds = thirds_sorted[:8]

print(f'\nBest 8 third-place teams:')
for i, t in enumerate(best_8_thirds, 1):
    print(f'  {i}. {t["team"]:20s} (Group {t["group"]}, pts={t["pts"]}, gd={t["gd"]:+d})')

qualified.update([t['team'] for t in best_8_thirds])

print(f'\nAll 32 qualified teams:')
for team in sorted(qualified):
    print(team)

# Save to file
with open('wc2026_qualified_teams.txt', 'w') as f:
    for team in sorted(qualified):
        f.write(team + '\n')

print(f'\nSaved to wc2026_qualified_teams.txt')
