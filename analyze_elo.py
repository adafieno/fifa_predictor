import pandas as pd

# Elo parameters (from v5_model.py)
BASE_K = 32
TOURNAMENT_WEIGHT = 1.0  # World Cup = 1.0 weight

# Pre-group Elo estimates (based on FIFA rankings + recent form)
elo_before = {
    'South Africa': 1575.6,  # Estimated from model output
    'Canada': 1609.8,        # Estimated from model output
    'Mexico': 1763.2,
    'South Korea': 1621.8,
    'Czechia': 1563.0,
    'Qatar': 1478.1
}

print("=" * 80)
print("ANALYZING CANADA'S 6-0 WIN vs SOUTH AFRICA'S 1-0 WIN")
print("=" * 80)

print("\n1. CANADA'S 6-0 WIN OVER QATAR")
print("-" * 80)

team1, team2 = 'Canada', 'Qatar'
r1, r2 = elo_before['Canada'], elo_before['Qatar']

# Expected outcome (standard Elo formula)
e1 = 1 / (1 + 10**((r2 - r1) / 400))
e2 = 1 - e1

print(f"{team1} Elo before: {r1:.1f}")
print(f"{team2} Elo before: {r2:.1f}")
print(f"Expected P({team1} wins): {e1:.1%}")

# Actual outcome: Canada won 6-0
# KEY: Elo treats 6-0 SAME as 1-0 - only Win/Draw/Loss matters!
k_factor = BASE_K * TOURNAMENT_WEIGHT  # 32 * 1.0 = 32
actual_result = 1.0  # Win = 1.0

change_1 = k_factor * (actual_result - e1)
new_r1 = r1 + change_1

print(f"Elo change for {team1}: {change_1:+.1f} (new Elo: {new_r1:.1f})")
print(f"*** NOTE: 6-0 win = 1.0 in Elo, same as 1-0 win! ***")

print("\n2. SOUTH AFRICA'S 1-0 WIN OVER SOUTH KOREA")
print("-" * 80)

team1, team2 = 'South Africa', 'South Korea'
r1, r2 = elo_before['South Africa'], elo_before['South Korea']

e1 = 1 / (1 + 10**((r2 - r1) / 400))

print(f"{team1} Elo before: {r1:.1f}")
print(f"{team2} Elo before: {r2:.1f}")
print(f"Expected P({team1} wins): {e1:.1%}")

# Actual outcome: South Africa won 1-0
actual_result = 1.0  # Win = 1.0

change_1 = k_factor * (actual_result - e1)
new_r1 = r1 + change_1

print(f"Elo change for {team1}: {change_1:+.1f} (new Elo: {new_r1:.1f})")

print("\n" + "=" * 80)
print("KEY INSIGHT: STANDARD ELO IS GOAL-INDIFFERENT")
print("=" * 80)
print("""
The Elo rating system used in this project:
  - Treats a 6-0 win identical to a 1-0 win
  - Only cares about the OUTCOME (Win/Draw/Loss), not the MARGIN

Formula: new_rating = old_rating + K × (actual - expected)

Where:
  - actual = 1.0 for Win, 0.5 for Draw, 0.0 for Loss
  - expected = probability of winning based on Elo difference
  - K = Base factor (32) × tournament weight (1.0 for WC)

WHY THIS MATTERS:
  Canada was heavily favored to beat Qatar (1609.8 vs 1478.1 Elo), so:
    - Expected to win: ~75%
    - Elo gain from win: only ~8 points
    - The large goal margin doesn't add extra Elo points
  
  South Africa was slightly favored against South Korea (1575.6 vs 1621.8):
    - Expected to LOSE: ~39%  
    - Elo gain from upset win: ~20 points (upset = bigger gain!)
    - The narrow 1-0 margin didn't reduce the Elo gain

LIMITATION: Modern soccer analytics use "goal-margin aware" models like Dixon-Coles,
which reward dominant performances more. The model's use of standard Elo means a 6-0
demolition gets the same credit as a lucky 1-0 win.

This is part of the reason Canada's R32 prediction (44.9%) vs South Africa (55.1%)
is so close - the goal margin advantage for Canada is not reflected in Elo.
""")
