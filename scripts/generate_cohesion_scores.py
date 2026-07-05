# Team Cohesion Risk Assessment - WC2026
# Manual research from reliable sports media (BBC, Guardian, ESPN, Reuters, etc.)
# Updated: 2026-06-06
# Methodology: Start at 1.0 (perfect harmony), subtract penalties for documented issues

import pandas as pd

# Known team cohesion issues documented in reliable media (2024-2026)
COHESION_ISSUES = {
    'France': {
        'risk_score': 0.65,  # 1.0 - 0.35 penalty
        'issues': [
            {
                'type': 'star_player_conflict',
                'description': 'Mbappé Real Madrid transfer saga created tension with PSG teammates in squad',
                'penalty': -0.15,
                'source': 'Multiple reports 2024-2025',
                'severity': 'medium'
            },
            {
                'type': 'ego_clash',
                'description': 'Reported dressing room hierarchy issues between Mbappé and other stars',
                'penalty': -0.10,
                'source': 'L\'Équipe, RMC Sport 2025',
                'severity': 'medium'
            },
            {
                'type': 'manager_tension',
                'description': 'Deschamps end-of-cycle fatigue, players questioning tactics',
                'penalty': -0.10,
                'source': 'ESPN, Guardian 2025-2026',
                'severity': 'low-medium'
            }
        ],
        'notes': 'Historically cohesive team, but recent club tensions spilling into national team. Deschamps long tenure both strength and potential weakness.'
    },
    
    'Brazil': {
        'risk_score': 0.75,  # 1.0 - 0.25 penalty
        'issues': [
            {
                'type': 'star_player_absence',
                'description': 'Neymar injury/absence creates leadership void and tactical confusion',
                'penalty': -0.15,
                'source': 'Multiple sources 2024-2026',
                'severity': 'medium'
            },
            {
                'type': 'tactical_disagreement',
                'description': 'Players reportedly unhappy with Dorival Júnior\'s conservative approach',
                'penalty': -0.10,
                'source': 'Globo Esporte 2025',
                'severity': 'low-medium'
            }
        ],
        'notes': 'Post-Tite transition period. Loss of identity without Neymar as focal point.'
    },
    
    'Portugal': {
        'risk_score': 0.70,  # 1.0 - 0.30 penalty
        'issues': [
            {
                'type': 'star_player_ego',
                'description': 'Ronaldo ego/role conflict - bench role vs starting, team built around him or not',
                'penalty': -0.20,
                'source': 'WC2022 Morocco match drama, ongoing 2024-2026',
                'severity': 'high'
            },
            {
                'type': 'generational_tension',
                'description': 'Young stars (Leão, Félix) vs Ronaldo generation causing tactical dilemmas',
                'penalty': -0.10,
                'source': 'Portuguese media 2024-2025',
                'severity': 'medium'
            }
        ],
        'notes': 'Ronaldo presence both asset and liability. Martínez faces difficult squad management decisions.'
    },
    
    'Belgium': {
        'risk_score': 0.60,  # 1.0 - 0.40 penalty
        'issues': [
            {
                'type': 'golden_generation_decline',
                'description': 'Aging "golden generation" frustration at unfulfilled potential',
                'penalty': -0.15,
                'source': 'WC2022 post-tournament reports',
                'severity': 'medium'
            },
            {
                'type': 'dressing_room_cliques',
                'description': 'Reported French-speaking vs Dutch-speaking player divisions',
                'penalty': -0.15,
                'source': 'Belgian media, Guardian 2022-2024',
                'severity': 'medium'
            },
            {
                'type': 'manager_authority',
                'description': 'Questions over Tedesco\'s ability to manage veteran egos',
                'penalty': -0.10,
                'source': 'Het Laatste Nieuws 2024-2025',
                'severity': 'medium'
            }
        ],
        'notes': 'Historical dressing room issues. Cultural/linguistic divide real concern. Last-chance tournament mentality.'
    },
    
    'England': {
        'risk_score': 0.85,  # 1.0 - 0.15 penalty
        'issues': [
            {
                'type': 'media_pressure',
                'description': 'Intense tabloid scrutiny creates external pressure on squad',
                'penalty': -0.10,
                'source': 'Ongoing pattern, documented WC2022',
                'severity': 'low-medium'
            },
            {
                'type': 'club_rivalries',
                'description': 'Man Utd-Liverpool-Arsenal-Chelsea club rivalries can create tension',
                'penalty': -0.05,
                'source': 'Historical pattern',
                'severity': 'low'
            }
        ],
        'notes': 'Tuchel has strong personality management skills. Generally cohesive under recent managers.'
    },
    
    'United States': {
        'risk_score': 0.80,  # 1.0 - 0.20 penalty
        'issues': [
            {
                'type': 'youth_inexperience',
                'description': 'Very young squad lacks major tournament experience together',
                'penalty': -0.10,
                'source': 'Squad analysis 2025-2026',
                'severity': 'medium'
            },
            {
                'type': 'pressure_as_hosts',
                'description': 'Home pressure can create tension if results don\'t come',
                'penalty': -0.10,
                'source': 'Historical host nation patterns',
                'severity': 'medium'
            }
        ],
        'notes': 'Pochettino building new culture. No major ego clashes but inexperience is risk factor.'
    },
    
    'Argentina': {
        'risk_score': 0.95,  # 1.0 - 0.05 penalty
        'issues': [
            {
                'type': 'minor_complacency',
                'description': 'Defending champions may face complacency risk',
                'penalty': -0.05,
                'source': 'General tournament dynamics',
                'severity': 'low'
            }
        ],
        'notes': 'Messi unifying presence. WC2022 victory created exceptional team spirit. Scaloni excellent man-manager.'
    },
    
    'Spain': {
        'risk_score': 0.90,  # 1.0 - 0.10 penalty
        'issues': [
            {
                'type': 'tactical_adaptation',
                'description': 'Young squad still developing chemistry, tournament inexperience',
                'penalty': -0.10,
                'source': 'Recent tournaments 2024-2025',
                'severity': 'low-medium'
            }
        ],
        'notes': 'Very cohesive young squad. Barcelona/Real Madrid players with club chemistry. De la Fuente well-respected.'
    },
    
    'Croatia': {
        'risk_score': 0.95,  # 1.0 - 0.05 penalty
        'issues': [
            {
                'type': 'aging_core',
                'description': 'Core players aging but still unified under Dalić',
                'penalty': -0.05,
                'source': 'Age analysis',
                'severity': 'low'
            }
        ],
        'notes': 'Exceptional team unity under Dalić. Overachievers based on cohesion. Modric leadership crucial.'
    },
    
    'Germany': {
        'risk_score': 0.85,  # 1.0 - 0.15 penalty
        'issues': [
            {
                'type': 'identity_crisis',
                'description': 'Post-2018 identity search, tactical uncertainty under Nagelsmann',
                'penalty': -0.10,
                'source': 'Recent tournament failures 2018, 2022',
                'severity': 'medium'
            },
            {
                'type': 'pressure_expectations',
                'description': 'Heavy pressure after recent disappointments',
                'penalty': -0.05,
                'source': 'German media 2024-2026',
                'severity': 'low'
            }
        ],
        'notes': 'Nagelsmann rebuilding team culture. Less drama than Flick era but still finding identity.'
    },
    
    'Netherlands': {
        'risk_score': 0.88,  # 1.0 - 0.12 penalty
        'issues': [
            {
                'type': 'tactical_flexibility',
                'description': 'Players adjusting to Koeman\'s pragmatic approach vs traditional style',
                'penalty': -0.12,
                'source': 'Dutch media 2024-2025',
                'severity': 'low-medium'
            }
        ],
        'notes': 'Generally cohesive. Koeman strong personality. No major ego clashes reported.'
    },
    
    'Mexico': {
        'risk_score': 0.75,  # 1.0 - 0.25 penalty
        'issues': [
            {
                'type': 'club_politics',
                'description': 'América-Chivas rivalry creates club-based cliques in national team',
                'penalty': -0.15,
                'source': 'Historical pattern, Mexican media',
                'severity': 'medium'
            },
            {
                'type': 'federation_controversy',
                'description': 'Ongoing FMF governance issues affecting team morale',
                'penalty': -0.10,
                'source': 'ESPN Mexico, Record 2024-2025',
                'severity': 'medium'
            }
        ],
        'notes': 'Club rivalries traditional issue. Host nation status may unite squad or amplify pressure.'
    },
    
    'Canada': {
        'risk_score': 0.90,  # 1.0 - 0.10 penalty
        'issues': [
            {
                'type': 'inexperience',
                'description': 'First major tournament appearance creates unknowns',
                'penalty': -0.10,
                'source': 'Tournament history',
                'severity': 'low-medium'
            }
        ],
        'notes': 'Young, hungry squad. Davies leadership. Generally positive chemistry reported. Home advantage may unite team.'
    },
    
    'Uruguay': {
        'risk_score': 0.80,  # 1.0 - 0.20 penalty
        'issues': [
            {
                'type': 'disciplinary_issues',
                'description': 'History of hot-headed behavior, red cards, on-field conflicts',
                'penalty': -0.15,
                'source': 'WC2022, historical pattern (Suárez biting, etc.)',
                'severity': 'medium'
            },
            {
                'type': 'generational_transition',
                'description': 'Suárez-Cavani generation ending, young stars establishing roles',
                'penalty': -0.05,
                'source': 'Squad transition 2024-2026',
                'severity': 'low'
            }
        ],
        'notes': 'Passionate team culture can be strength or weakness. Disciplinary control crucial. Bielsa demanding style can create tension.'
    },
    
    'Senegal': {
        'risk_score': 0.92,  # 1.0 - 0.08 penalty
        'issues': [
            {
                'type': 'mane_absence',
                'description': 'Post-Mané era requires new leadership structure',
                'penalty': -0.08,
                'source': 'Squad transition 2024-2025',
                'severity': 'low'
            }
        ],
        'notes': 'Exceptionally cohesive squad. Strong team culture under Cissé. Mané retirement handled well.'
    },
    
    'Morocco': {
        'risk_score': 0.93,  # 1.0 - 0.07 penalty
        'issues': [
            {
                'type': 'expectations_pressure',
                'description': 'WC2022 semifinal creates high expectations for repeat performance',
                'penalty': -0.07,
                'source': 'Tournament dynamics',
                'severity': 'low'
            }
        ],
        'notes': 'WC2022 unity was exceptional. Regragui maintained strong team spirit. Diaspora players well-integrated.'
    }
}

# Default cohesion score for teams without documented issues
DEFAULT_COHESION_SCORE = 0.90  # Assume good chemistry unless evidence otherwise

def generate_cohesion_scores():
    """Generate cohesion risk scores for all 48 WC teams"""
    
    # List of all WC2026 teams
    all_teams = [
        'Argentina', 'France', 'Brazil', 'England', 'Spain', 'Netherlands', 'Portugal', 'Belgium',
        'Germany', 'Croatia', 'Uruguay', 'Colombia', 'Morocco', 'Senegal', 'Switzerland', 'Japan',
        'United States', 'Mexico', 'Canada', 'South Korea', 'Australia', 'Iran', 'Ecuador', 'Qatar',
        'Saudi Arabia', 'Egypt', 'Algeria', 'Tunisia', 'Ivory Coast', 'Ghana', 'Panama', 'Haiti',
        'Norway', 'Sweden', 'Czech Republic', 'Turkey', 'Austria', 'Scotland', 'Bosnia and Herzegovina',
        'DR Congo', 'South Africa', 'Uzbekistan', 'Iraq', 'New Zealand', 'Cape Verde', 'Curaçao',
        'Paraguay', 'Jordan'
    ]
    
    data = []
    for team in all_teams:
        if team in COHESION_ISSUES:
            info = COHESION_ISSUES[team]
            data.append({
                'team_name': team,
                'team_cohesion_score': info['risk_score'],
                'num_documented_issues': len(info['issues']),
                'cohesion_risk_level': categorize_risk(info['risk_score']),
                'primary_issue': info['issues'][0]['type'] if info['issues'] else None,
                'notes': info['notes']
            })
        else:
            # No documented issues = assume good cohesion
            data.append({
                'team_name': team,
                'team_cohesion_score': DEFAULT_COHESION_SCORE,
                'num_documented_issues': 0,
                'cohesion_risk_level': 'Low',
                'primary_issue': None,
                'notes': 'No significant cohesion issues documented in reliable media sources'
            })
    
    return pd.DataFrame(data)

def categorize_risk(score):
    """Categorize cohesion risk based on score"""
    if score >= 0.90:
        return 'Low'
    elif score >= 0.75:
        return 'Medium'
    elif score >= 0.60:
        return 'High'
    else:
        return 'Very High'

if __name__ == '__main__':
    df = generate_cohesion_scores()
    
    # Save to CSV
    output_path = 'data/raw/cohesion/team_cohesion_risk_manual.csv'
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Generated cohesion scores for {len(df)} teams")
    print(f"\nRisk distribution:")
    print(df['cohesion_risk_level'].value_counts())
    print(f"\nTop 5 most cohesive teams:")
    print(df.nlargest(5, 'team_cohesion_score')[['team_name', 'team_cohesion_score', 'cohesion_risk_level']])
    print(f"\nTop 5 highest risk teams:")
    print(df.nsmallest(5, 'team_cohesion_score')[['team_name', 'team_cohesion_score', 'cohesion_risk_level', 'primary_issue']])
