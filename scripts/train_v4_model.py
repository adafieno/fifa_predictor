"""Train v4 model: WC-only Elo + WC2026 Qualification Stats + Cohesion"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.production_model import WC2026Predictor
import warnings
warnings.filterwarnings('ignore')

# Train model
print("Training v4 model...")
predictor = WC2026Predictor()
predictor.train()

# Print summary
print("\n" + "="*80)
print("MODEL SUMMARY")
print("="*80)

print(f"\nFeatures ({len(predictor.feature_names)}):")
for i, feat in enumerate(predictor.feature_names, 1):
    print(f"  {i}. {feat}")

print(f"\nTop 20 Teams (WC-only Elo):")
sorted_teams = sorted(predictor.elo_ratings.items(), key=lambda x: x[1], reverse=True)
for i, (team, elo) in enumerate(sorted_teams[:20], 1):
    # Get qualification stats
    qual = predictor.qualification_stats.get(team, {})
    win_rate = qual.get('win_rate', 0.0)
    n_matches = qual.get('n_matches', 0)
    print(f"  {i:2d}. {team:20s}  Elo: {elo:7.2f}  |  Qual: {win_rate:.1%} ({n_matches} matches)")

# Save model
print("\n" + "="*80)
print("Saving model...")
model_path = predictor.save_model(version='v4')

print("\n✓ Training complete!")
print(f"\nCross-validation performance:")
print(f"  Average Log Loss: {predictor.cv_scores['avg_log_loss']:.3f}")
print(f"  Average Accuracy: {predictor.cv_scores['avg_accuracy']:.1%}")

print("\n" + "="*80)
print("COMPARISON TO PREVIOUS VERSIONS")
print("="*80)
print("\nv1 (WC-only Elo + Cohesion):")
print("  Average Log Loss: 0.955")
print("  Average Accuracy: 56.8%")

print("\nv3 (Competitive Elo + Cohesion):")
print("  Average Log Loss: 1.036")
print("  Average Accuracy: 49.5%")

print(f"\nv4 (WC-only Elo + Qualification Stats + Cohesion):")
print(f"  Average Log Loss: {predictor.cv_scores['avg_log_loss']:.3f}")
print(f"  Average Accuracy: {predictor.cv_scores['avg_accuracy']:.1%}")

# Calculate improvement
if predictor.cv_scores['avg_accuracy'] > 0.568:
    print(f"\n✅ IMPROVEMENT: +{(predictor.cv_scores['avg_accuracy'] - 0.568)*100:.1f}% over v1")
elif predictor.cv_scores['avg_accuracy'] > 0.495:
    print(f"\n✅ BETTER THAN v3: +{(predictor.cv_scores['avg_accuracy'] - 0.495)*100:.1f}%")
else:
    print(f"\n⚠️ REGRESSION: {(predictor.cv_scores['avg_accuracy'] - 0.568)*100:.1f}% vs v1")
