"""Train v5 model: FIFA-baseline Elo + Recent Form + Coach + Cohesion"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.v5_model import WC2026PredictorV5
import warnings
warnings.filterwarnings('ignore')

# Train model
print("Training v5 model...")
predictor = WC2026PredictorV5()
predictor.train()

# Print summary
predictor.print_model_summary()

# Save model
print("\n" + "="*80)
print("Saving model...")
model_path = predictor.save_model(version='v5')

print("\n" + "="*80)
print("COMPARISON TO PREVIOUS VERSIONS")
print("="*80)
print("\nv1 (WC-only Elo 2010-2022 + Cohesion):")
print("  Training: 192 group matches (2010-2022)")
print("  LOTO-CV Accuracy: 56.8%")
print("  LOTO-CV Log Loss: 0.955")

print("\nv3 (Competitive Elo 2023-2026 + Cohesion):")
print("  Training: 192 group matches (2010-2022)")
print("  LOTO-CV Accuracy: 49.5%")
print("  LOTO-CV Log Loss: 1.036")

print("\nv4 (WC-only Elo 2010-2022 + Qualification Stats + Cohesion):")
print("  Training: 192 group matches (2010-2022)")
print("  LOTO-CV Accuracy: 54.2%")
print("  LOTO-CV Log Loss: 1.033")

print(f"\nv5 (FIFA-baseline Elo + Recent Form 2023-2026 + Coach + Cohesion):")
print(f"  Training: {predictor.cv_scores['training_matches']} matches (2022 WC only)")
print(f"  Training Accuracy: {predictor.cv_scores['training_accuracy']:.1%}")
print(f"  Training Log Loss: {predictor.cv_scores['training_log_loss']:.3f}")
print(f"\n  Elo Source: FIFA rankings (March 2023)")
print(f"  Elo Updates: {len(predictor.recent_matches)} matches (March 2023 - June 2026)")
print(f"  Time-constrained: ✓ (only last 3 years)")
print(f"  Coach quality: ✓ (static performance score)")
print(f"  Current squads: ✓ (2026 cohesion scores)")

print("\n" + "="*80)
print("KEY ADVANTAGES OF v5")
print("="*80)
print("✅ FIFA baseline incorporates ALL pre-2023 history (no data loss)")
print("✅ Recent form only (2023-2026) reflects current squads")
print("✅ Trained on 2022 WC (most recent, same generation)")
print("✅ Coach performance captures tactical quality")
print("✅ No CV data leakage (single tournament training)")
print("✅ Friendlies included with low weight (captures pre-WC form)")

print("\n✓ v5 Model ready for WC2026 predictions!")
