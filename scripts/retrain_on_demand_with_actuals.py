"""On-demand retraining for v5 model using completed WC2026 actual group results.

Usage:
  python scripts/retrain_on_demand_with_actuals.py
  python scripts/retrain_on_demand_with_actuals.py --actuals-csv data/raw/wc2026_group_stage_actual_results.csv --version v5_ondemand
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.v5_model import WC2026PredictorV5


def main() -> None:
    parser = argparse.ArgumentParser(description="On-demand retrain of v5 model with completed actual WC2026 group results")
    parser.add_argument(
        "--actuals-csv",
        default="data/raw/wc2026_group_stage_actual_results.csv",
        help="Path to actual group-stage results CSV",
    )
    parser.add_argument(
        "--version",
        default="v5_ondemand",
        help="Version tag for saved model",
    )
    parser.add_argument(
        "--no-actuals-in-training",
        action="store_true",
        help="Use completed actuals for Elo updates only, not training set augmentation",
    )
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("ON-DEMAND RETRAIN: v5 + COMPLETED WC2026 ACTUALS")
    print("=" * 80)

    predictor = WC2026PredictorV5()
    predictor.train(
        on_demand_actuals_csv=args.actuals_csv,
        include_actuals_in_training=not args.no_actuals_in_training,
    )
    predictor.print_model_summary()
    model_path = predictor.save_model(version=args.version)

    print("\n" + "=" * 80)
    print("ON-DEMAND RETRAIN COMPLETE")
    print("=" * 80)
    print(f"Model path: {model_path}")
    print("Next step: run `python scripts/generate_full_tournament_with_matches.py` to use this newest model.")


if __name__ == "__main__":
    main()
