"""
Master scheduler to run all data connectors
Can be scheduled via Windows Task Scheduler or run manually
"""

import sys
import logging
import os
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from connectors.footballdata_connector import FootballDataConnector
from connectors.worldbank_connector import WorldBankConnector
from connectors.fbref_connector import FBrefConnector

logging.basicConfig(
    level=getattr(logging, os.getenv('LOG_LEVEL', 'INFO').upper(), logging.INFO),
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def run_daily_connectors():
    """Run connectors that should execute daily"""
    logger.info("=" * 60)
    logger.info("Starting daily data collection...")
    logger.info("=" * 60)
    
    connectors = [
        FootballDataConnector(),
        FBrefConnector(),
    ]
    
    results = {}
    
    for connector in connectors:
        try:
            logger.info(f"\n>>> Running {connector.name}...")
            rows = connector.run()
            results[connector.name] = {'status': 'success', 'rows': rows}
        except Exception as e:
            logger.error(f"[FAILED] {connector.name}: {e}")
            results[connector.name] = {'status': 'failed', 'error': str(e)}
    
    return results


def run_weekly_connectors():
    """Run connectors that should execute weekly"""
    logger.info("=" * 60)
    logger.info("Starting weekly data collection...")
    logger.info("=" * 60)
    
    connectors = [
        WorldBankConnector(),
    ]
    
    results = {}
    
    for connector in connectors:
        try:
            logger.info(f"\n>>> Running {connector.name}...")
            rows = connector.run()
            results[connector.name] = {'status': 'success', 'rows': rows}
        except Exception as e:
            logger.error(f"[FAILED] {connector.name}: {e}")
            results[connector.name] = {'status': 'failed', 'error': str(e)}
    
    return results


def print_summary(results: dict):
    """Print execution summary"""
    logger.info("\n" + "=" * 60)
    logger.info("Execution Summary")
    logger.info("=" * 60)
    
    success_count = sum(1 for r in results.values() if r['status'] == 'success')
    failed_count = len(results) - success_count
    
    for name, result in results.items():
        if result['status'] == 'success':
            logger.info(f"[SUCCESS] {name}: {result.get('rows', 0)} rows")
        else:
            logger.error(f"[FAILED] {name}: {result.get('error', 'Unknown error')}")
    
    logger.info(f"\nTotal: {success_count} succeeded, {failed_count} failed")
    logger.info("=" * 60)


def main():
    """Main execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run data collection connectors')
    parser.add_argument(
        '--mode',
        choices=['daily', 'weekly', 'all'],
        default='all',
        help='Which connectors to run (default: all)'
    )
    
    args = parser.parse_args()
    
    results = {}
    
    if args.mode in ['daily', 'all']:
        results.update(run_daily_connectors())
    
    if args.mode in ['weekly', 'all']:
        results.update(run_weekly_connectors())
    
    print_summary(results)
    
    # Exit with error code if any failed
    if any(r['status'] == 'failed' for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
