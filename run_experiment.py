"""Entrypoint: python run_experiment.py --stage all

Stages can be run independently after their dependencies are present.
"""
import argparse
from src.config import SEED, ensure_dirs


def main():
    parser = argparse.ArgumentParser(description='AASTMT DL3-07 controlled CNN experiments')
    parser.add_argument('--stage', choices=['data', 'scratch', 'transfer', 'evaluate', 'report', 'all'],
                        default='all')
    parser.add_argument('--force-data', action='store_true',
                        help='Regenerate the split BEFORE training; never change it between model runs.')
    args = parser.parse_args()
    ensure_dirs()
    if args.stage in ('data', 'all'):
        from src.data_preparation import prepare_data
        prepare_data(force=args.force_data)
    if args.stage in ('scratch', 'transfer', 'evaluate', 'all'):
        from src.reproducibility import set_seed, environment_info, json_write
        from src.config import RESULTS_DIR
        set_seed(SEED)
        json_write(RESULTS_DIR / 'environment.json', environment_info())
    if args.stage in ('scratch', 'all'):
        from src.scratch_model import train_scratch
        train_scratch()
    if args.stage in ('transfer', 'all'):
        from src.transfer_model import train_transfer
        train_transfer()
    if args.stage in ('evaluate', 'all'):
        from src.evaluation import evaluate_all
        evaluate_all()
    if args.stage in ('report', 'all'):
        from src.report_generator import generate_report
        generate_report()


if __name__ == '__main__':
    main()
