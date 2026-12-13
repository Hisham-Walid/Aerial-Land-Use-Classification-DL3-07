"""Immutable experiment settings transcribed from DL3-07 team assignment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
RESULTS_DIR = ROOT / 'results'
FIGURES_DIR = ROOT / 'figures'
CHECKPOINT_DIR = ROOT / 'checkpoints'
REPORT_DIR = ROOT / 'report'

TEAM_ID = 'DL3-07'
DATASET_ID = 'uc_merced'
ASSIGNED_LABEL_IDS = (5, 6, 7, 8, 9)
SEED = 2043
IMG_SIZE = (96, 96)
NUM_CLASSES = len(ASSIGNED_LABEL_IDS)
SAMPLES_PER_CLASS = {'train': 60, 'val': 20, 'test': 20}
BATCH_SIZE = 16
EPOCHS = {'A': 12, 'A-D': 12, 'B0': 8, 'B1': 4}
LEARNING_RATES = {'A': 1e-3, 'A-D': 1e-3, 'B0': 1e-3, 'B1': 1e-5}
MODELS = ('A', 'A-D', 'B0', 'B1')


def ensure_dirs():
    for p in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, CHECKPOINT_DIR, REPORT_DIR):
        p.mkdir(parents=True, exist_ok=True)
