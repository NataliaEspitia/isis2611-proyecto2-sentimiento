from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
SPLIT_FILE = ROOT / "splits" / "train_validation_ids.csv"
ORIGIN_FILE = ROOT / "splits" / "train_origin.csv"        # id -> origen (parte1 / nueva), derivado del train de la Parte 1
PART1_TRAIN = DATA_RAW / "part1_train.csv"                  # train.csv oficial de la Parte 1 (opcional, no se versiona)
MODELS_DIR = ROOT / "models"
SUBMISSIONS_DIR = ROOT / "submissions"
REPORTS_DIR = ROOT / "reports"
EXPERIMENTS_DIR = REPORTS_DIR / "experiments"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
LABELS = ["negativo", "neutral", "positivo"]
