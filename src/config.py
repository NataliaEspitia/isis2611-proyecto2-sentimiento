from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
SPLIT_FILE = ROOT / "splits" / "train_validation_ids.csv"
MODELS_DIR = ROOT / "models"
SUBMISSIONS_DIR = ROOT / "submissions"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
LABELS = ["negativo", "neutral", "positivo"]
