from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
MODEL_DIR = ARTIFACTS / "models"
REPORT_DIR = ARTIFACTS / "reports"
DB_PATH = ROOT / "customer_iq.db"

for folder in (DATA_RAW, DATA_PROCESSED, MODEL_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)
