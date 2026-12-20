from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VALIDATION_DIR = DATA_DIR / "validation"
ARTIFACT_DIR = BASE_DIR / "ml" / "artifacts"
TEMPLATE_DIR = BASE_DIR / "templates"

API_PREFIX = "/api/v1"

# horizon name -> number of dekads ahead (the same names the frontend sends)
HORIZONS = {"flash_20d": 2, "seasonal_1m": 3, "seasonal_3m": 9}