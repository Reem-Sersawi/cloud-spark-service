"""Settings, read from environment variables or from the .env file in the project folder."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _load_env_file():
    env_file = PROJECT_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()

# cloud storage (Azure Files share mounted in the container). Datasets and results live here.
DATA_ROOT = Path(os.environ.get("DATA_ROOT", PROJECT_DIR / "storage"))
# job history database stays on the local disk (SQLite does not like network shares)
STATE_DIR = Path(os.environ.get("APP_STATE_DIR", PROJECT_DIR / "state"))
SPARK_MASTER = os.environ.get("SPARK_MASTER", "local[*]")
# extra spark-submit arguments, e.g. --conf spark.executor.memory=2g
SPARK_SUBMIT_ARGS = os.environ.get("SPARK_SUBMIT_ARGS", "")
SPARK_UI_URL = os.environ.get("SPARK_UI_URL", "")          # shown to users as a link
SPARK_MASTER_JSON = os.environ.get("SPARK_MASTER_JSON", "")  # e.g. http://localhost:8080/json/
CLOUD_NAME = os.environ.get("CLOUD_NAME", "Local test")

JOBS_DIR = PROJECT_DIR / "spark_jobs"
DATASETS_DIR = DATA_ROOT / "datasets"
RESULTS_DIR = DATA_ROOT / "results"
DB_PATH = STATE_DIR / "jobs.db"
LOGS_DIR = STATE_DIR / "logs"

for d in (DATASETS_DIR, RESULTS_DIR, STATE_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)
