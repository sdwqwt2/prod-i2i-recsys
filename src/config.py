from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
OUTPUTS_DIR = ROOT_DIR / "outputs"

CATALOG_PATH = DATA_DIR / "catalog.parquet"
HISTORY_PATH = DATA_DIR / "history.parquet"
REQUESTS_PATH = DATA_DIR / "requests.parquet"

HISTORY_BY_MC_DIR = ARTIFACTS_DIR / "history_by_mc"
ACTIVE_CATALOG_PATH = ARTIFACTS_DIR / "active_catalog.parquet"

US_IN_SEC = 1_000_000
US_IN_HOUR = US_IN_SEC * 3600
US_IN_DAY = US_IN_HOUR * 24

ANCHOR_WINDOW_HOURS = 6
TARGET_WINDOW_HOURS = 24

VAL_CUTOFF_US = -TARGET_WINDOW_HOURS * US_IN_HOUR
TEST_CUTOFF_US = 0

RANDOM_SEED = 42
