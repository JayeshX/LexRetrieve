from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://devgan.in/ipc/section/{section_number}/"

START_SECTION = 1
END_SECTION = 511  # IPC total sections (adjust if needed)

REQUEST_DELAY_MIN = 2
REQUEST_DELAY_MAX = 4

OUTPUT_FILE = RAW_DIR / "ipc_sections_raw.json"
