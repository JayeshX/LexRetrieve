"""
Configuration for IPC scraper
"""
from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Scraping configuration
BASE_URL = "https://devgan.in"
IPC_SECTION_URL_TEMPLATE = f"{BASE_URL}/ipc/section/{{section_number}}"
ALL_SECTIONS_URL = f"{BASE_URL}/all_sections_ipc.php"

# Rate limiting (in seconds)
MIN_DELAY = 2.0
MAX_DELAY = 4.0

# Retry configuration
MAX_RETRIES = 3
RETRY_BACKOFF_FACTOR = 2  # Exponential backoff: 2, 4, 8 seconds

# Request configuration
REQUEST_TIMEOUT = 30
USER_AGENT = "IPC-RAG-Research-Bot/1.0 (Educational Purpose; +contact@example.com)"

# Output
RAW_OUTPUT_FILE = RAW_DATA_DIR / "ipc_sections_raw.json"
CHECKPOINT_FILE = RAW_DATA_DIR / "scraping_checkpoint.json"
LOG_FILE = LOGS_DIR / "scraper.log"
