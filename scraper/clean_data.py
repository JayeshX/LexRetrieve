import json
import logging
import re
from typing import Dict, List
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.config import RAW_DIR, DATA_DIR

PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = RAW_DIR / "ipc_sections_raw.json"
OUTPUT_FILE = PROCESSED_DIR / "ipc_sections_cleaned.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


class IPCCleaner:
    """
    Cleans raw IPC scraped data into structured corpus
    """

    def __init__(self) -> None:
        self.raw_data: List[Dict] = []
        self.cleaned_data: List[Dict] = []

    def load_raw(self) -> None:
        logger.info(f"Loading raw data from {RAW_FILE}")
        with open(RAW_FILE, "r", encoding="utf-8") as f:
            self.raw_data = json.load(f)
        logger.info(f"Loaded {len(self.raw_data)} raw sections")

    @staticmethod
    def extract_section_number(section_str: str) -> int:
        match = re.search(r"\d+", section_str)
        return int(match.group()) if match else -1

    @staticmethod
    def clean_text(text: str) -> str:
        # Remove excessive whitespace
        text = re.sub(r"\s+", " ", text)

        # Remove navigation junk patterns if any
        junk_patterns = [
            "Next Section",
            "Previous Section",
            "Bare Act",
        ]

        for pattern in junk_patterns:
            text = text.replace(pattern, "")

        return text.strip()

    def process(self) -> None:
        logger.info("Starting cleaning process...")

        for entry in self.raw_data:
            section_str = entry.get("section_number", "")
            title = entry.get("title", "")
            content = entry.get("content_text", "")

            section_number = self.extract_section_number(section_str)

            if section_number == -1:
                logger.warning(f"Invalid section number: {section_str}")
                continue

            cleaned_text = self.clean_text(content)

            if len(cleaned_text) < 50:
                logger.warning(f"Section {section_number} too short, skipped.")
                continue

            cleaned_entry = {
                "section_number": section_number,
                "section_id": f"IPC_{section_number}",
                "title": title.replace(f"IPC Section {section_number} -", "").strip(),
                "full_text": cleaned_text,
                "word_count": len(cleaned_text.split()),
            }

            self.cleaned_data.append(cleaned_entry)

        logger.info(f"Cleaned sections: {len(self.cleaned_data)}")

    def save(self) -> None:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(self.cleaned_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved cleaned dataset to {OUTPUT_FILE.resolve()}")

    def run(self) -> None:
        self.load_raw()
        self.process()
        self.save()


if __name__ == "__main__":
    cleaner = IPCCleaner()
    cleaner.run()
