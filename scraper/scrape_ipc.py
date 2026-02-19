import json
import logging
import random
import time
from typing import Dict, List, Optional

from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
from tqdm import tqdm
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.config import (
    BASE_URL,
    START_SECTION,
    END_SECTION,
    REQUEST_DELAY_MIN,
    REQUEST_DELAY_MAX,
    OUTPUT_FILE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


class IPCScraper:
    """
    IPC scraper using Playwright to bypass JS requirement.
    """

    def __init__(self) -> None:
        self.data: List[Dict] = []

    def random_delay(self) -> None:
        delay = random.uniform(REQUEST_DELAY_MIN, REQUEST_DELAY_MAX)
        time.sleep(delay)

    # def fetch_section(self, page, section_number: int) -> Optional[Dict]:
    #     url = BASE_URL.format(section_number=section_number)

    #     try:
    #         page.goto(url, timeout=60000)
    #         page.wait_for_load_state("networkidle")

    #         html = page.content()
    #         # html = page.content()

    #         with open("debug_section_300.html", "w", encoding="utf-8") as f:
    #             f.write(html)
            
    #         print("Saved debug HTML.")
    #         return None

    #         soup = BeautifulSoup(html, "html.parser")

    #         title_tag = soup.find("h1")
    #         content_div = soup.find("div", {"class": "post-content"})

    #         if not title_tag or not content_div:
    #             logger.warning(f"Section {section_number} parsing failed.")
    #             return None

    #         title = title_tag.get_text(strip=True)
    #         content_html = str(content_div)
    #         content_text = content_div.get_text(separator="\n", strip=True)

    #         return {
    #             "section_number": f"IPC {section_number}",
    #             "title": title,
    #             "url": url,
    #             "content_html": content_html,
    #             "content_text": content_text,
    #         }

    #     except Exception as e:
    #         logger.error(f"Error scraping section {section_number}: {e}")
    #         return None
    def fetch_section(self, page, section_number: int) -> Optional[Dict]:
        url = BASE_URL.format(section_number=section_number)
    
        try:
            page.goto(url, timeout=60000)
            page.wait_for_load_state("networkidle")
    
            # Remove blocking overlay
            page.evaluate("""
                const notif = document.getElementById('notification');
                if (notif) notif.remove();
            """)
    
            html = page.content()
            soup = BeautifulSoup(html, "html.parser")
    
            # Extract title
            page_title = soup.title.string if soup.title else ""
            title = page_title.split("|")[0].strip()
    
            # Extract paragraphs
            paragraphs = soup.find_all("p")
    
            content_blocks = []
            for p in paragraphs:
                text = p.get_text(strip=True)
                if len(text) > 40:
                    content_blocks.append(text)
    
            content_text = "\n".join(content_blocks)
    
            if not content_text:
                logger.warning(f"Section {section_number} parsing failed.")
                return None
    
            return {
                "section_number": f"IPC {section_number}",
                "title": title,
                "url": url,
                "content_html": html,
                "content_text": content_text,
            }
    
        except Exception as e:
            logger.error(f"Error scraping section {section_number}: {e}")
            return None


    def save_progress(self) -> None:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def scrape(self) -> None:
        logger.info("Starting IPC scraping with Playwright...")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()

            for section_number in tqdm(range(START_SECTION, END_SECTION + 1)):
            # for section_number in tqdm(range(300,301)):
                section_data = self.fetch_section(page, section_number)

                if section_data:
                    self.data.append(section_data)
                    logger.info(f"Scraped Section {section_number}")
                    self.save_progress()

                self.random_delay()

            browser.close()

        logger.info(f"Scraping completed. Total sections scraped: {len(self.data)}")


if __name__ == "__main__":
    scraper = IPCScraper()
    scraper.scrape()
