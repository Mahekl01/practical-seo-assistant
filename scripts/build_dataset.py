"""Dataset construction script: Scrapes real pages and integrates synthetic samples."""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests

from scripts.generate_synthetic_data import generate_synthetic_dataset
from src.eeat_features import FEATURE_COLUMNS, extract_eeat_features
from src.fetcher import fetch_url

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "dataset.csv"

# Real seed URLs for High-Quality (Label 1)
HIGH_QUALITY_SEEDS = [
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://en.wikipedia.org/wiki/Machine_learning",
    "https://en.wikipedia.org/wiki/Deep_learning",
    "https://en.wikipedia.org/wiki/Natural_language_processing",
    "https://en.wikipedia.org/wiki/Quantum_computing",
    "https://en.wikipedia.org/wiki/CRISPR_gene_editing",
    "https://en.wikipedia.org/wiki/Photosynthesis",
    "https://en.wikipedia.org/wiki/Plate_tectonics",
    "https://en.wikipedia.org/wiki/Theory_of_relativity",
    "https://en.wikipedia.org/wiki/Antibiotic_resistance",
    "https://en.wikipedia.org/wiki/Renewable_energy",
    "https://en.wikipedia.org/wiki/James_Webb_Space_Telescope",
    "https://developer.mozilla.org/en-US/docs/Web/HTTP/Overview",
    "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Introduction",
    "https://www.nature.com",
    "https://www.nasa.gov",
]

# Real seed URLs for Low-Quality (Label 0) / Content aggregators
LOW_QUALITY_SEEDS = [
    "https://web.archive.org/web/20210506041535/http://ezinearticles.com/?How-To-Choose-The-Best-Car-Insurance&id=1039485",
    "https://web.archive.org/web/20200812154522/http://ezinearticles.com/?Weight-Loss-Tips-That-Work-Fast&id=987654",
]


def scrape_seed_urls(urls: List[str], label: int, max_pages: int = 15) -> List[Dict[str, Any]]:
    """Attempt to scrape real web pages with polite delays and error containment."""
    results = []
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    count = 0

    for url in urls:
        if count >= max_pages:
            break
        try:
            logger.info(f"Attempting to fetch real page ({label}): {url}")
            time.sleep(1.5)  # Respectful rate limiting
            page_data = fetch_url(url, timeout=8)

            if page_data.get("success") and len(page_data.get("main_text", "")) > 100:
                text = page_data["main_text"]
                # Save raw sample
                url_hash = hashlib.md5(url.encode()).hexdigest()[:10]
                raw_file = RAW_DIR / f"real_{label}_{url_hash}.txt"
                with open(raw_file, "w", encoding="utf-8") as rf:
                    rf.write(f"URL: {url}\nTitle: {page_data.get('title')}\n\n{text}")

                # Extract features
                feats = extract_eeat_features(text, metadata=page_data)
                feats["label"] = int(label)
                feats["source"] = "real"
                results.append(feats)
                count += 1
                logger.info(f"Successfully scraped & processed real sample {count}: {url[:45]}...")
        except Exception as e:
            logger.warning(f"Could not scrape {url}: {e}")

    return results


def build_complete_dataset(target_total_rows: int = 700) -> pd.DataFrame:
    """Build dataset combining real scrapes where accessible and realistic synthetic data."""
    real_records: List[Dict[str, Any]] = []

    try:
        logger.info("Attempting real web scrapes for High-Quality seeds...")
        hq_real = scrape_seed_urls(HIGH_QUALITY_SEEDS, label=1, max_pages=10)
        real_records.extend(hq_real)
    except Exception as e:
        logger.warning(f"Real scraping encountered issue: {e}")

    try:
        logger.info("Attempting real web scrapes for Low-Quality seeds...")
        lq_real = scrape_seed_urls(LOW_QUALITY_SEEDS, label=0, max_pages=5)
        real_records.extend(lq_real)
    except Exception as e:
        logger.warning(f"Real low quality scrape skipped: {e}")

    real_count = len(real_records)
    logger.info(f"Harvested {real_count} real web pages.")

    # Fill remainder with synthetic samples
    synthetic_needed = max(600, target_total_rows - real_count)
    logger.info(f"Generating {synthetic_needed} synthetic samples to guarantee >= 600 total rows...")
    synthetic_df = generate_synthetic_dataset(
        n_samples=synthetic_needed,
        noise_std=0.05,
        label_noise_rate=0.08,
        random_state=42,
    )

    if real_count > 0:
        real_df = pd.DataFrame(real_records)
        combined_df = pd.concat([real_df, synthetic_df], ignore_index=True)
    else:
        combined_df = synthetic_df

    # Shuffle combined dataset
    combined_df = combined_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Persist dataset
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(PROCESSED_DATA_PATH, index=False)

    logger.info(
        f"Final dataset built and saved to {PROCESSED_DATA_PATH}.\n"
        f"Total rows: {len(combined_df)}\n"
        f"Sources: {combined_df['source'].value_counts().to_dict()}\n"
        f"Class balance: {combined_df['label'].value_counts().to_dict()}"
    )

    return combined_df


if __name__ == "__main__":
    build_complete_dataset()
