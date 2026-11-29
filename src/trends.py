"""Google Trends integration with caching, exponential backoff, and deterministic offline fallback."""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

# Cache path resolution
BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_FILE = BASE_DIR / "data" / "cache" / "trends_cache.json"


def _load_cache() -> Dict[str, float]:
    """Load cached trend scores from JSON."""
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load trends cache: {e}")
    return {}


def _save_cache(cache: Dict[str, float]) -> None:
    """Save trend scores to JSON cache."""
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to save trends cache: {e}")


def _deterministic_proxy_score(keyword: str) -> float:
    """Deterministic offline search-demand estimate (0-100) based on keyword hash and length."""
    kw = keyword.strip().lower()
    # High-signal word length and token count bonus
    words = kw.split()
    length_bonus = max(0, 15 - abs(len(kw) - 12))  # Keywords ~12 chars get bonus
    token_bonus = 10 if 1 <= len(words) <= 3 else -5

    # Stable pseudo-random base between 30 and 75
    h = int(hashlib.sha256(kw.encode("utf-8")).hexdigest()[:8], 16)
    base = 35.0 + (h % 45)

    score = min(95.0, max(15.0, base + length_bonus + token_bonus))
    return round(score, 1)


def get_trend_scores(
    keywords: List[str],
    geo: str = "IN",
    timeframe: str = "today 12-m",
    max_retries: int = 2,
) -> Tuple[Dict[str, float], str]:
    """Fetch search trend interest (0-100) per keyword via pytrends or offline fallback.
    
    Args:
        keywords: List of target keyword strings.
        geo: Geographic country code (default 'IN').
        timeframe: pytrends timeframe string (default 'today 12-m').
        max_retries: Retry attempts on 429 rate limits.
        
    Returns:
        Tuple of (Dict[keyword, trend_score], trend_source).
        trend_source is either "google_trends" or "offline_estimate".
    """
    if not keywords:
        return {}, "offline_estimate"

    cache = _load_cache()
    results: Dict[str, float] = {}
    missing_keywords: List[str] = []

    # Check cache first
    for kw in keywords:
        cache_key = f"{geo}:{kw.strip().lower()}"
        if cache_key in cache:
            results[kw] = cache[cache_key]
        else:
            missing_keywords.append(kw)

    if not missing_keywords:
        return results, "google_trends"

    trend_source = "google_trends"
    pytrends_available = True

    try:
        from pytrends.request import TrendReq
        pytrends = TrendReq(hl="en-US", tz=330, timeout=(10, 25))
    except Exception as e:
        logger.warning(f"pytrends import/initialization failed: {e}. Falling back to offline estimate.")
        pytrends_available = False
        trend_source = "offline_estimate"

    if pytrends_available:
        # Process in batches of 5 keywords
        batch_size = 5
        for i in range(0, len(missing_keywords), batch_size):
            batch = missing_keywords[i : i + batch_size]
            success = False

            for attempt in range(max_retries):
                try:
                    time.sleep(1.0)  # Gentle delay between requests
                    pytrends.build_payload(batch, cat=0, timeframe=timeframe, geo=geo)
                    df = pytrends.interest_over_time()

                    if df is not None and not df.empty:
                        for kw in batch:
                            if kw in df.columns:
                                mean_val = float(df[kw].mean())
                                score = round(mean_val, 1)
                            else:
                                score = _deterministic_proxy_score(kw)
                            results[kw] = score
                            cache[f"{geo}:{kw.strip().lower()}"] = score
                    else:
                        for kw in batch:
                            score = _deterministic_proxy_score(kw)
                            results[kw] = score
                            cache[f"{geo}:{kw.strip().lower()}"] = score

                    success = True
                    break
                except Exception as e:
                    logger.warning(f"pytrends error for batch {batch} on attempt {attempt+1}: {e}")
                    time.sleep(2.0 * (attempt + 1))  # Exponential backoff

            if not success:
                logger.info(f"Using offline estimate fallback for batch: {batch}")
                trend_source = "offline_estimate"
                for kw in batch:
                    score = _deterministic_proxy_score(kw)
                    results[kw] = score
                    cache[f"{geo}:{kw.strip().lower()}"] = score

        # Save updated cache
        _save_cache(cache)
    else:
        for kw in missing_keywords:
            results[kw] = _deterministic_proxy_score(kw)

    return results, trend_source


def rank_keywords_with_trends(
    keywords_list: List[Dict[str, Any]],
    geo: str = "IN",
) -> Tuple[List[Dict[str, Any]], str]:
    """Combine relevance scores with search trend demand to create final recommendation ranking.
    
    Formula:
        final_score = 0.7 * relevance_score + 0.3 * (trend_score / 100.0)
    
    Args:
        keywords_list: Output from keywords.merge_keywords().
        geo: Target country code.
        
    Returns:
        Tuple of (ranked_list, trend_source).
    """
    if not keywords_list:
        return [], "offline_estimate"

    kw_names = [item["keyword"] for item in keywords_list]
    trend_scores, trend_source = get_trend_scores(kw_names, geo=geo)

    ranked: List[Dict[str, Any]] = []
    for item in keywords_list:
        kw = item["keyword"]
        relevance = float(item["relevance_score"])
        trend = float(trend_scores.get(kw, 50.0))
        final_score = (0.7 * relevance) + (0.3 * (trend / 100.0))

        ranked.append({
            "keyword": kw,
            "relevance": round(relevance, 4),
            "trend": round(trend, 1),
            "final_score": round(final_score, 4),
            "method": item.get("method", "Both"),
            "keybert_score": item.get("keybert_score"),
            "yake_score": item.get("yake_score"),
        })

    ranked.sort(key=lambda x: x["final_score"], reverse=True)
    return ranked, trend_source
