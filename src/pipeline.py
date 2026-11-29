"""Unified Practical SEO Assistant Pipeline."""

import logging
import time
from typing import Any, Dict, Optional

from src.eeat_features import compute_eeat_subscores, extract_eeat_features
from src.eeat_model import predict_eeat
from src.fetcher import fetch_url
from src.keywords import extract_and_merge_keywords
from src.preprocess import clean_text, get_text_stats
from src.suggestions import generate_seo_metadata, generate_suggestions
from src.trends import rank_keywords_with_trends

logger = logging.getLogger(__name__)


def analyze(
    text: Optional[str] = None,
    url: Optional[str] = None,
    geo: str = "IN",
    top_n_keywords: int = 15,
) -> Dict[str, Any]:
    """Execute complete SEO and EEAT analysis pipeline for a URL or direct text.
    
    Args:
        text: Optional raw text input.
        url: Optional webpage URL.
        geo: Google Trends country code (default 'IN').
        top_n_keywords: Number of keywords to recommend.
        
    Returns:
        Structured dictionary containing all metrics, scores, predictions, and recommendations.
    """
    start_time = time.time()
    metadata: Dict[str, Any] = {}
    page_title = ""
    meta_description = ""

    # 1. Fetch content if URL provided
    if url:
        fetch_result = fetch_url(url)
        if not fetch_result.get("success"):
            return {
                "success": False,
                "error": fetch_result.get("error", "Failed to fetch webpage content."),
                "url": url,
                "processing_time_sec": round(time.time() - start_time, 2),
            }
        text = fetch_result.get("main_text", "")
        page_title = fetch_result.get("title", "")
        meta_description = fetch_result.get("meta_description", "")
        metadata = fetch_result

    # Validate content
    if not text or len(text.strip()) == 0:
        return {
            "success": False,
            "error": "Content is empty or contains no readable text.",
            "processing_time_sec": round(time.time() - start_time, 2),
        }

    # 2. Text preprocessing and basic stats
    cleaned_body = clean_text(text, keep_sentences=True)
    text_stats = get_text_stats(cleaned_body)

    if text_stats["word_count"] < 10:
        return {
            "success": False,
            "error": "Content too short for meaningful SEO and EEAT analysis (less than 10 words).",
            "text_stats": text_stats,
            "processing_time_sec": round(time.time() - start_time, 2),
        }

    # 3. Keyword Extraction & Merging (KeyBERT + YAKE)
    merged_keywords = extract_and_merge_keywords(cleaned_body, top_n=top_n_keywords)

    # 4. Search Demand & Ranking (Google Trends with offline fallback)
    ranked_keywords, trend_source = rank_keywords_with_trends(merged_keywords, geo=geo)

    # 5. EEAT Feature Extraction & Sub-score Calculation
    eeat_feats = extract_eeat_features(cleaned_body, metadata=metadata)
    subscores = compute_eeat_subscores(eeat_feats)
    overall_score = subscores["overall_eeat"]

    # 6. ML Quality Classification
    ml_verdict = predict_eeat(eeat_feats)

    # 7. Actionable Rule-based Suggestions & SEO Metadata
    suggestions_list = generate_suggestions(
        features=eeat_feats,
        subscores=subscores,
        keywords=ranked_keywords,
        current_title=page_title,
        current_meta=meta_description,
        text=cleaned_body,
    )

    seo_meta = generate_seo_metadata(
        current_title=page_title,
        current_meta=meta_description,
        top_keywords=ranked_keywords,
        text=cleaned_body,
    )

    elapsed = round(time.time() - start_time, 2)

    return {
        "success": True,
        "input_type": "url" if url else "text",
        "url": url,
        "page_title": page_title,
        "meta_description": meta_description,
        "processing_time_sec": elapsed,
        "text_stats": text_stats,
        "ranked_keywords": ranked_keywords,
        "trend_source": trend_source,
        "eeat_features": eeat_feats,
        "eeat_subscores": subscores,
        "overall_score": overall_score,
        "ml_prediction": {
            "label": ml_verdict.get("label"),
            "is_high_quality": (ml_verdict.get("prediction") == 1),
            "probability": ml_verdict.get("probability"),
            "confidence": ml_verdict.get("confidence"),
            "top_contributing_features": ml_verdict.get("top_features", []),
            "model_type": ml_verdict.get("model_type"),
        },
        "suggestions": suggestions_list,
        "seo_metadata_recommendations": seo_meta,
    }
