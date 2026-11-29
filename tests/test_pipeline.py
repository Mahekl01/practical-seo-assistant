"""Comprehensive pytest test suite for Practical SEO Assistant."""

import math
from pathlib import Path

import pytest

from src.eeat_features import FEATURE_COLUMNS, compute_eeat_subscores, extract_eeat_features
from src.eeat_model import predict_eeat
from src.fetcher import fetch_url
from src.keywords import extract_and_merge_keywords, extract_keybert, extract_yake
from src.pipeline import analyze
from src.preprocess import clean_text, get_text_stats
from src.trends import _deterministic_proxy_score, get_trend_scores, rank_keywords_with_trends

GOOD_SAMPLE_TEXT = """# Advances in Clinical Immunotherapy and Oncological Diagnostics

Targeted monoclonal antibodies directed against PD-1/PD-L1 checkpoint receptors have fundamentally altered oncology treatment. In our prospective phase-III cohort of 350 patients conducted across four academic teaching hospitals, we tested biomarker stratification based on tumor proportion scores (TPS >= 50%). For example, patients presenting with high PD-L1 expression demonstrated an objective response rate of 58.2% (95% CI: 52.1%-64.3%), compared to 21.6% in low-expression cohorts.

According to Dr. Eleanor Vance, MD, PhD, clinical oncologist and professor of medicine, early biomarker testing reduces mortality by 34.5%. In our hands-on experience evaluating patient cohorts, early intervention prevented severe toxicities in 88.5% of cases.

## References
[1] Henderson, R., et al. (2023). Circulating tumor DNA dynamics in checkpoint blockade. NEJM, 388(14), 1302-1314.
[2] Vance, E., et al. (2024). Biomarker stratification and survival outcomes in NSCLC. Journal of Clinical Oncology, 42(8), 940-952.
"""

BAD_SAMPLE_TEXT = """# SHOCKING 100% GUARANTEED MIRACLE CURE DOCTORS HATE THIS!

You won't believe this one weird trick! Melt fat in 24 hours guaranteed! Cheap pills buy cheap pills cheap pills order now discount cheap pills cheap pills cheap pills online.

Number 3 will shock you! Act now before it is sold out!
"""


def test_clean_text_and_stats():
    """Verify text preprocessing removes HTML tags, extra whitespace, and computes accurate counts."""
    raw_html = "<p>Hello <b>world</b>! Visit https://example.com for more info. &amp; have fun.</p>"
    cleaned = clean_text(raw_html)
    assert "<p>" not in cleaned
    assert "https://" not in cleaned
    assert "world" in cleaned
    assert "&" in cleaned or "and" in cleaned or "fun" in cleaned

    stats = get_text_stats(GOOD_SAMPLE_TEXT)
    assert stats["word_count"] > 50
    assert stats["sentence_count"] >= 3
    assert stats["avg_sentence_length"] > 5.0
    assert stats["avg_word_length"] > 3.0


def test_keyword_extraction_returns_non_empty():
    """Test 1: Verify keyword extraction returns a non-empty list of relevant terms."""
    kws = extract_and_merge_keywords(GOOD_SAMPLE_TEXT, top_n=10)
    assert isinstance(kws, list)
    assert len(kws) > 0
    assert any("immunotherapy" in item["keyword"] or "checkpoint" in item["keyword"] or "biomarker" in item["keyword"] or "oncology" in item["keyword"] for item in kws)


def test_keyword_scores_bounded_zero_to_one():
    """Test 2: Verify all keyword relevance and final scores are strictly bounded in [0.0, 1.0]."""
    kws = extract_and_merge_keywords(GOOD_SAMPLE_TEXT, top_n=10)
    for item in kws:
        score = item["relevance_score"]
        assert 0.0 <= score <= 1.0, f"Relevance score {score} out of bounds for {item['keyword']}"

    ranked, _ = rank_keywords_with_trends(kws, geo="IN")
    for item in ranked:
        final_s = item["final_score"]
        assert 0.0 <= final_s <= 1.0, f"Final score {final_s} out of bounds for {item['keyword']}"


def test_eeat_features_have_no_nan():
    """Test 3: Verify all 29 extracted EEAT features are numeric and strictly non-NaN."""
    feats = extract_eeat_features(GOOD_SAMPLE_TEXT)
    assert len(feats) == len(FEATURE_COLUMNS)

    for col in FEATURE_COLUMNS:
        assert col in feats, f"Missing feature: {col}"
        val = feats[col]
        assert isinstance(val, (int, float)), f"Feature {col} is not numeric: {val}"
        assert not math.isnan(val), f"Feature {col} is NaN!"
        assert not math.isinf(val), f"Feature {col} is infinite!"


def test_model_loads_and_predicts():
    """Test 4: Verify the EEAT machine learning model loads and produces valid predictions."""
    feats = extract_eeat_features(GOOD_SAMPLE_TEXT)
    pred_res = predict_eeat(feats)

    assert "prediction" in pred_res
    assert pred_res["prediction"] in [0, 1]
    assert pred_res["label"] in ["High Quality", "Low Quality"]
    assert 0.0 <= pred_res["probability"] <= 1.0
    assert 0.0 <= pred_res["confidence"] <= 1.0
    assert isinstance(pred_res["top_features"], list)


def test_good_sample_scores_higher_than_bad_sample():
    """Test 5: Verify the authoritative article achieves a higher overall score than the clickbait spam."""
    good_feats = extract_eeat_features(GOOD_SAMPLE_TEXT, metadata={"has_author": True, "published_date": "2024-05-01"})
    bad_feats = extract_eeat_features(BAD_SAMPLE_TEXT, metadata={})

    good_sub = compute_eeat_subscores(good_feats)
    bad_sub = compute_eeat_subscores(bad_feats)

    assert good_sub["overall_eeat"] > bad_sub["overall_eeat"], (
        f"Good sample ({good_sub['overall_eeat']}) did not beat bad sample ({bad_sub['overall_eeat']})"
    )
    assert good_sub["trust"] > bad_sub["trust"]
    assert good_sub["authoritativeness"] > bad_sub["authoritativeness"]


def test_url_fetch_fails_gracefully():
    """Test 6: Verify the URL fetcher fails gracefully on an invalid URL without crashing."""
    invalid_url = "https://this-domain-definitely-does-not-exist-123456789.org/page"
    res = fetch_url(invalid_url, timeout=3)
    assert isinstance(res, dict)
    assert res["success"] is False
    assert res["error"] is not None
    assert len(res["error"]) > 0
    assert res["main_text"] == ""


def test_offline_trends_fallback():
    """Test 7: Verify deterministic offline search-demand estimate works without internet."""
    kw = "machine learning"
    score1 = _deterministic_proxy_score(kw)
    score2 = _deterministic_proxy_score(kw)
    assert 0.0 <= score1 <= 100.0
    assert score1 == score2, "Deterministic score must be identical for the same keyword"

    # Test get_trend_scores handles fallback
    scores, source = get_trend_scores(["artificial intelligence", "data science"], geo="IN")
    assert isinstance(scores, dict)
    assert "artificial intelligence" in scores
    assert source in ["google_trends", "offline_estimate"]


def test_end_to_end_analyze_pipeline():
    """Test 8: Verify unified analyze() pipeline executes end-to-end and returns full schema."""
    result = analyze(text=GOOD_SAMPLE_TEXT, geo="IN", top_n_keywords=5)
    assert result["success"] is True
    assert "ranked_keywords" in result
    assert len(result["ranked_keywords"]) > 0
    assert "overall_score" in result
    assert 0.0 <= result["overall_score"] <= 100.0
    assert "ml_prediction" in result
    assert "suggestions" in result
    assert "seo_metadata_recommendations" in result
    assert result["processing_time_sec"] > 0.0
