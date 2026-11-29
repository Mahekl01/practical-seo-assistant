"""Keyword extraction engine combining KeyBERT and YAKE with score fusion."""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Global model cache for KeyBERT
_KEYBERT_MODEL = None


def get_keybert_model():
    """Retrieve or lazily initialize the singleton KeyBERT model."""
    global _KEYBERT_MODEL
    if _KEYBERT_MODEL is None:
        try:
            from keybert import KeyBERT
            logger.info("Initializing KeyBERT model with all-MiniLM-L6-v2...")
            _KEYBERT_MODEL = KeyBERT("all-MiniLM-L6-v2")
        except Exception as e:
            logger.warning(f"Could not load KeyBERT with all-MiniLM-L6-v2: {e}")
            _KEYBERT_MODEL = False
    return _KEYBERT_MODEL


def _min_max_normalize(items: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
    """Min-max normalize scores of a list of (keyword, score) tuples to [0.0, 1.0]."""
    if not items:
        return []
    scores = [s for _, s in items]
    min_s, max_s = min(scores), max(scores)
    if max_s - min_s == 0:
        return [(kw, 1.0) for kw, _ in items]
    return [(kw, (s - min_s) / (max_s - min_s)) for kw, s in items]


def extract_keybert(text: str, top_n: int = 15) -> List[Tuple[str, float]]:
    """Extract top keywords using KeyBERT with MMR diversity.
    
    Args:
        text: Input text content.
        top_n: Number of keywords to extract.
        
    Returns:
        List of (keyword, score) tuples.
    """
    if not text or len(text.strip().split()) < 3:
        return []

    model = get_keybert_model()
    if model:
        try:
            keywords = model.extract_keywords(
                text,
                keyphrase_ngram_range=(1, 3),
                stop_words="english",
                use_mmr=True,
                diversity=0.5,
                top_n=top_n,
            )
            return [(kw.lower().strip(), float(score)) for kw, score in keywords if kw.strip()]
        except Exception as e:
            logger.error(f"KeyBERT extraction failed: {e}")

    # Fallback frequency/n-gram extraction if KeyBERT is unavailable
    return _fallback_extract_keywords(text, top_n=top_n)


def extract_yake(text: str, top_n: int = 15) -> List[Tuple[str, float]]:
    """Extract top keywords using YAKE, normalizing scores to higher-is-better.
    
    Args:
        text: Input text content.
        top_n: Number of keywords to extract.
        
    Returns:
        List of (keyword, normalized_score) tuples where higher is better.
    """
    if not text or len(text.strip().split()) < 3:
        return []

    try:
        import yake

        custom_kw_extractor = yake.KeywordExtractor(
            lan="en",
            n=3,
            dedupLim=0.9,
            dedupFunc="seqm",
            windowsSize=1,
            top=top_n,
            features=None,
        )
        raw_keywords = custom_kw_extractor.extract_keywords(text)
        # In YAKE, lower is better. Convert to higher-is-better via 1 / (1 + raw_score)
        normalized = []
        for kw, raw_score in raw_keywords:
            kw_clean = kw.lower().strip()
            if kw_clean:
                score = 1.0 / (1.0 + float(raw_score))
                normalized.append((kw_clean, score))
        return normalized
    except Exception as e:
        logger.error(f"YAKE extraction failed: {e}")
        return _fallback_extract_keywords(text, top_n=top_n)


def _fallback_extract_keywords(text: str, top_n: int = 15) -> List[Tuple[str, float]]:
    """Simple frequency-based n-gram extractor used as fallback."""
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    stop_words = {
        "the", "and", "is", "in", "it", "to", "of", "for", "with", "on", "that",
        "this", "are", "from", "at", "as", "by", "an", "be", "was", "which",
        "or", "you", "we", "can", "have", "has", "not", "but", "all", "they"
    }
    filtered = [w for w in words if w not in stop_words]
    freq: Dict[str, int] = {}
    for w in filtered:
        freq[w] = freq.get(w, 0) + 1

    # Add 2-grams
    for i in range(len(filtered) - 1):
        bg = f"{filtered[i]} {filtered[i+1]}"
        freq[bg] = freq.get(bg, 0) + 2

    if not freq:
        return []

    sorted_kw = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
    max_count = max(c for _, c in sorted_kw) if sorted_kw else 1
    return [(kw, round(count / max_count, 4)) for kw, count in sorted_kw]


def _is_near_duplicate(candidate: str, existing_list: List[str]) -> bool:
    """Check if candidate is a substring or identical to an existing keyword."""
    cand = candidate.strip().lower()
    for existing in existing_list:
        ext = existing.strip().lower()
        if cand == ext:
            return True
        # If one is a complete subphrase of another and shares substantial length
        if (cand in ext or ext in cand) and (len(cand) >= 4 and len(ext) >= 4):
            return True
    return False


def merge_keywords(
    keybert_kw: List[Tuple[str, float]],
    yake_kw: List[Tuple[str, float]],
    top_n: int = 15,
) -> List[Dict[str, Any]]:
    """Combine KeyBERT and YAKE results with normalization, deduplication, and intersection boost.
    
    Formula:
        final_score = 0.6 * norm_keybert + 0.4 * norm_yake
        If found by BOTH: boost by +15% (min capped at 1.0)
    
    Args:
        keybert_kw: List of (keyword, score) from KeyBERT.
        yake_kw: List of (keyword, score) from YAKE.
        top_n: Maximum number of merged keywords to return.
        
    Returns:
        List of dicts sorted by relevance_score.
    """
    norm_kb = dict(_min_max_normalize(keybert_kw))
    norm_yk = dict(_min_max_normalize(yake_kw))

    all_keys = set(norm_kb.keys()).union(set(norm_yk.keys()))
    candidates = []

    for kw in all_keys:
        in_kb = kw in norm_kb
        in_yk = kw in norm_yk

        s_kb = norm_kb.get(kw, 0.0)
        s_yk = norm_yk.get(kw, 0.0)

        if in_kb and in_yk:
            method = "Both"
            score = (0.6 * s_kb) + (0.4 * s_yk)
            # Boost keywords discovered by both engines by 15%
            score = min(1.0, score * 1.15)
        elif in_kb:
            method = "KeyBERT"
            score = 0.6 * s_kb
        else:
            method = "YAKE"
            score = 0.4 * s_yk

        candidates.append({
            "keyword": kw,
            "relevance_score": round(score, 4),
            "keybert_score": round(s_kb, 4) if in_kb else None,
            "yake_score": round(s_yk, 4) if in_yk else None,
            "method": method,
        })

    # Sort descending by relevance
    candidates.sort(key=lambda x: x["relevance_score"], reverse=True)

    # Near-duplicate suppression
    deduped: List[Dict[str, Any]] = []
    seen_phrases: List[str] = []

    for item in candidates:
        kw = item["keyword"]
        if not _is_near_duplicate(kw, seen_phrases):
            seen_phrases.append(kw)
            deduped.append(item)
        if len(deduped) >= top_n:
            break

    return deduped


def extract_and_merge_keywords(text: str, top_n: int = 15) -> List[Dict[str, Any]]:
    """End-to-end extraction and merging of keywords for text."""
    kb_res = extract_keybert(text, top_n=top_n)
    yk_res = extract_yake(text, top_n=top_n)
    return merge_keywords(kb_res, yk_res, top_n=top_n)
