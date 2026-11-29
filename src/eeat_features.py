"""EEAT Feature Extraction and Grading Engine for Practical SEO Assistant."""

import datetime
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Lazy spacy pipeline loader
_SPACY_NLP = None


def get_spacy_nlp():
    """Lazily load en_core_web_sm or return None if unavailable."""
    global _SPACY_NLP
    if _SPACY_NLP is None:
        try:
            import spacy
            _SPACY_NLP = spacy.load("en_core_web_sm")
        except Exception:
            _SPACY_NLP = False
    return _SPACY_NLP


# Regex patterns for linguistic & trust signals
EXPERIENCE_PATTERNS = [
    r"\bi tested\b",
    r"\bin my experience\b",
    r"\bwe found\b",
    r"\bi have used\b",
    r"\bin our tests\b",
    r"\bour team tested\b",
    r"\bi noticed\b",
    r"\bi tried\b",
    r"\bin my hands-on\b",
    r"\bwe evaluated\b",
]

EXAMPLE_PATTERNS = [
    r"\bfor example\b",
    r"\bfor instance\b",
    r"\bcase study\b",
    r"\be\.g\.\b",
    r"\bsuch as\b",
    r"\bas an example\b",
]

CITATION_PATTERNS = [
    r"\[\d+\]",                       # Academic bracket references [1], [23]
    r"\baccording to\b",
    r"\bclinical trials?\b",
    r"\bpublished in\b",
    r"\bresearchers? found\b",
    r"\ba study by\b",
    r"\bpeer-reviewed\b",
    r"\bdata shows?\b",
    r"\bcited by\b",
]

CREDENTIALS_PATTERNS = [
    r"\b(dr\.|doctor)\b",
    r"\bph\.?d\b",
    r"\bm\.?d\b",
    r"\bmba\b",
    r"\bprofessor\b",
    r"\bprof\.\b",
    r"\bcertified\b",
    r"\byears of experience\b",
    r"\bspecialist\b",
    r"\blicensed\b",
]

CLICKBAIT_PATTERNS = [
    r"\byou won't believe\b",
    r"\b100% guaranteed\b",
    r"\bshocking\b",
    r"\bsecret trick\b",
    r"\bmiracle cure\b",
    r"\bmake money fast\b",
    r"\bdoctors hate this\b",
    r"\bmind-blowing\b",
    r"\bnumber \d+ will shock you\b",
    r"\bunbelievable results?\b",
]

FEATURE_COLUMNS = [
    "flesch_reading_ease",
    "flesch_kincaid_grade",
    "avg_sentence_length",
    "avg_word_length",
    "long_sentence_ratio",
    "word_count",
    "unique_word_ratio",
    "paragraph_count",
    "heading_count",
    "list_count",
    "named_entity_count",
    "technical_term_ratio",
    "number_stat_count",
    "citation_count",
    "external_link_count",
    "has_references_section",
    "https_flag",
    "has_author",
    "has_author_bio",
    "has_credentials_keyword",
    "first_person_experience_count",
    "has_examples",
    "days_since_published",
    "days_since_updated",
    "has_date",
    "exclamation_ratio",
    "all_caps_ratio",
    "clickbait_phrase_count",
    "keyword_stuffing_score",
]


def _parse_date_days(date_str: Optional[str]) -> float:
    """Parse date string and return elapsed days from reference date (today). Defaults to 9999.0."""
    if not date_str or not isinstance(date_str, str):
        return 9999.0
    now = datetime.datetime.now()
    formats = [
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d",
        "%B %d, %Y",
        "%b %d, %Y",
        "%d %B %Y",
    ]
    cleaned = date_str.strip()
    for fmt in formats:
        try:
            dt = datetime.datetime.strptime(cleaned[:19], fmt)
            diff = (now - dt).total_seconds() / 86400.0
            return max(0.0, round(diff, 1))
        except Exception:
            pass

    # Try regex match for YYYY-MM-DD
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", cleaned)
    if match:
        try:
            y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
            dt = datetime.datetime(y, m, d)
            diff = (now - dt).total_seconds() / 86400.0
            return max(0.0, round(diff, 1))
        except Exception:
            pass

    return 9999.0


def extract_eeat_features(
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Extract a complete, all-numeric, non-NaN feature vector for EEAT evaluation.
    
    Args:
        text: Main body text of the content.
        metadata: Optional dictionary with HTML metadata (author, dates, links, headings).
        
    Returns:
        Dictionary mapping feature names to float values.
    """
    if metadata is None:
        metadata = {}

    t_clean = text.strip() if text else ""
    words = re.findall(r"\b[a-zA-Z0-9_-]+\b", t_clean)
    word_count = float(len(words))
    sentences = [s.strip() for s in re.split(r"[.!?]+", t_clean) if len(s.strip()) > 0]
    sentence_count = float(max(1, len(sentences))) if word_count > 0 else 1.0

    # 1. Readability features
    flesch_reading_ease = 50.0
    flesch_kincaid_grade = 8.0
    try:
        import textstat
        if word_count >= 10:
            flesch_reading_ease = float(textstat.flesch_reading_ease(t_clean))
            flesch_kincaid_grade = float(textstat.flesch_kincaid_grade(t_clean))
    except Exception as e:
        logger.debug(f"textstat calculation: {e}")

    # Clip reading ease to reasonable range [-20, 120]
    flesch_reading_ease = float(max(-20.0, min(120.0, flesch_reading_ease)))
    flesch_kincaid_grade = float(max(0.0, min(30.0, flesch_kincaid_grade)))

    avg_sentence_length = round(word_count / sentence_count, 2) if word_count > 0 else 0.0
    total_char_len = sum(len(w) for w in words)
    avg_word_length = round(total_char_len / word_count, 2) if word_count > 0 else 0.0

    long_sentences = sum(1 for s in sentences if len(re.findall(r"\b\w+\b", s)) > 25)
    long_sentence_ratio = round(long_sentences / sentence_count, 4) if sentence_count > 0 else 0.0

    # 2. Content depth features
    unique_words = set(w.lower() for w in words)
    unique_word_ratio = round(len(unique_words) / word_count, 4) if word_count > 0 else 0.0

    raw_paragraphs = [p for p in t_clean.split("\n\n") if len(p.strip()) > 15]
    paragraph_count = float(max(1, len(raw_paragraphs))) if word_count > 0 else 0.0

    meta_headings = metadata.get("heading_counts", {})
    if isinstance(meta_headings, dict) and "total" in meta_headings and meta_headings["total"] > 0:
        heading_count = float(meta_headings["total"])
    else:
        # Regex heading detection (markdown # or short capitalized title lines)
        md_headings = len(re.findall(r"^(?:#{1,6}\s+.+|[A-Z0-9\s:]{4,50})$", t_clean, flags=re.MULTILINE))
        heading_count = float(md_headings)

    # Lists count
    html_lists = metadata.get("list_count")
    if html_lists is not None:
        list_count = float(html_lists)
    else:
        list_items = len(re.findall(r"^\s*[-*•\d\.]+\s+.+", t_clean, flags=re.MULTILINE))
        list_count = float(list_items)

    # 3. Expertise features
    nlp = get_spacy_nlp()
    if nlp and word_count > 0:
        try:
            # Process up to 50,000 characters to prevent memory blowout
            doc = nlp(t_clean[:50000])
            named_entity_count = float(len(doc.ents))
        except Exception:
            named_entity_count = float(len(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", t_clean)))
    else:
        # Fallback capitalized entities
        named_entity_count = float(len(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", t_clean)))

    long_technical_words = [w for w in words if len(w) > 8]
    technical_term_ratio = round(len(long_technical_words) / word_count, 4) if word_count > 0 else 0.0

    # Numbers, stats, percentages
    num_matches = len(re.findall(r"\b\d+(?:\.\d+)?%?|\b\d+/\d+\b", t_clean))
    number_stat_count = float(num_matches)

    # 4. Authoritativeness / Trust features
    text_lower = t_clean.lower()
    citation_hits = 0
    for pat in CITATION_PATTERNS:
        citation_hits += len(re.findall(pat, text_lower))
    # Links in text or html
    external_links = metadata.get("outbound_link_count")
    if external_links is not None:
        external_link_count = float(external_links)
    else:
        found_urls = re.findall(r"https?://\S+", t_clean)
        external_link_count = float(len(found_urls))

    citation_count = float(citation_hits + int(external_link_count))

    has_ref_section = (
        bool(re.search(r"\b(references|bibliography|sources|works cited)\b", text_lower))
        or "references" in metadata.get("html", "").lower()
    )
    has_references_section = 1.0 if has_ref_section else 0.0

    url = metadata.get("url", "")
    if url:
        https_flag = 1.0 if url.lower().startswith("https://") else 0.0
    else:
        https_flag = 1.0  # Sensible default for direct text

    # 5. Author Credibility features
    meta_author = metadata.get("author")
    has_author = 1.0 if (meta_author and len(str(meta_author).strip()) > 0) else 0.0
    if not has_author:
        # Check text bylines
        if re.search(r"\b(by\s+[A-Z][a-z]+(\s+[A-Z][a-z]+)+|written by\b)", t_clean, flags=re.I):
            has_author = 1.0

    has_author_bio = 0.0
    if has_author > 0:
        if re.search(r"\b(about the author|author bio|contributor bio|is a .* with .* years)\b", text_lower):
            has_author_bio = 1.0

    has_cred_kw = any(re.search(pat, text_lower) for pat in CREDENTIALS_PATTERNS)
    has_credentials_keyword = 1.0 if has_cred_kw else 0.0

    # 6. Experience features
    first_person_hits = 0
    for pat in EXPERIENCE_PATTERNS:
        first_person_hits += len(re.findall(pat, text_lower))
    first_person_experience_count = float(first_person_hits)

    has_eg = any(re.search(pat, text_lower) for pat in EXAMPLE_PATTERNS)
    has_examples = 1.0 if has_eg else 0.0

    # 7. Freshness features
    pub_date = metadata.get("published_date")
    mod_date = metadata.get("modified_date")
    days_pub = _parse_date_days(pub_date)
    days_upd = _parse_date_days(mod_date)

    if days_upd < 9999.0 and days_pub == 9999.0:
        days_pub = days_upd

    has_date = 1.0 if (days_pub < 9999.0 or days_upd < 9999.0) else 0.0

    # 8. Trust Risks features
    exclamations = t_clean.count("!")
    exclamation_ratio = round(exclamations / sentence_count, 4) if sentence_count > 0 else 0.0

    caps_words = [w for w in words if w.isupper() and len(w) > 2 and w not in {"SEO", "URL", "HTML", "CSS", "API", "EEAT", "NLP", "BERT", "JSON", "NASA", "BBC"}]
    all_caps_ratio = round(len(caps_words) / word_count, 4) if word_count > 0 else 0.0

    cb_hits = 0
    for pat in CLICKBAIT_PATTERNS:
        cb_hits += len(re.findall(pat, text_lower))
    clickbait_phrase_count = float(cb_hits)

    # Keyword stuffing score: percentage of most frequent non-stopword
    stop_words = {
        "the", "and", "is", "in", "it", "to", "of", "for", "with", "on", "that",
        "this", "are", "from", "at", "as", "by", "an", "be", "was", "which",
        "or", "you", "we", "can", "have", "has", "not", "but", "all", "they", "our"
    }
    meaningful_words = [w.lower() for w in words if w.lower() not in stop_words and len(w) > 2]
    if meaningful_words and word_count > 0:
        from collections import Counter
        most_common_cnt = Counter(meaningful_words).most_common(1)[0][1]
        keyword_stuffing_score = round((most_common_cnt / word_count) * 100.0, 2)
    else:
        keyword_stuffing_score = 0.0

    # Assemble feature dictionary
    features: Dict[str, float] = {
        "flesch_reading_ease": flesch_reading_ease,
        "flesch_kincaid_grade": flesch_kincaid_grade,
        "avg_sentence_length": avg_sentence_length,
        "avg_word_length": avg_word_length,
        "long_sentence_ratio": long_sentence_ratio,
        "word_count": word_count,
        "unique_word_ratio": unique_word_ratio,
        "paragraph_count": paragraph_count,
        "heading_count": heading_count,
        "list_count": list_count,
        "named_entity_count": named_entity_count,
        "technical_term_ratio": technical_term_ratio,
        "number_stat_count": number_stat_count,
        "citation_count": citation_count,
        "external_link_count": external_link_count,
        "has_references_section": has_references_section,
        "https_flag": https_flag,
        "has_author": has_author,
        "has_author_bio": has_author_bio,
        "has_credentials_keyword": has_credentials_keyword,
        "first_person_experience_count": first_person_experience_count,
        "has_examples": has_examples,
        "days_since_published": days_pub,
        "days_since_updated": days_upd,
        "has_date": has_date,
        "exclamation_ratio": exclamation_ratio,
        "all_caps_ratio": all_caps_ratio,
        "clickbait_phrase_count": clickbait_phrase_count,
        "keyword_stuffing_score": keyword_stuffing_score,
    }

    # Verify no NaN values
    for k, v in features.items():
        if v is None or (isinstance(v, float) and v != v):
            features[k] = 0.0

    return features


def compute_eeat_subscores(features: Dict[str, float]) -> Dict[str, float]:
    """Compute transparent 0-100 scores for Experience, Expertise, Authoritativeness, and Trust.
    
    Returns:
        Dict with 'experience', 'expertise', 'authoritativeness', 'trust', and 'overall_eeat'.
    """
    # 1. Experience score (0 - 100)
    exp_first_person = min(50.0, features["first_person_experience_count"] * 12.5)
    exp_examples = 25.0 if features["has_examples"] > 0 else 0.0
    exp_depth = min(25.0, (features["word_count"] / 1000.0) * 25.0)
    experience_score = min(100.0, exp_first_person + exp_examples + exp_depth)

    # 2. Expertise score (0 - 100)
    ner_pts = min(30.0, (features["named_entity_count"] / 15.0) * 30.0)
    tech_pts = min(25.0, (features["technical_term_ratio"] / 0.15) * 25.0)
    stat_pts = min(25.0, (features["number_stat_count"] / 8.0) * 25.0)
    structure_pts = min(20.0, (features["heading_count"] / 4.0) * 20.0)
    expertise_score = min(100.0, ner_pts + tech_pts + stat_pts + structure_pts)

    # 3. Authoritativeness score (0 - 100)
    citation_pts = min(40.0, (features["citation_count"] / 4.0) * 40.0)
    ref_section_pts = 20.0 if features["has_references_section"] > 0 else 0.0
    cred_pts = 20.0 if features["has_credentials_keyword"] > 0 else 0.0
    ext_link_pts = min(20.0, (features["external_link_count"] / 3.0) * 20.0)
    authoritativeness_score = min(100.0, citation_pts + ref_section_pts + cred_pts + ext_link_pts)

    # 4. Trust score (0 - 100)
    author_pts = 20.0 if features["has_author"] > 0 else 0.0
    bio_pts = 10.0 if features["has_author_bio"] > 0 else 0.0
    https_pts = 15.0 if features["https_flag"] > 0 else 0.0
    
    # Freshness
    min_days = min(features["days_since_published"], features["days_since_updated"])
    if min_days <= 365:
        fresh_pts = 20.0
    elif min_days <= 730:
        fresh_pts = 15.0
    elif min_days <= 1460:
        fresh_pts = 8.0
    elif features["has_date"] > 0:
        fresh_pts = 5.0
    else:
        fresh_pts = 0.0

    # Readability baseline (optimal: 45 - 75)
    flesch = features["flesch_reading_ease"]
    if 45 <= flesch <= 80:
        readability_pts = 20.0
    elif 30 <= flesch < 45 or 80 < flesch <= 90:
        readability_pts = 12.0
    else:
        readability_pts = 5.0

    # Unique vocabulary
    vocab_pts = min(15.0, (features["unique_word_ratio"] / 0.5) * 15.0)

    trust_base = author_pts + bio_pts + https_pts + fresh_pts + readability_pts + vocab_pts

    # Penalties for spam/trust risks
    penalty = 0.0
    if features["clickbait_phrase_count"] > 0:
        penalty += min(35.0, features["clickbait_phrase_count"] * 15.0)
    if features["exclamation_ratio"] > 0.3:
        penalty += 15.0
    if features["all_caps_ratio"] > 0.04:
        penalty += 15.0
    if features["keyword_stuffing_score"] > 4.5:
        penalty += min(25.0, (features["keyword_stuffing_score"] - 4.5) * 8.0)

    trust_score = max(5.0, min(100.0, trust_base - penalty))

    # Overall EEAT weighted composite
    overall_eeat = (
        (0.20 * experience_score)
        + (0.30 * expertise_score)
        + (0.25 * authoritativeness_score)
        + (0.25 * trust_score)
    )

    return {
        "experience": round(experience_score, 1),
        "expertise": round(expertise_score, 1),
        "authoritativeness": round(authoritativeness_score, 1),
        "trust": round(trust_score, 1),
        "overall_eeat": round(overall_eeat, 1),
    }
