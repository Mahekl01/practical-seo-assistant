"""Text preprocessing utilities for Practical SEO Assistant."""

import re
import html
from typing import Dict, Any


def clean_text(text: str, keep_sentences: bool = True) -> str:
    """Clean text by removing HTML tags, URLs, weird artifacts and excess whitespace.
    
    Args:
        text: Raw input string.
        keep_sentences: If True, preserves punctuation essential for sentence segmentation.
    
    Returns:
        Cleaned text string.
    """
    if not text or not isinstance(text, str):
        return ""

    # Decode HTML entities
    cleaned = html.unescape(text)

    # Remove script and style elements content if any remained
    cleaned = re.sub(r"<(script|style).*?>.*?</\1>", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)

    # Remove HTML tags
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)

    # Remove URLs
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)

    # Remove emails
    cleaned = re.sub(r"\S+@\S+", " ", cleaned)

    if not keep_sentences:
        # Strip all punctuation except alphanumeric and space
        cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    else:
        # Normalize strange unicode dashes and quotes
        cleaned = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2015]", "-", cleaned)
        cleaned = re.sub(r"[\u2018\u2019]", "'", cleaned)
        cleaned = re.sub(r"[\u201c\u201d]", '"', cleaned)
        cleaned = re.sub(r"[\u2026]", "...", cleaned)
        # Keep letters, numbers, punctuation, whitespace
        cleaned = re.sub(r"[^\w\s\.\,\!\?\:\;\-\'\"]+", " ", cleaned)

    # Collapse multiple whitespaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def get_word_count(text: str) -> int:
    """Return total number of words in text."""
    if not text:
        return 0
    words = re.findall(r"\b\w+\b", text)
    return len(words)


def get_sentence_count(text: str) -> int:
    """Return count of sentences based on terminal punctuation."""
    if not text:
        return 0
    # Split by standard sentence terminators
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 0]
    return max(1, len(sentences)) if get_word_count(text) > 0 else 0


def get_avg_sentence_length(text: str) -> float:
    """Return average words per sentence."""
    wc = get_word_count(text)
    sc = get_sentence_count(text)
    if sc == 0:
        return 0.0
    return round(wc / sc, 2)


def get_avg_word_length(text: str) -> float:
    """Return average character length per word."""
    words = re.findall(r"\b\w+\b", text)
    if not words:
        return 0.0
    total_chars = sum(len(w) for w in words)
    return round(total_chars / len(words), 2)


def get_text_stats(text: str) -> Dict[str, Any]:
    """Compute summary statistics for the given text.
    
    Returns:
        Dict with word_count, sentence_count, avg_sentence_length,
        avg_word_length, and character_count.
    """
    cleaned = clean_text(text)
    wc = get_word_count(cleaned)
    sc = get_sentence_count(cleaned)
    asl = get_avg_sentence_length(cleaned)
    awl = get_avg_word_length(cleaned)
    char_count = len(cleaned)

    return {
        "word_count": wc,
        "sentence_count": sc,
        "avg_sentence_length": asl,
        "avg_word_length": awl,
        "character_count": char_count,
        "cleaned_text": cleaned
    }
