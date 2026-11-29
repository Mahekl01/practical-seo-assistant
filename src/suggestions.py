"""Actionable SEO and EEAT suggestion generator for Practical SEO Assistant."""

import re
from typing import Any, Dict, List, Optional


def generate_suggestions(
    features: Dict[str, float],
    subscores: Dict[str, float],
    keywords: List[Dict[str, Any]],
    current_title: str = "",
    current_meta: str = "",
    text: str = "",
) -> List[Dict[str, Any]]:
    """Generate prioritized, actionable SEO and EEAT improvement suggestions.
    
    Args:
        features: Feature dict from eeat_features.extract_eeat_features().
        subscores: Subscores dict from eeat_features.compute_eeat_subscores().
        keywords: Ranked list from trends.rank_keywords_with_trends().
        current_title: Existing page title or empty string.
        current_meta: Existing meta description or empty string.
        text: Main content body.
        
    Returns:
        List of dicts: {"priority": "High"|"Medium"|"Low", "category": str, "issue": str, "suggestion": str}
    """
    suggestions: List[Dict[str, Any]] = []

    # 1. Readability suggestions
    asl = features.get("avg_sentence_length", 0.0)
    if asl > 22.0:
        suggestions.append({
            "priority": "High" if asl > 28.0 else "Medium",
            "category": "Readability",
            "issue": f"Average sentence length is {asl:.1f} words.",
            "suggestion": "Aim for an average sentence length under 20 words to enhance mobile reading and skimming.",
        })

    flesch = features.get("flesch_reading_ease", 50.0)
    if flesch < 45.0:
        suggestions.append({
            "priority": "Medium",
            "category": "Readability",
            "issue": f"Flesch Reading Ease is {flesch:.1f}/100 (difficult).",
            "suggestion": "Simplify complex sentence clauses and replace obscure jargon with accessible terminology.",
        })

    lsr = features.get("long_sentence_ratio", 0.0)
    if lsr > 0.20:
        suggestions.append({
            "priority": "Low",
            "category": "Readability",
            "issue": f"{lsr*100:.0f}% of sentences exceed 25 words.",
            "suggestion": "Split long compound sentences into two focused declarative sentences.",
        })

    # 2. Experience suggestions
    exp_count = features.get("first_person_experience_count", 0.0)
    if exp_count == 0:
        suggestions.append({
            "priority": "High",
            "category": "Experience",
            "issue": "Zero first-person experience signals detected.",
            "suggestion": "Add first-hand experience, observational findings, or test notes (e.g., 'in my experience', 'we tested').",
        })

    if features.get("has_examples", 0.0) == 0.0:
        suggestions.append({
            "priority": "Medium",
            "category": "Experience",
            "issue": "No concrete examples or case studies detected.",
            "suggestion": "Include illustrative examples or a mini case study ('for example', 'case study') to demonstrate practical application.",
        })

    # 3. Expertise suggestions
    wc = features.get("word_count", 0.0)
    if wc < 600.0:
        suggestions.append({
            "priority": "High",
            "category": "Expertise",
            "issue": f"Content length is only {wc:.0f} words.",
            "suggestion": "Comprehensive articles on competitive topics typically require 800 to 1,500+ words to cover the subject deeply.",
        })

    num_stats = features.get("number_stat_count", 0.0)
    if num_stats < 2.0:
        suggestions.append({
            "priority": "Medium",
            "category": "Expertise",
            "issue": "Sparse numerical data or statistical evidence.",
            "suggestion": "Incorporate empirical percentages, benchmarks, or measured metrics to demonstrate subject mastery.",
        })

    headings = features.get("heading_count", 0.0)
    if headings < 3.0:
        suggestions.append({
            "priority": "Medium",
            "category": "Expertise",
            "issue": f"Only {headings:.0f} headings found.",
            "suggestion": "Use H2 and H3 subheadings to establish an organized thematic hierarchy and capture featured snippets.",
        })

    # 4. Authoritativeness suggestions
    citations = features.get("citation_count", 0.0)
    if citations < 2.0:
        suggestions.append({
            "priority": "High",
            "category": "Authoritativeness",
            "issue": f"Only {citations:.0f} source citations or authoritative references found.",
            "suggestion": "Add 2 to 3 citations from authoritative sources (peer-reviewed studies, official guidelines, or recognized industry reports).",
        })

    if features.get("has_references_section", 0.0) == 0.0 and wc > 400.0:
        suggestions.append({
            "priority": "Medium",
            "category": "Authoritativeness",
            "issue": "Missing bibliography or formal references section.",
            "suggestion": "Include a dedicated 'References' or 'Sources Cited' section at the end of the document.",
        })

    if features.get("has_credentials_keyword", 0.0) == 0.0:
        suggestions.append({
            "priority": "Medium",
            "category": "Authoritativeness",
            "issue": "No author qualifications or domain credentials found.",
            "suggestion": "State relevant qualifications, certifications, degrees, or years of field experience (e.g., 'PhD', 'Certified Specialist').",
        })

    # 5. Trust & Transparency suggestions
    if features.get("has_author", 0.0) == 0.0:
        suggestions.append({
            "priority": "High",
            "category": "Trust",
            "issue": "No author byline identified.",
            "suggestion": "Add a clear author byline to provide accountability and reassure readers of human expertise.",
        })
    elif features.get("has_author_bio", 0.0) == 0.0:
        suggestions.append({
            "priority": "Medium",
            "category": "Trust",
            "issue": "No author biography detected.",
            "suggestion": "Add a short author bio box describing background, role, and editorial expertise.",
        })

    if features.get("https_flag", 1.0) == 0.0:
        suggestions.append({
            "priority": "High",
            "category": "Trust",
            "issue": "Webpage served over unencrypted HTTP.",
            "suggestion": "Enable SSL/TLS certificate to serve page via HTTPS.",
        })

    stuffing = features.get("keyword_stuffing_score", 0.0)
    if stuffing > 4.5:
        suggestions.append({
            "priority": "High",
            "category": "Trust",
            "issue": f"High single-word repetition ({stuffing:.1f}% frequency).",
            "suggestion": "Reduce repetitive keyword usage below 3.5% using synonyms to avoid search engine spam penalties.",
        })

    cb = features.get("clickbait_phrase_count", 0.0)
    if cb > 0.0:
        suggestions.append({
            "priority": "High",
            "category": "Trust",
            "issue": f"{cb:.0f} clickbait or hyperbolic phrases detected.",
            "suggestion": "Replace sensationalized phrases (e.g. 'shocking', '100% guaranteed') with objective, factual claims.",
        })

    if features.get("all_caps_ratio", 0.0) > 0.03:
        suggestions.append({
            "priority": "Medium",
            "category": "Trust",
            "issue": "Frequent capitalized words detected.",
            "suggestion": "Avoid ALL-CAPS styling for emphasis; use bold formatting or italics instead.",
        })

    # 6. Freshness suggestions
    days_upd = min(features.get("days_since_updated", 9999.0), features.get("days_since_published", 9999.0))
    if days_upd > 365.0 and days_upd < 9999.0:
        suggestions.append({
            "priority": "High" if days_upd > 730 else "Medium",
            "category": "Freshness",
            "issue": f"Content was published/updated {int(days_upd)} days ago.",
            "suggestion": "Review facts, update outdated statistics, and add a recent 'Last Updated' date.",
        })
    elif features.get("has_date", 0.0) == 0.0:
        suggestions.append({
            "priority": "Medium",
            "category": "Freshness",
            "issue": "No publish or last-modified date found.",
            "suggestion": "Add schema.org datePublished and dateModified metadata to confirm freshness to web crawlers.",
        })

    # 7. Keyword alignment suggestions
    if keywords:
        top_kw = keywords[0]["keyword"]
        # Check title
        if current_title and top_kw.lower() not in current_title.lower():
            suggestions.append({
                "priority": "High",
                "category": "Keywords",
                "issue": f"Top target keyword '{top_kw}' is missing from the title.",
                "suggestion": f"Incorporate '{top_kw}' naturally near the beginning of your page title.",
            })

        # Check first paragraph (approx first 150 words)
        first_p = " ".join(text.split()[:150]).lower()
        if top_kw.lower() not in first_p:
            suggestions.append({
                "priority": "Medium",
                "category": "Keywords",
                "issue": f"Primary keyword '{top_kw}' is absent from the introduction.",
                "suggestion": f"Mention '{top_kw}' in the first 100-150 words to immediately confirm topical relevance.",
            })

    # Priority sorting: High -> Medium -> Low
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    suggestions.sort(key=lambda s: priority_order.get(s["priority"], 3))

    return suggestions


def generate_seo_metadata(
    current_title: str,
    current_meta: str,
    top_keywords: List[Dict[str, Any]],
    text: str = "",
) -> Dict[str, str]:
    """Generate recommended title tag and meta description adhering to SEO length bounds.
    
    Args:
        current_title: Existing title.
        current_meta: Existing meta description.
        top_keywords: Ranked keywords list.
        text: Page body text.
        
    Returns:
        Dict with 'suggested_title' and 'suggested_meta_description'.
    """
    kw1 = top_keywords[0]["keyword"].title() if len(top_keywords) > 0 else "Content Optimization"
    kw2 = top_keywords[1]["keyword"].title() if len(top_keywords) > 1 else "Actionable SEO"

    # Title recommendation (target 50 - 60 chars)
    suggested_title = f"{kw1}: Expert Guide & Best Practices | {kw2}"
    if len(suggested_title) > 60:
        suggested_title = f"{kw1}: Comprehensive Guide & Tips"
    if len(suggested_title) > 60:
        suggested_title = f"{kw1} - Full Overview"

    # Meta description recommendation (target 140 - 155 chars)
    base_meta = (
        f"Discover actionable insights on {kw1.lower()} and {kw2.lower()}. "
        "Learn proven techniques, benchmarks, and strategies to improve performance and visibility."
    )
    if len(base_meta) > 155:
        base_meta = f"Master {kw1.lower()} with step-by-step guidance, real-world examples, and expert optimization tips."

    return {
        "current_title": current_title or "(None)",
        "suggested_title": suggested_title,
        "current_meta_description": current_meta or "(None)",
        "suggested_meta_description": base_meta,
    }
