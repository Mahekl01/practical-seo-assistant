"""Web page fetcher and HTML metadata extractor for Practical SEO Assistant."""

import json
import logging
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Fallback import for trafilatura
try:
    import trafilatura
except ImportError:
    trafilatura = None

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 PracticalSEOAssistant/1.0"
)


def _extract_author(soup: BeautifulSoup) -> Optional[str]:
    """Extract author using meta tags, JSON-LD, rel=author, or byline classes."""
    # 1. Meta tags
    meta_author = (
        soup.find("meta", attrs={"name": re.compile(r"^author$", re.I)})
        or soup.find("meta", attrs={"property": re.compile(r"^(article:author|og:author)$", re.I)})
    )
    if meta_author and meta_author.get("content"):
        return meta_author["content"].strip()

    # 2. rel="author" link/anchor
    rel_author = soup.find(attrs={"rel": re.compile(r"\bauthor\b", re.I)})
    if rel_author:
        text = rel_author.get_text().strip()
        if text:
            return text

    # 3. JSON-LD structured data
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            if not script.string:
                continue
            data = json.loads(script.string)
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                items = data.get("@graph", [data])
            else:
                items = []

            for item in items:
                if not isinstance(item, dict):
                    continue
                author_val = item.get("author")
                if isinstance(author_val, dict) and "name" in author_val:
                    return str(author_val["name"]).strip()
                elif isinstance(author_val, list) and len(author_val) > 0:
                    first = author_val[0]
                    if isinstance(first, dict) and "name" in first:
                        return str(first["name"]).strip()
                    elif isinstance(first, str):
                        return first.strip()
                elif isinstance(author_val, str) and author_val.strip():
                    return author_val.strip()
        except Exception:
            continue

    # 4. Common byline / author classes
    byline = soup.find(class_=re.compile(r"\b(author|byline|author-name|posted-by)\b", re.I))
    if byline:
        text = byline.get_text().strip()
        # Clean common prefixes like 'By '
        text = re.sub(r"^(by\s*:?|written\s+by\s*:?)\s*", "", text, flags=re.I).strip()
        if 2 < len(text) < 80:
            return text

    return None


def _extract_dates(soup: BeautifulSoup) -> Dict[str, Optional[str]]:
    """Extract publish and modified dates from metadata and tags."""
    pub_date = None
    mod_date = None

    # Meta article:published_time / article:modified_time
    meta_pub = (
        soup.find("meta", attrs={"property": re.compile(r"^article:published_time$", re.I)})
        or soup.find("meta", attrs={"name": re.compile(r"^(pubdate|publishdate|date|sailthru.date)$", re.I)})
    )
    if meta_pub and meta_pub.get("content"):
        pub_date = meta_pub["content"].strip()

    meta_mod = (
        soup.find("meta", attrs={"property": re.compile(r"^article:modified_time$", re.I)})
        or soup.find("meta", attrs={"name": re.compile(r"^(lastmod|modified|revised)$", re.I)})
    )
    if meta_mod and meta_mod.get("content"):
        mod_date = meta_mod["content"].strip()

    # JSON-LD
    if not pub_date or not mod_date:
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                if not script.string:
                    continue
                data = json.loads(script.string)
                items = data if isinstance(data, list) else data.get("@graph", [data])
                for item in items:
                    if isinstance(item, dict):
                        if not pub_date and "datePublished" in item:
                            pub_date = str(item["datePublished"]).strip()
                        if not mod_date and "dateModified" in item:
                            mod_date = str(item["dateModified"]).strip()
            except Exception:
                continue

    # <time> tags
    if not pub_date:
        time_tag = soup.find("time")
        if time_tag:
            pub_date = time_tag.get("datetime") or time_tag.get_text().strip()

    return {"published_date": pub_date, "modified_date": mod_date}


def _extract_headings(soup: BeautifulSoup) -> Dict[str, int]:
    """Count h1, h2, h3 headings."""
    h1_count = len(soup.find_all("h1"))
    h2_count = len(soup.find_all("h2"))
    h3_count = len(soup.find_all("h3"))
    return {
        "h1": h1_count,
        "h2": h2_count,
        "h3": h3_count,
        "total": h1_count + h2_count + h3_count,
    }


def _extract_outbound_links(soup: BeautifulSoup, base_url: str) -> List[str]:
    """Extract external domain URLs."""
    outbound = []
    try:
        base_domain = urlparse(base_url).netloc.lower()
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.startswith("http://") or href.startswith("https://"):
                link_domain = urlparse(href).netloc.lower()
                if link_domain and link_domain != base_domain and not link_domain.endswith("." + base_domain):
                    outbound.append(href)
    except Exception as e:
        logger.warning(f"Error extracting outbound links: {e}")
    return list(set(outbound))


def _extract_images_info(soup: BeautifulSoup) -> Dict[str, Any]:
    """Analyze image tags for alt attributes."""
    images = soup.find_all("img")
    total = len(images)
    with_alt = sum(1 for img in images if img.get("alt") and img["alt"].strip())
    alt_ratio = round(with_alt / total, 2) if total > 0 else 1.0
    return {
        "total": total,
        "with_alt": with_alt,
        "alt_ratio": alt_ratio,
        "has_images": total > 0,
        "all_have_alt": (with_alt == total) if total > 0 else True,
    }


def fetch_url(url: str, timeout: int = 10) -> Dict[str, Any]:
    """Download a webpage, parse metadata, and extract the main body text.
    
    Args:
        url: URL of the target page.
        timeout: Request timeout in seconds.
        
    Returns:
        Dictionary with extracted page details or error information. Never crashes.
    """
    result: Dict[str, Any] = {
        "success": False,
        "url": url,
        "error": None,
        "title": "",
        "meta_description": "",
        "author": None,
        "published_date": None,
        "modified_date": None,
        "outbound_links": [],
        "outbound_link_count": 0,
        "heading_counts": {"h1": 0, "h2": 0, "h3": 0, "total": 0},
        "images": {"total": 0, "with_alt": 0, "alt_ratio": 1.0, "has_images": False, "all_have_alt": True},
        "main_text": "",
        "html": "",
        "status_code": None,
    }

    if not url or not isinstance(url, str):
        result["error"] = "Invalid URL: empty or not a string."
        return result

    if not url.startswith("http://") and not url.startswith("https://"):
        url = "https://" + url
        result["url"] = url

    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        result["status_code"] = response.status_code
        response.raise_for_status()
        html_text = response.text
        result["html"] = html_text
    except requests.exceptions.Timeout:
        result["error"] = f"Request timed out after {timeout} seconds."
        return result
    except requests.exceptions.RequestException as e:
        result["error"] = f"Network request failed: {str(e)}"
        return result
    except Exception as e:
        result["error"] = f"Unexpected fetch error: {str(e)}"
        return result

    try:
        soup = BeautifulSoup(html_text, "html.parser")

        # 1. Title
        title_tag = soup.find("title")
        og_title = soup.find("meta", property="og:title")
        if title_tag and title_tag.string:
            result["title"] = title_tag.string.strip()
        elif og_title and og_title.get("content"):
            result["title"] = og_title["content"].strip()
        else:
            h1 = soup.find("h1")
            result["title"] = h1.get_text().strip() if h1 else ""

        # 2. Meta description
        meta_desc = (
            soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
            or soup.find("meta", attrs={"property": re.compile(r"^og:description$", re.I)})
        )
        if meta_desc and meta_desc.get("content"):
            result["meta_description"] = meta_desc["content"].strip()

        # 3. Author
        result["author"] = _extract_author(soup)

        # 4. Dates
        dates = _extract_dates(soup)
        result["published_date"] = dates["published_date"]
        result["modified_date"] = dates["modified_date"]

        # 5. Headings
        result["heading_counts"] = _extract_headings(soup)

        # 6. Outbound links
        outbound = _extract_outbound_links(soup, url)
        result["outbound_links"] = outbound
        result["outbound_link_count"] = len(outbound)

        # 7. Images
        result["images"] = _extract_images_info(soup)

        # 8. Main text extraction with Trafilatura (fallback to BeautifulSoup)
        main_text = ""
        if trafilatura:
            try:
                extracted = trafilatura.extract(
                    html_text,
                    include_comments=False,
                    include_tables=True,
                    no_fallback=False
                )
                if extracted and len(extracted.strip()) > 50:
                    main_text = extracted.strip()
            except Exception as e:
                logger.warning(f"Trafilatura extraction failed: {e}")

        if not main_text:
            # Fallback BeautifulSoup extraction
            for unwanted in soup(["script", "style", "nav", "footer", "header", "aside"]):
                unwanted.decompose()
            paragraphs = [p.get_text().strip() for p in soup.find_all("p") if len(p.get_text().strip()) > 20]
            main_text = "\n\n".join(paragraphs)

        result["main_text"] = main_text
        result["success"] = True

    except Exception as e:
        logger.error(f"Error parsing HTML: {e}")
        result["error"] = f"Failed to parse page content: {str(e)}"

    return result
