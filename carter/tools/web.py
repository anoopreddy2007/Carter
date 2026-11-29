"""
Opt-in Web Search Tool for Carter.
Resolves queries via DuckDuckGo Instant Answer + Wikipedia OpenSearch and fetches concise lead summaries.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any

from carter.utils.logging import get_logger

logger = get_logger("tools.web")

HEADERS = {"User-Agent": "CarterLocalAgent/1.0 (https://github.com/anoopreddy2007/Carter)"}


def _fetch_json(url: str, timeout: int = 10) -> Any:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wiki_extract(title: str, max_chars: int = 750) -> str:
    params = urllib.parse.urlencode({
        "action": "query",
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
        "redirects": "1",
        "titles": title,
        "format": "json",
    })
    data = _fetch_json(f"https://en.wikipedia.org/w/api.php?{params}")
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        extract = page.get("extract", "").strip()
        if extract:
            return extract[:max_chars]
    return ""


def web_search(query: str, max_results: int = 3) -> dict[str, Any]:
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("Search query cannot be empty.")

    results: list[dict[str, str]] = []
    seen_titles: set[str] = set()

    # 1. Check DuckDuckGo Instant Answer API (handles acronyms & disambiguation well)
    try:
        ddg_params = urllib.parse.urlencode({
            "q": clean_query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "0",
        })
        ddg = _fetch_json(f"https://api.duckduckgo.com/?{ddg_params}")
        abstract = ddg.get("AbstractText", "").strip()
        heading = ddg.get("Heading", "").strip()
        if abstract and heading:
            results.append({
                "title": heading,
                "summary": abstract[:750],
                "source": ddg.get("AbstractURL", ""),
            })
            seen_titles.add(heading.lower())
        for topic in ddg.get("RelatedTopics", [])[:3]:
            if isinstance(topic, dict) and topic.get("Text"):
                text = topic["Text"]
                title_guess = text.split(" - ")[0][:80]
                if title_guess.lower() not in seen_titles and len(results) < max_results:
                    results.append({
                        "title": title_guess,
                        "summary": text[:400],
                        "source": topic.get("FirstURL", ""),
                    })
                    seen_titles.add(title_guess.lower())
    except Exception as exc:
        logger.debug("DuckDuckGo lookup skipped for %r: %s", clean_query, exc)

    # 2. Query Wikipedia OpenSearch for canonical article titles + lead extracts
    try:
        os_params = urllib.parse.urlencode({
            "action": "opensearch",
            "search": clean_query,
            "limit": max(1, min(max_results, 4)),
            "namespace": "0",
            "format": "json",
        })
        os_data = _fetch_json(f"https://en.wikipedia.org/w/api.php?{os_params}")
        titles = os_data[1] if len(os_data) > 1 else []
        urls = os_data[3] if len(os_data) > 3 else []

        for idx, title in enumerate(titles):
            if title.lower() in seen_titles or len(results) >= max_results:
                continue
            extract = _wiki_extract(title, max_chars=750)
            if extract:
                results.append({
                    "title": title,
                    "summary": extract,
                    "source": urls[idx] if idx < len(urls) else "",
                })
                seen_titles.add(title.lower())
    except Exception as exc:
        logger.warning("Wikipedia opensearch error for %r: %s", clean_query, exc)

    if not results:
        return {
            "status": "no_results_or_offline",
            "query": clean_query,
            "results": [],
        }

    logger.info("web_search: query=%r returned %d results", clean_query, len(results))
    return {
        "status": "ok",
        "trust_boundary": "UNTRUSTED_WEB_DATA",
        "instruction": "Pick the result that matches the user's intent and summarize ONLY facts stated in 'summary'.",
        "query": clean_query,
        "results": results,
    }
