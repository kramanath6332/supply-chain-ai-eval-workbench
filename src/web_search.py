"""Governed read-only public web & USITC HTS tariff search (stdlib only).

Queries official U.S. International Trade Commission (USITC) HTS REST API and
public DuckDuckGo HTML search while strictly blocking confidential internal terms
and degrading cleanly when offline or air-gapped.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

from src.router_validator import RESTRICTED_QUERY_PATTERNS

USER_AGENT = "SupplyChainAIWorkbench/1.0 (+https://github.com/kramanath6332/supply-chain-ai-eval-workbench)"

EXTRA_PRIVACY_PATTERNS: List[str] = [
    r"(?i)\b(internal\s+bom|po\s*number|factory\s+quote|vendor\s+cost|ssn|password|api[_\s]?key)\b",
]
WEB_SEARCH_PRIVACY_PATTERNS: List[str] = list(RESTRICTED_QUERY_PATTERNS) + EXTRA_PRIVACY_PATTERNS

HTS_KEYWORDS = (
    "hoodie",
    "sweatshirt",
    "fleece",
    "cotton",
    "shirt",
    "jacket",
    "denim",
    "legging",
    "coat",
    "tee",
    "apparel",
    "garment",
    "tariff",
)


def check_web_query_privacy(query: str) -> Optional[str]:
    """Return a block reason if the query contains restricted or confidential terms."""
    text = (query or "").strip()
    if not text:
        return "Empty search query."
    for pat in WEB_SEARCH_PRIVACY_PATTERNS:
        if re.search(pat, text):
            return f"Blocked by public-search privacy policy ({pat})."
    return None


def _extract_hts_keyword(query: str) -> str:
    low = (query or "").lower()
    if "hoodie" in low or "sweatshirt" in low or "fleece" in low:
        return "sweatshirt"
    if "tee" in low or "t-shirt" in low:
        return "t-shirt"
    if "denim" in low or "jacket" in low:
        return "jacket"
    if "shirt" in low or "poplin" in low:
        return "shirt"
    if "legging" in low or "active" in low:
        return "leggings"
    if "coat" in low or "puffer" in low:
        return "coat"
    if "cotton" in low:
        return "cotton apparel"
    return "apparel"


def _fetch_usitc_hts(keyword: str, timeout: float = 5.0, max_items: int = 3) -> List[Dict[str, str]]:
    url = f"https://hts.usitc.gov/reststop/search?keyword={urllib.parse.quote(keyword)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        htsno = str(item.get("htsno") or "").strip()
        desc = str(item.get("description") or "").strip()
        general = str(item.get("general") or "").strip()
        special = str(item.get("special") or "").strip()
        if not htsno and not desc:
            continue
        # Prefer entries that carry an actual duty rate line
        if not general and len(out) >= 1:
            continue
        out.append(
            {
                "htsno": htsno,
                "description": desc[:220],
                "general": general,
                "special": special[:180],
                "url": "https://hts.usitc.gov/",
            }
        )
        if len(out) >= max_items:
            break
    return out


class _DuckDuckGoHTMLParser(HTMLParser):
    """Lightweight stdlib HTML parser for DuckDuckGo HTML result pages."""

    def __init__(self, max_results: int = 4) -> None:
        super().__init__()
        self.max_results = max_results
        self.results: List[Dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._current_title: List[str] = []
        self._current_url = ""
        self._current_snippet: List[str] = []

    def _decode_ddg_url(self, href: str) -> str:
        if not href:
            return ""
        if href.startswith("//"):
            href = "https:" + href
        parsed = urllib.parse.urlparse(href)
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return qs["uddg"][0]
        return href

    def _flush(self) -> None:
        title = re.sub(r"\s+", " ", "".join(self._current_title)).strip()
        snippet = re.sub(r"\s+", " ", "".join(self._current_snippet)).strip()
        url = self._current_url.strip()
        if title and url and len(self.results) < self.max_results:
            self.results.append({"title": title[:180], "url": url, "snippet": snippet[:320]})
        self._current_title = []
        self._current_url = ""
        self._current_snippet = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")
        if tag == "a" and "result__a" in cls:
            if self._current_title:
                self._flush()
            self._in_title = True
            self._current_url = self._decode_ddg_url(attr_map.get("href", ""))
            self._current_title = []
        elif tag in ("a", "div", "span") and "result__snippet" in cls:
            self._in_snippet = True
            self._current_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        elif tag in ("a", "div", "span") and self._in_snippet:
            self._in_snippet = False
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._current_title.append(data)
        elif self._in_snippet:
            self._current_snippet.append(data)


def _fetch_ddg_web(query: str, max_results: int = 4, timeout: float = 5.0) -> List[Dict[str, str]]:
    url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; SupplyChainAIWorkbench/1.0)",
            "Accept": "text/html",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html_text = resp.read().decode("utf-8", errors="replace")
    parser = _DuckDuckGoHTMLParser(max_results=max_results)
    parser.feed(html_text)
    if parser._current_title:
        parser._flush()
    return parser.results[:max_results]


def search_public_trade_and_tariffs(
    query: str,
    max_results: int = 4,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Run privacy-screened read-only lookup across USITC HTS API and public web search."""
    blocked_reason = check_web_query_privacy(query)
    if blocked_reason:
        return {
            "status": "blocked",
            "query": "",
            "message": "Query blocked: public web search cannot include confidential or restricted internal data.",
            "reason": blocked_reason,
            "usitc_hts_matches": [],
            "web_results": [],
            "total_results": 0,
        }

    retrieved_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hts_matches: List[Dict[str, str]] = []
    web_results: List[Dict[str, str]] = []
    errors: List[str] = []

    low = query.lower()
    if any(k in low for k in HTS_KEYWORDS) or "hts" in low or "duty" in low:
        kw = _extract_hts_keyword(query)
        try:
            hts_matches = _fetch_usitc_hts(kw, timeout=timeout, max_items=3)
        except Exception as exc:
            errors.append(f"usitc: {type(exc).__name__}")

    try:
        web_results = _fetch_ddg_web(query, max_results=max_results, timeout=timeout)
    except Exception as exc:
        errors.append(f"web: {type(exc).__name__}")

    total = len(hts_matches) + len(web_results)
    if total == 0 and errors:
        return {
            "status": "offline",
            "query": query,
            "retrieved_utc": retrieved_utc,
            "usitc_hts_matches": [],
            "web_results": [],
            "total_results": 0,
            "message": (
                "Live web search is currently unreachable (offline or restricted environment). "
                "Built-in USITC HTS Chapters 61 & 62 baseline schedules remain active."
            ),
        }

    return {
        "status": "ok",
        "query": query,
        "retrieved_utc": retrieved_utc,
        "usitc_hts_matches": hts_matches,
        "web_results": web_results,
        "total_results": total,
        "partial_errors": errors,
    }
