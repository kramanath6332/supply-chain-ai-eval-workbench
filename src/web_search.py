"""Governed read-only live public trade, Federal Register & USITC HTS search (stdlib only).

Queries three sanctioned public sources:
  1. Official USITC HTS REST API (`hts.usitc.gov/reststop/search`) with automatic fallback
     to built-in USITC HTS Chapters 61 & 62 baseline rates if the live API returns 503.
  2. Official U.S. Federal Register REST API (`federalregister.gov/api/v1/documents.json`)
     for USTR / USITC / tariff / import notices.
  3. Public Google News RSS (`news.google.com/rss/search`) for recent trade & tariff news.

Strictly blocks confidential/internal terms before any outbound call and degrades cleanly
when offline or air-gapped.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.costing_engine import USITC_HTS_RATES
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
    "hts",
    "duty",
)

_STOPWORDS = {
    "search", "live", "public", "sources", "for", "current", "what", "are", "the", "and",
    "guidance", "about", "find", "check", "latest", "please", "with", "from", "into", "over",
}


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


def _extract_category_for_builtin(query: str) -> Optional[str]:
    low = (query or "").lower()
    if "hoodie" in low or "sweatshirt" in low or "fleece" in low:
        return "fleece_hoodie"
    if "tee" in low or "t-shirt" in low:
        return "tee"
    if "denim" in low or "jacket" in low:
        return "denim_jacket"
    if "shirt" in low or "poplin" in low or "woven" in low:
        return "woven_shirt"
    if "legging" in low or "active" in low:
        return "active_legging"
    if "coat" in low or "puffer" in low:
        return "puffer_coat"
    return None


def _simplify_search_term(query: str, max_words: int = 5) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9.\s-]+", " ", query or "")
    tokens = [t for t in cleaned.split() if t.lower() not in _STOPWORDS and len(t) > 1]
    if not tokens:
        return "apparel tariff"
    return " ".join(tokens[:max_words])


def _usitc_deep_link(htsno: str) -> str:
    """Build a direct official USITC HTS search deep link from an HTS heading/code."""
    m = re.search(r"\b(\d{4}(?:\.\d{2}(?:\.\d{2,4}(?:\.\d{2})?)?)?)\b", str(htsno or ""))
    if m:
        return f"https://hts.usitc.gov/search?query={urllib.parse.quote(m.group(1))}"
    return "https://hts.usitc.gov/"


def _builtin_usitc_fallback(query: str, error_note: str = "") -> List[Dict[str, str]]:
    cat = _extract_category_for_builtin(query)
    targets = [(cat, USITC_HTS_RATES[cat])] if cat and cat in USITC_HTS_RATES else list(USITC_HTS_RATES.items())[:2]
    src_note = (
        f"Built-in USITC HTS Ch. 61/62 baseline ({error_note})"
        if error_note
        else "Built-in USITC HTS Ch. 61/62 baseline"
    )
    out: List[Dict[str, str]] = []
    for cat_key, (hts_code, base_pct) in targets:
        out.append(
            {
                "htsno": hts_code,
                "description": f"{cat_key.replace('_', ' ').title()} — Column 1 MFN baseline duty (before Ch. 99/Sec. 301 surcharges)",
                "general": f"{base_pct:.1f}%",
                "special": "0% Made in USA; preferential rates may apply under CAFTA/USMCA",
                "url": _usitc_deep_link(hts_code),
                "source": src_note,
            }
        )
    return out


def _fetch_usitc_hts(keyword: str, timeout: float = 6.0, max_items: int = 3) -> List[Dict[str, str]]:
    url = f"https://hts.usitc.gov/reststop/search?keyword={urllib.parse.quote(keyword)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(raw, list):
        return []
    all_items: List[Dict[str, str]] = []
    apparel_items: List[Dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        htsno = str(item.get("htsno") or "").strip()
        desc = str(item.get("description") or "").strip()
        general = str(item.get("general") or "").strip()
        special = str(item.get("special") or "").strip()
        if not htsno and not desc:
            continue
        row = {
            "htsno": htsno,
            "description": desc[:220],
            "general": general,
            "special": special[:180],
            "url": _usitc_deep_link(htsno),
            "source": "USITC HTS Live API",
        }
        all_items.append(row)
        if htsno.startswith(("61", "62")):
            apparel_items.append(row)

    # Prefer official Knit & Woven Apparel chapters (61 & 62) over plastics/furskins/paper
    pool = apparel_items if apparel_items else all_items
    out: List[Dict[str, str]] = []
    for row in pool:
        if not row["general"] and len(out) >= 1:
            continue
        out.append(row)
        if len(out) >= max_items:
            break
    return out


_IRRELEVANT_FR_RE = re.compile(
    r"(?i)\b(russia|belarus|oligarch|export administration regulations|sanctions)\b"
)


def _fetch_federal_register(query: str, max_results: int = 3, timeout: float = 6.0) -> List[Dict[str, str]]:
    term = _simplify_search_term(query, max_words=4)
    low = term.lower()
    is_apparel_trade = any(
        k in low for k in ("apparel", "outerwear", "garment", "textile", "hoodie", "sweatshirt", "fleece", "shirt", "jacket", "legging", "coat", "tariff", "hts")
    )
    wants_sanctions = bool(_IRRELEVANT_FR_RE.search(query or ""))
    urls: List[str] = []
    per_page = max(8, max_results)
    if is_apparel_trade:
        agency_params = (
            "&conditions[agencies][]=international-trade-commission"
            "&conditions[agencies][]=trade-representative-office-of-united-states"
            "&conditions[agencies][]=customs-and-border-protection"
        )
        urls.append(
            f"https://www.federalregister.gov/api/v1/documents.json?per_page={per_page}"
            f"&conditions[term]={urllib.parse.quote('Harmonized Tariff apparel')}{agency_params}"
        )
        urls.append(
            f"https://www.federalregister.gov/api/v1/documents.json?per_page={per_page}"
            f"&conditions[term]={urllib.parse.quote('textile apparel')}{agency_params}"
        )
    else:
        urls.append(
            f"https://www.federalregister.gov/api/v1/documents.json?per_page={per_page}"
            f"&conditions[term]={urllib.parse.quote(term)}"
        )

    out: List[Dict[str, str]] = []
    seen: set[str] = set()
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        docs = data.get("results") or []
        for d in docs:
            title = str(d.get("title") or "").strip()
            html_url = str(d.get("html_url") or "").strip()
            if not title or not html_url or html_url in seen:
                continue
            abstract = str(d.get("abstract") or "").strip()
            if not wants_sanctions and (_IRRELEVANT_FR_RE.search(title) or _IRRELEVANT_FR_RE.search(abstract)):
                continue
            pub_date = str(d.get("publication_date") or "").strip()
            seen.add(html_url)
            out.append(
                {
                    "title": title[:180],
                    "url": html_url,
                    "snippet": abstract[:280] if abstract else f"Official U.S. Federal Register notice ({pub_date}).",
                    "date": pub_date,
                    "source": "Federal Register",
                }
            )
            if len(out) >= max_results:
                return out
        if out:
            break
    return out


def _fetch_google_news_rss(query: str, max_results: int = 4, timeout: float = 6.0) -> List[Dict[str, str]]:
    term = _simplify_search_term(query, max_words=6)
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(term)}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/xml"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    out: List[Dict[str, str]] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        src_el = item.find("source")
        publisher = (src_el.text or "").strip() if src_el is not None else "Google News"
        if not title or not link:
            continue
        out.append(
            {
                "title": title[:180],
                "url": link,
                "snippet": f"{publisher} ({pub_date})" if pub_date else publisher,
                "date": pub_date,
                "source": publisher or "Google News",
            }
        )
        if len(out) >= max_results:
            break
    return out


def search_public_trade_and_tariffs(
    query: str,
    max_results: int = 4,
    timeout: float = 6.0,
) -> Dict[str, Any]:
    """Run privacy-screened read-only lookup across USITC HTS, Federal Register & News RSS."""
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
    fr_results: List[Dict[str, str]] = []
    rss_results: List[Dict[str, str]] = []
    errors: List[str] = []
    usitc_err = ""

    low = query.lower()
    is_hts_query = any(k in low for k in HTS_KEYWORDS)
    if is_hts_query:
        kw = _extract_hts_keyword(query)
        try:
            hts_matches = _fetch_usitc_hts(kw, timeout=timeout, max_items=3)
        except Exception as exc:
            usitc_err = type(exc).__name__
            errors.append(f"usitc: {usitc_err}")

    fr_failed = False
    try:
        fr_results = _fetch_federal_register(query, max_results=3, timeout=timeout)
    except Exception as exc:
        fr_failed = True
        errors.append(f"federal_register: {type(exc).__name__}")

    rss_failed = False
    wants_news = any(k in low for k in ("news", "headline", "port", "strike", "disruption", "advisory", "recent", "update"))
    # For official HTS tariff lookups, prefer direct USITC & Federal Register .gov links
    # instead of mixing in Google News redirect URLs unless explicitly requested or needed as fallback.
    should_fetch_rss = (not is_hts_query) or wants_news or (not hts_matches and not fr_results)
    if should_fetch_rss:
        try:
            raw_rss = _fetch_google_news_rss(query, max_results=max_results, timeout=timeout)
            for item in raw_rss:
                t = str(item.get("title") or "").strip()
                if t and not t.startswith("[News]"):
                    item = {**item, "title": f"[News] {t}"}
                rss_results.append(item)
        except Exception as exc:
            rss_failed = True
            errors.append(f"news_rss: {type(exc).__name__}")

    # Combine & deduplicate public web/policy references
    seen_urls: set[str] = set()
    web_results: List[Dict[str, str]] = []
    for item in fr_results + rss_results:
        u = item.get("url", "")
        if u and u not in seen_urls:
            seen_urls.add(u)
            web_results.append(item)
        if len(web_results) >= max_results + 2:
            break

    # Fall back to built-in USITC baseline only if live USITC returned nothing/error
    if is_hts_query and not hts_matches:
        note = "live USITC API returned temporary error" if usitc_err else "built-in schedule"
        hts_matches = _builtin_usitc_fallback(query, error_note=note)

    if not web_results and fr_failed and rss_failed and (not is_hts_query or bool(usitc_err)):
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
        "total_results": len(hts_matches) + len(web_results),
        "partial_errors": errors,
    }
