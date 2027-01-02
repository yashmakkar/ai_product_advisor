import logging
import re
from urllib.parse import urlparse

from src.tools.web_search_tool import tavily_client

STORES = ["amazon.in", "flipkart.com", "croma.com", "reliancedigital.in", "vijaysales.com"]
PRODUCT_PAGE = re.compile(r"/(dp|p|product)/")  # anything else is a search or category page
ACCESSORY = {"replacement", "spare", "refill"}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _is_listing_for(name: str, result: dict) -> bool:
    url = urlparse(result["url"])
    host = url.hostname or ""
    if url.scheme != "https" or not any(host == s or host.endswith("." + s) for s in STORES):
        return False
    if not PRODUCT_PAGE.search(url.path):
        return False
    wanted, found = _words(name), _words(f"{result.get('title', '')} {url.path}")
    if (ACCESSORY & found) - wanted:
        return False
    # shortcut: word matching can still accept a close variant; compare model numbers from a store API if it matters
    models = {w for w in wanted if any(c.isdigit() for c in w)}
    return bool(wanted) and models <= found and len(wanted & found) * 3 >= len(wanted) * 2


def store_link(name: str) -> str | None:
    """A product page for `name` on a known Indian store, or None."""
    try:
        results = tavily_client.search(f"{name} buy", include_domains=STORES, max_results=10)["results"]
        return next((r["url"] for r in results if _is_listing_for(name, r)), None)
    except Exception as error:  # a missing link must not lose the recommendation
        logging.warning("Store link search failed: %s", type(error).__name__)
        return None
