"""Caption cleaning and data quality filtering."""

from __future__ import annotations

import html
import re
from typing import Any


# Patterns for garbage captions
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_STOCK_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"stock\s*photo",
        r"getty\s*images",
        r"shutterstock",
        r"adobe\s*stock",
        r"alamy",
        r"dreamstime",
        r"istock",
        r"123rf",
        r"deposit\s*photos",
        r"royalty.free",
        r"editorial\s*use",
        r"all\s*rights\s*reserved",
        r"copyright\s*\d{4}",
        r"©",
    ]
]
# Imperative/recipe-step pattern (starts with a verb)
_PROCESS_RE = re.compile(
    r"^\s*(add|mix|stir|pour|place|put|cook|bake|fry|boil|heat|combine|"
    r"chop|slice|dice|cut|peel|drain|serve|garnish|sprinkle|whisk|fold|"
    r"season|marinate|grill|roast|sauté|simmer|blend|mash|knead|roll)\b",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_caption(text: str) -> str:
    """Clean a single caption: strip HTML, URLs, stock boilerplate, normalize whitespace."""
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def is_stock_caption(text: str) -> bool:
    """Check if caption contains stock-photo boilerplate."""
    return any(p.search(text) for p in _STOCK_PATTERNS)


def is_process_caption(text: str) -> bool:
    """Check if caption is a recipe step / imperative instruction."""
    return bool(_PROCESS_RE.match(text))


def normalize_synonyms(text: str, synonym_map: dict[str, str]) -> str:
    """Replace food synonyms in caption (case-insensitive, word-boundary)."""
    for src, tgt in synonym_map.items():
        text = re.sub(rf"\b{re.escape(src)}\b", tgt, text, flags=re.IGNORECASE)
    return text


def filter_caption(
    text: str,
    cfg: dict[str, Any],
    synonym_map: dict[str, str] | None = None,
) -> str | None:
    """Clean and filter a caption. Returns None if the caption should be dropped.

    Args:
        text: Raw caption string.
        cfg: cleaning config (from data.yaml -> cleaning).
        synonym_map: Optional synonym dict (from data.yaml -> food_synonyms).

    Returns:
        Cleaned caption or None if filtered out.
    """
    if not text or not isinstance(text, str):
        return None

    text = clean_caption(text)

    min_len = cfg.get("min_caption_length", 5)
    max_len = cfg.get("max_caption_length", 300)
    if len(text) < min_len or len(text) > max_len:
        return None

    if cfg.get("remove_stock_photo_captions", True) and is_stock_caption(text):
        return None

    if cfg.get("remove_process_captions", True) and is_process_caption(text):
        return None

    if synonym_map and cfg.get("normalize_synonyms", True):
        text = normalize_synonyms(text, synonym_map)

    return text
