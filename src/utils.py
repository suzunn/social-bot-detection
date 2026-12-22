"""Shared utilities for EDA, cleaning, and feature engineering."""
import re
import numpy as np


def gini_coefficient(values: np.ndarray) -> float:
    """Compute Gini coefficient (0=perfect equality, 1=max inequality)."""
    arr = np.sort(values.astype(float))
    n = len(arr)
    if n == 0 or arr.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return (2 * (index * arr).sum()) / (n * arr.sum()) - (n + 1) / n


def parse_platform(url: str | None) -> str:
    """Extract platform domain from URL string."""
    if not url:
        return "unknown"
    match = re.search(r"https?://(?:www\.)?([^/]+)", url)
    if match:
        domain = match.group(1).lower()
        # Normalize common aliases
        if "twitter" in domain or domain.startswith("t.co"):
            return "x.com"
        return domain
    return "unknown"


def clean_text(text: str | None) -> str | None:
    """
    Lightweight text cleaning:
    - Fixes mojibake (ftfy)
    - Replaces URLs with [URL] token (bot signal preserved)
    - Removes control characters
    - Normalizes whitespace

    KEEPS: emoji, mentions (@), hashtags (#), punctuation, case
    """
    if text is None:
        return None
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = re.sub(r"https?://\S+", "[URL]", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else None
