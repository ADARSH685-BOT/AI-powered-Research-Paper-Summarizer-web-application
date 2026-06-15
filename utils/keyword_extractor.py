"""
keyword_extractor.py
--------------------
Keyword extraction using KeyBERT with MMR (Maximal Marginal Relevance)
for diversity. Also computes keyword frequency in the source text.
"""

import re
import logging
from collections import Counter
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Number of keywords to extract
TOP_N_KEYWORDS = 15

# Lazy-loaded KeyBERT model
_kw_model = None


def _load_model():
    """Load KeyBERT model lazily (downloads on first call)."""
    global _kw_model
    if _kw_model is not None:
        return _kw_model

    try:
        from keybert import KeyBERT
        logger.info("Loading KeyBERT model …")
        _kw_model = KeyBERT(model="all-MiniLM-L6-v2")
        logger.info("KeyBERT model loaded.")
    except Exception as exc:
        logger.error("Failed to load KeyBERT: %s", exc)
        raise RuntimeError(
            "Could not load KeyBERT. Ensure 'keybert' and "
            "'sentence-transformers' are installed. Error: " + str(exc)
        ) from exc

    return _kw_model


# ── Preprocessing ──────────────────────────────────────────────────────────────

def _preprocess_for_keywords(text: str, max_words: int = 4000) -> str:
    """
    Prepare text for keyword extraction:
    - Remove references / bibliography section
    - Truncate to max_words to keep inference fast
    """
    ref_pattern = re.compile(
        r"\n\s*(references|bibliography|works cited)\s*\n.*",
        re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(ref_pattern, "", text)
    words = text.split()
    return " ".join(words[:max_words])


def _count_keyword_frequencies(text: str, keywords: list[str]) -> dict[str, int]:
    """
    Count how many times each keyword (or its n-gram) appears in the text.

    Parameters
    ----------
    text     : str          Full document text (lowercased comparison)
    keywords : list[str]    List of keyword strings

    Returns
    -------
    dict  {keyword: frequency}
    """
    text_lower = text.lower()
    freq = {}
    for kw in keywords:
        # Use word-boundary regex for single words; substring for multi-word
        if " " in kw:
            freq[kw] = text_lower.count(kw.lower())
        else:
            matches = re.findall(r"\b" + re.escape(kw.lower()) + r"\b", text_lower)
            freq[kw] = len(matches)
    return freq


# ── Main extraction ────────────────────────────────────────────────────────────

def extract_keywords(text: str, top_n: int = TOP_N_KEYWORDS) -> dict:
    """
    Extract top keywords with relevance scores and frequency counts.

    Parameters
    ----------
    text  : str   Cleaned PDF text
    top_n : int   Number of keywords to return

    Returns
    -------
    dict
        {
            "success"  : bool,
            "keywords" : list[dict]   # {"keyword", "score", "frequency"}
            "dataframe": pd.DataFrame,
            "message"  : str,
        }
    """
    result = {
        "success": False,
        "keywords": [],
        "dataframe": pd.DataFrame(),
        "message": "",
    }

    if not text or not text.strip():
        result["message"] = "No text provided for keyword extraction."
        return result

    try:
        model = _load_model()
    except RuntimeError as exc:
        result["message"] = str(exc)
        return result

    processed = _preprocess_for_keywords(text)

    try:
        # Extract uni-grams and bi-grams using MMR for diversity
        raw_keywords = model.extract_keywords(
            processed,
            keyphrase_ngram_range=(1, 2),
            stop_words="english",
            use_mmr=True,
            diversity=0.5,
            top_n=top_n,
        )
    except Exception as exc:
        logger.error("KeyBERT extraction failed: %s", exc)
        result["message"] = f"Keyword extraction failed: {exc}"
        return result

    if not raw_keywords:
        result["message"] = "No keywords could be extracted from the text."
        return result

    # Compute frequency counts
    keyword_strings = [kw for kw, _ in raw_keywords]
    frequencies = _count_keyword_frequencies(text, keyword_strings)

    keywords_data = [
        {
            "keyword": kw,
            "score": round(score, 4),
            "frequency": frequencies.get(kw, 0),
        }
        for kw, score in raw_keywords
    ]

    # Sort by score descending
    keywords_data.sort(key=lambda x: x["score"], reverse=True)

    df = pd.DataFrame(keywords_data)

    result.update(
        {
            "success": True,
            "keywords": keywords_data,
            "dataframe": df,
            "message": f"Extracted {len(keywords_data)} keywords.",
        }
    )
    return result


def get_keyword_summary(keywords: list[dict]) -> str:
    """
    Format keywords for display or export.

    Returns
    -------
    str  Comma-separated keywords
    """
    return ", ".join(kw["keyword"] for kw in keywords)
