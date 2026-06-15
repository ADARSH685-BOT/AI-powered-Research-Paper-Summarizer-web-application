"""
citation_analyzer.py
---------------------
Detects and parses the references section of a research paper.
Extracts:
  - Total citation count
  - Publication years
  - Year distribution
  - Most common publication year
"""

import re
import logging
from collections import Counter

import pandas as pd

logger = logging.getLogger(__name__)

# ── Regex patterns ─────────────────────────────────────────────────────────────

# Matches a references / bibliography header line
REFERENCES_HEADER_RE = re.compile(
    r"^[\s\[\(]*(references|bibliography|works cited|literature cited"
    r"|cited works|reference list)[\s\]\)]*$",
    re.IGNORECASE | re.MULTILINE,
)

# Matches a 4-digit year between 1900 and 2099
YEAR_RE = re.compile(r"\b(19[0-9]{2}|20[0-9]{2})\b")

# Matches common citation numbering styles, e.g. [1], (1), 1.
CITATION_MARKER_RE = re.compile(
    r"^\s*(\[\d+\]|\(\d+\)|\d+\.)\s+\S",
    re.MULTILINE,
)

# Matches inline author-year style, e.g. "Smith et al., 2020"
AUTHOR_YEAR_RE = re.compile(
    r"[A-Z][a-z]+(?:\s+(?:et al\.?|and\s+[A-Z][a-z]+))?,?\s+\(?(19|20)\d{2}\)?"
)


# ── Section extraction ─────────────────────────────────────────────────────────

def _extract_references_section(text: str) -> str:
    """
    Attempt to isolate the references section from full paper text.

    Returns the references block, or the full text if no header is found.
    """
    match = REFERENCES_HEADER_RE.search(text)
    if match:
        return text[match.start():]
    logger.info("No explicit references header found; analysing full text for years.")
    return text


def _count_numbered_citations(refs_text: str) -> int:
    """
    Count numbered citation entries like [1], (1), or 1. ...
    """
    entries = CITATION_MARKER_RE.findall(refs_text)
    return len(entries)


def _count_author_year_citations(refs_text: str) -> int:
    """
    Count author-year style citations (e.g. Smith et al., 2020).
    """
    entries = AUTHOR_YEAR_RE.findall(refs_text)
    return len(entries)


def _extract_years(text: str) -> list[int]:
    """
    Extract all 4-digit years (1900–2099) from text.
    """
    return [int(y) for y in YEAR_RE.findall(text)]


# ── Main analysis ──────────────────────────────────────────────────────────────

def analyze_citations(text: str) -> dict:
    """
    Perform full citation analysis on the document text.

    Parameters
    ----------
    text : str   Cleaned full-document text

    Returns
    -------
    dict
        {
            "success"             : bool,
            "total_citations"     : int,
            "years"               : list[int],
            "year_counts"         : dict[int, int],
            "most_common_year"    : int | None,
            "year_range"          : tuple[int, int] | None,
            "citation_style"      : str,
            "references_found"    : bool,
            "dataframe"           : pd.DataFrame,
            "message"             : str,
        }
    """
    result = {
        "success": False,
        "total_citations": 0,
        "years": [],
        "year_counts": {},
        "most_common_year": None,
        "year_range": None,
        "citation_style": "unknown",
        "references_found": False,
        "dataframe": pd.DataFrame(),
        "message": "",
    }

    if not text or not text.strip():
        result["message"] = "No text provided for citation analysis."
        return result

    refs_section = _extract_references_section(text)
    references_found = bool(REFERENCES_HEADER_RE.search(text))

    # Detect citation style
    num_count = _count_numbered_citations(refs_section)
    ay_count = _count_author_year_citations(refs_section)

    if num_count > ay_count:
        citation_style = "numbered"
        total_citations = num_count
    elif ay_count > 0:
        citation_style = "author-year"
        total_citations = ay_count
    else:
        citation_style = "unknown"
        # Fallback: count lines in refs section that look like entries
        lines = [l.strip() for l in refs_section.split("\n") if len(l.strip()) > 30]
        total_citations = max(0, len(lines) - 1)  # subtract header line

    # Extract publication years from the references section
    years = _extract_years(refs_section)
    # Filter to plausible academic publication years
    years = [y for y in years if 1950 <= y <= 2025]

    year_counter = Counter(years)
    most_common_year = year_counter.most_common(1)[0][0] if year_counter else None
    year_range = (min(years), max(years)) if years else None

    # Build DataFrame for plotting
    if year_counter:
        df = (
            pd.DataFrame(
                list(year_counter.items()), columns=["Year", "Count"]
            )
            .sort_values("Year")
            .reset_index(drop=True)
        )
    else:
        df = pd.DataFrame(columns=["Year", "Count"])

    result.update(
        {
            "success": True,
            "total_citations": total_citations,
            "years": sorted(years),
            "year_counts": dict(year_counter),
            "most_common_year": most_common_year,
            "year_range": year_range,
            "citation_style": citation_style,
            "references_found": references_found,
            "dataframe": df,
            "message": (
                f"Found {total_citations} citation(s) "
                f"({citation_style} style) with {len(years)} year references."
            ),
        }
    )
    return result
