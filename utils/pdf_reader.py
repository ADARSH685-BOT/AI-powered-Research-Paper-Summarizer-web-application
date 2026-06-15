"""
pdf_reader.py
-------------
Handles PDF upload validation, text extraction, and text cleaning.
Supports both PyPDF2 and pdfplumber for maximum compatibility.
"""

import re
import io
import logging
import pdfplumber
import PyPDF2

# Configure module-level logger
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB = 50
ALLOWED_MIME_TYPES = {"application/pdf"}


# ── Validation ─────────────────────────────────────────────────────────────────

def validate_pdf(uploaded_file) -> dict:
    """
    Validate an uploaded Streamlit file object.

    Parameters
    ----------
    uploaded_file : streamlit.runtime.uploaded_file_manager.UploadedFile

    Returns
    -------
    dict  {"valid": bool, "message": str, "size_mb": float}
    """
    result = {"valid": False, "message": "", "size_mb": 0.0}

    if uploaded_file is None:
        result["message"] = "No file provided."
        return result

    # Check file extension
    if not uploaded_file.name.lower().endswith(".pdf"):
        result["message"] = "Invalid file type. Please upload a PDF file."
        return result

    # Check file size
    file_bytes = uploaded_file.read()
    uploaded_file.seek(0)  # reset pointer after reading
    size_mb = len(file_bytes) / (1024 * 1024)
    result["size_mb"] = round(size_mb, 2)

    if size_mb > MAX_FILE_SIZE_MB:
        result["message"] = (
            f"File too large ({size_mb:.1f} MB). "
            f"Maximum allowed size is {MAX_FILE_SIZE_MB} MB."
        )
        return result

    # Quick sanity check: try to open as PDF
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        if len(reader.pages) == 0:
            result["message"] = "The PDF appears to be empty (0 pages)."
            return result
    except Exception as exc:
        result["message"] = f"Could not parse PDF: {exc}"
        return result

    result["valid"] = True
    result["message"] = f"Valid PDF — {size_mb:.2f} MB"
    return result


# ── Extraction ─────────────────────────────────────────────────────────────────

def extract_text_pdfplumber(file_bytes: bytes) -> tuple[str, int]:
    """
    Extract text from PDF bytes using pdfplumber.

    Returns
    -------
    (full_text, page_count)
    """
    pages_text = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)
    return "\n".join(pages_text), page_count


def extract_text_pypdf2(file_bytes: bytes) -> tuple[str, int]:
    """
    Fallback extraction using PyPDF2.

    Returns
    -------
    (full_text, page_count)
    """
    pages_text = []
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    page_count = len(reader.pages)
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text)
    return "\n".join(pages_text), page_count


def extract_text(uploaded_file) -> dict:
    """
    Main entry point for PDF text extraction.
    Tries pdfplumber first; falls back to PyPDF2.

    Parameters
    ----------
    uploaded_file : Streamlit UploadedFile

    Returns
    -------
    dict
        {
            "success": bool,
            "text": str,
            "page_count": int,
            "method": str,
            "message": str,
            "word_count": int,
            "char_count": int
        }
    """
    result = {
        "success": False,
        "text": "",
        "page_count": 0,
        "method": "",
        "message": "",
        "word_count": 0,
        "char_count": 0,
    }

    uploaded_file.seek(0)
    file_bytes = uploaded_file.read()

    # ── Attempt 1: pdfplumber ──────────────────────────────────────────────────
    try:
        raw_text, page_count = extract_text_pdfplumber(file_bytes)
        if raw_text.strip():
            clean = clean_text(raw_text)
            result.update(
                {
                    "success": True,
                    "text": clean,
                    "page_count": page_count,
                    "method": "pdfplumber",
                    "message": f"Extracted {page_count} page(s) using pdfplumber.",
                    "word_count": len(clean.split()),
                    "char_count": len(clean),
                }
            )
            return result
    except Exception as exc:
        logger.warning("pdfplumber failed: %s — trying PyPDF2", exc)

    # ── Attempt 2: PyPDF2 ──────────────────────────────────────────────────────
    try:
        raw_text, page_count = extract_text_pypdf2(file_bytes)
        if raw_text.strip():
            clean = clean_text(raw_text)
            result.update(
                {
                    "success": True,
                    "text": clean,
                    "page_count": page_count,
                    "method": "PyPDF2",
                    "message": f"Extracted {page_count} page(s) using PyPDF2.",
                    "word_count": len(clean.split()),
                    "char_count": len(clean),
                }
            )
            return result
    except Exception as exc:
        logger.error("PyPDF2 also failed: %s", exc)

    # ── Both failed ────────────────────────────────────────────────────────────
    result["message"] = (
        "Could not extract text. The PDF may be scanned/image-based. "
        "Please use a PDF with selectable text."
    )
    return result


# ── Text Cleaning ──────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Clean raw extracted text:
    - Remove non-printable characters
    - Normalize whitespace and line breaks
    - Remove excessive blank lines
    - Fix hyphenated line breaks (common in academic PDFs)

    Parameters
    ----------
    text : str  Raw text from PDF

    Returns
    -------
    str  Cleaned text
    """
    if not text:
        return ""

    # Fix hyphenated word breaks (e.g. "meth-\nod" → "method")
    text = re.sub(r"-\n", "", text)

    # Replace multiple newlines with double newline (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Replace single newlines within paragraphs with a space
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # Remove non-printable / control characters (keep standard ASCII + Unicode letters)
    text = re.sub(r"[^\x20-\x7E\u00C0-\u024F\u0370-\u03FF\n]", " ", text)

    # Collapse multiple spaces
    text = re.sub(r" {2,}", " ", text)

    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


def get_text_stats(text: str) -> dict:
    """
    Compute basic statistics about the extracted text.

    Returns
    -------
    dict  {"word_count", "char_count", "sentence_count", "paragraph_count"}
    """
    if not text:
        return {"word_count": 0, "char_count": 0, "sentence_count": 0, "paragraph_count": 0}

    words = text.split()
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    return {
        "word_count": len(words),
        "char_count": len(text),
        "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs),
    }
