"""
summarizer.py
-------------
Research paper summarization using HuggingFace facebook/bart-large-cnn.
Supports short, medium, and detailed summary lengths with chunking for
long documents that exceed the model's token limit.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# ── Model configuration ────────────────────────────────────────────────────────
MODEL_NAME = "facebook/bart-large-cnn"
MAX_INPUT_TOKENS = 1024   # BART-large-cnn hard limit
CHUNK_OVERLAP = 50        # token overlap between chunks to preserve context

# Summary length presets  (min_length, max_length in tokens ≈ words * 1.3)
SUMMARY_PRESETS = {
    "short":    {"min_length": 80,  "max_length": 150,  "label": "Short (100–150 words)"},
    "medium":   {"min_length": 200, "max_length": 320,  "label": "Medium (250–300 words)"},
    "detailed": {"min_length": 400, "max_length": 600,  "label": "Detailed (500+ words)"},
}

# Lazy-loaded pipeline — loaded once on first call
_summarizer_pipeline = None


def _load_pipeline():
    """
    Load the summarization pipeline lazily.
    Uses CPU by default; moves to GPU if available.
    Compatible with both transformers v4.x and v5.x.
    """
    global _summarizer_pipeline
    if _summarizer_pipeline is not None:
        return _summarizer_pipeline

    try:
        import torch
        from transformers import BartForConditionalGeneration, BartTokenizer, pipeline

        device = 0 if torch.cuda.is_available() else -1
        logger.info("Loading %s on device %s …", MODEL_NAME, "GPU" if device == 0 else "CPU")

        # Explicitly load model + tokenizer to avoid AutoModel resolution issues
        # in transformers v5 where some auto-classes behave differently
        tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)
        model     = BartForConditionalGeneration.from_pretrained(MODEL_NAME)

        _summarizer_pipeline = pipeline(
            "summarization",
            model=model,
            tokenizer=tokenizer,
            device=device,
        )
        logger.info("Model loaded successfully.")
    except Exception as exc:
        logger.error("Failed to load summarization model: %s", exc)
        raise RuntimeError(
            f"Could not load summarization model '{MODEL_NAME}'. "
            "Ensure 'transformers' and 'torch' are installed. Error: " + str(exc)
        ) from exc

    return _summarizer_pipeline


# ── Text chunking ──────────────────────────────────────────────────────────────

def _split_into_chunks(text: str, max_words: int = 700, overlap: int = 50) -> list[str]:
    """
    Split long text into overlapping word-based chunks.

    Parameters
    ----------
    text      : str   Full document text
    max_words : int   Maximum words per chunk
    overlap   : int   Words repeated between consecutive chunks

    Returns
    -------
    list[str]  Text chunks
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += max_words - overlap  # slide with overlap

    return chunks


def _preprocess_for_summary(text: str) -> str:
    """
    Prepare text for summarization:
    - Remove reference sections (not useful for summary)
    - Strip page numbers and headers
    - Limit to most informative first ~4000 words
    """
    # Remove references/bibliography section at the end
    ref_pattern = re.compile(
        r"\n\s*(references|bibliography|works cited)\s*\n.*",
        re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(ref_pattern, "", text)

    # Remove lines that look like page numbers (e.g. "- 5 -", "Page 5")
    text = re.sub(r"(?m)^[-–]?\s*\d+\s*[-–]?\s*$", "", text)
    text = re.sub(r"(?im)^page\s+\d+\s*$", "", text)

    # Collapse extra blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Use the first ~5000 words for summary (most papers front-load key content)
    words = text.split()
    if len(words) > 5000:
        text = " ".join(words[:5000])

    return text.strip()


# ── Core summarization ─────────────────────────────────────────────────────────

def summarize_text(
    text: str,
    length: str = "medium",
    progress_callback=None,
) -> dict:
    """
    Generate a summary of the provided text.

    Parameters
    ----------
    text              : str   Cleaned PDF text
    length            : str   One of "short" | "medium" | "detailed"
    progress_callback : callable(float, str) | None
                        Optional callback for UI progress updates.

    Returns
    -------
    dict
        {
            "success"   : bool,
            "summary"   : str,
            "length"    : str,
            "word_count": int,
            "message"   : str,
        }
    """
    result = {
        "success": False,
        "summary": "",
        "length": length,
        "word_count": 0,
        "message": "",
    }

    if not text or not text.strip():
        result["message"] = "No text provided for summarization."
        return result

    preset = SUMMARY_PRESETS.get(length, SUMMARY_PRESETS["medium"])

    try:
        pipe = _load_pipeline()
    except RuntimeError as exc:
        result["message"] = str(exc)
        return result

    if progress_callback:
        progress_callback(0.1, "Preprocessing text …")

    clean = _preprocess_for_summary(text)

    # Split into manageable chunks
    chunks = _split_into_chunks(clean, max_words=700, overlap=50)
    logger.info("Summarizing %d chunk(s) for '%s' summary …", len(chunks), length)

    chunk_summaries = []
    total_chunks = len(chunks)

    for idx, chunk in enumerate(chunks):
        if progress_callback:
            progress = 0.1 + 0.7 * (idx / total_chunks)
            progress_callback(progress, f"Summarizing chunk {idx + 1}/{total_chunks} …")

        try:
            output = pipe(
                chunk,
                max_length=preset["max_length"] // max(1, total_chunks) + 20,
                min_length=preset["min_length"] // max(1, total_chunks),
                do_sample=False,
                truncation=True,
            )
            chunk_summaries.append(output[0]["summary_text"])
        except Exception as exc:
            logger.warning("Chunk %d summarization failed: %s", idx, exc)
            # Use first 200 words of chunk as fallback
            fallback = " ".join(chunk.split()[:200])
            chunk_summaries.append(fallback)

    # If we have multiple chunk summaries, do a second-pass summarization
    combined = " ".join(chunk_summaries)

    if len(chunks) > 1 and len(combined.split()) > preset["max_length"]:
        if progress_callback:
            progress_callback(0.85, "Combining chunk summaries …")
        try:
            final_output = pipe(
                combined,
                max_length=preset["max_length"],
                min_length=preset["min_length"],
                do_sample=False,
                truncation=True,
            )
            final_summary = final_output[0]["summary_text"]
        except Exception as exc:
            logger.warning("Second-pass summarization failed: %s", exc)
            final_summary = combined
    else:
        final_summary = combined

    if progress_callback:
        progress_callback(1.0, "Summary complete.")

    result.update(
        {
            "success": True,
            "summary": final_summary,
            "word_count": len(final_summary.split()),
            "message": f"Generated {length} summary ({len(final_summary.split())} words).",
        }
    )
    return result


def get_available_lengths() -> list[dict]:
    """
    Return summary length options for UI dropdowns.

    Returns
    -------
    list[dict]  [{"key": str, "label": str}, ...]
    """
    return [{"key": k, "label": v["label"]} for k, v in SUMMARY_PRESETS.items()]
