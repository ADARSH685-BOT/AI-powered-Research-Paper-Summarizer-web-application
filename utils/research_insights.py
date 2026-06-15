"""
research_insights.py
--------------------
Automatically identifies research dimensions from paper text:
  - Research Domain
  - Problem Statement
  - Methodology
  - Dataset Used
  - Algorithms Mentioned
  - Evaluation Metrics
  - Accuracy / Results
Uses rule-based NLP patterns (spaCy + regex) — no extra API calls needed.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Lazy-loaded spaCy model
_nlp = None


def _load_spacy():
    """Load spaCy en_core_web_sm model lazily."""
    global _nlp
    if _nlp is not None:
        return _nlp
    try:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
        logger.info("spaCy model loaded.")
    except OSError:
        # Model not downloaded yet — try to download
        try:
            import subprocess, sys
            logger.info("Downloading en_core_web_sm …")
            subprocess.run(
                [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
                check=True,
                capture_output=True,
            )
            import spacy
            _nlp = spacy.load("en_core_web_sm")
        except Exception as exc:
            logger.warning("spaCy model unavailable: %s. Using regex fallback.", exc)
            _nlp = None
    except Exception as exc:
        logger.warning("spaCy load error: %s. Using regex fallback.", exc)
        _nlp = None
    return _nlp


# ── Domain detection ───────────────────────────────────────────────────────────

DOMAIN_KEYWORDS = {
    "Natural Language Processing": [
        "nlp", "natural language", "text classification", "language model",
        "sentiment analysis", "named entity", "machine translation", "bert",
        "gpt", "transformer", "text mining", "word embedding",
    ],
    "Computer Vision": [
        "image classification", "object detection", "cnn", "convolutional",
        "image segmentation", "face recognition", "yolo", "resnet", "vgg",
        "optical flow", "image recognition",
    ],
    "Machine Learning": [
        "machine learning", "supervised learning", "unsupervised learning",
        "classification", "regression", "clustering", "random forest",
        "gradient boosting", "svm", "support vector",
    ],
    "Deep Learning": [
        "deep learning", "neural network", "lstm", "rnn", "gnn",
        "graph neural", "attention mechanism", "encoder decoder",
        "generative adversarial", "gan", "autoencoder",
    ],
    "Healthcare / Medical": [
        "medical", "clinical", "patient", "diagnosis", "disease", "cancer",
        "healthcare", "ehr", "electronic health", "radiology", "pathology",
    ],
    "Cybersecurity": [
        "intrusion detection", "malware", "anomaly detection", "network security",
        "cyber", "vulnerability", "phishing", "encryption", "firewall",
    ],
    "Robotics": [
        "robot", "autonomous", "navigation", "reinforcement learning",
        "path planning", "slam", "control system", "actuator",
    ],
    "Data Science / Analytics": [
        "data analysis", "data mining", "big data", "visualization",
        "predictive analytics", "feature engineering", "pandas", "spark",
    ],
    "IoT / Edge Computing": [
        "internet of things", "iot", "edge computing", "sensor", "embedded",
        "smart device", "wireless", "mqtt",
    ],
}


def _detect_domain(text_lower: str) -> str:
    scores = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        count = sum(text_lower.count(kw) for kw in keywords)
        if count > 0:
            scores[domain] = count
    if scores:
        return max(scores, key=scores.get)
    return "General / Interdisciplinary"


# ── Problem statement ──────────────────────────────────────────────────────────

PROBLEM_PATTERNS = [
    re.compile(
        r"(this paper (addresses|tackles|solves|proposes|presents|investigates|focuses on)[^.]{10,120}\.)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(the (problem|challenge|issue|limitation|gap)[^.]{5,120}\.)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(we (address|propose|present|introduce|develop)[^.]{10,120}\.)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(existing (approaches|methods|systems|models)[^.]{10,120}\.)",
        re.IGNORECASE,
    ),
]


def _extract_problem_statement(text: str) -> str:
    for pattern in PROBLEM_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
    # Fallback: return the first non-trivial sentence
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sent in sentences[:20]:
        if len(sent.split()) > 10:
            return sent.strip()
    return "Not explicitly identified."


# ── Methodology ────────────────────────────────────────────────────────────────

METHODOLOGY_PATTERNS = [
    re.compile(
        r"(we (use|used|employ|employed|propose|apply|applied|implement|implemented)"
        r"[^.]{5,150}\.)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(the proposed (method|approach|framework|model|system|architecture)"
        r"[^.]{5,150}\.)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(our (approach|method|model|framework|system)[^.]{5,150}\.)",
        re.IGNORECASE,
    ),
]


def _extract_methodology(text: str) -> str:
    for pattern in METHODOLOGY_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
    return "Not explicitly identified."


# ── Dataset detection ──────────────────────────────────────────────────────────

WELL_KNOWN_DATASETS = [
    "imagenet", "coco", "mnist", "cifar-10", "cifar-100", "pascal voc",
    "imdb", "sst", "glue", "squad", "wikitext", "conll", "penn treebank",
    "kitti", "cityscapes", "oxford pets", "caltech", "lfw", "celeba",
    "ucf101", "kinetics", "bdd100k", "nuswide", "voc2007", "voc2012",
    "reuters", "20 newsgroups", "yelp", "amazon reviews",
    "mimic", "chestx-ray", "oasis", "adni", "physionet",
    "nsl-kdd", "kdd cup", "cicids",
]

DATASET_PATTERN = re.compile(
    r"(dataset[s]?\s+(?:used|collected|created|employed|described)[^.]{0,100}\.)|"
    r"(we\s+(?:use|used|evaluate|evaluated)\s+(?:the\s+)?[A-Z][A-Za-z0-9\-]+\s+"
    r"(?:dataset|benchmark|corpus)[^.]{0,100}\.)",
    re.IGNORECASE,
)


def _detect_datasets(text: str) -> list[str]:
    found = []
    text_lower = text.lower()
    for ds in WELL_KNOWN_DATASETS:
        if ds in text_lower:
            found.append(ds.title())
    # Also try pattern match
    matches = DATASET_PATTERN.findall(text)
    for m in matches:
        sentence = next((s for s in m if s), None)
        if sentence and len(sentence) > 10:
            found.append(sentence.strip()[:120])
    return list(dict.fromkeys(found))  # deduplicate while preserving order


# ── Algorithm detection ────────────────────────────────────────────────────────

ALGORITHM_KEYWORDS = [
    "svm", "support vector machine", "random forest", "decision tree",
    "k-means", "k-nearest neighbor", "knn", "naive bayes",
    "logistic regression", "linear regression", "gradient descent",
    "adam optimizer", "sgd", "adagrad", "rmsprop",
    "bert", "gpt", "t5", "roberta", "xlnet", "albert", "distilbert",
    "resnet", "vgg", "alexnet", "inception", "efficientnet", "mobilenet",
    "yolo", "faster rcnn", "mask rcnn", "detr",
    "lstm", "gru", "rnn", "transformer", "attention",
    "gan", "vae", "diffusion model",
    "q-learning", "ppo", "dqn", "a3c",
    "xgboost", "lightgbm", "catboost",
    "dbscan", "hierarchical clustering", "pca", "t-sne", "umap",
]


def _detect_algorithms(text: str) -> list[str]:
    text_lower = text.lower()
    found = [alg.upper() if len(alg) <= 5 else alg.title()
             for alg in ALGORITHM_KEYWORDS if alg in text_lower]
    return list(dict.fromkeys(found))


# ── Evaluation metrics ─────────────────────────────────────────────────────────

METRIC_KEYWORDS = [
    "accuracy", "precision", "recall", "f1 score", "f1-score", "f-measure",
    "auc", "roc", "mean average precision", "map", "bleu", "rouge",
    "perplexity", "mse", "rmse", "mae", "r-squared", "r²",
    "iou", "intersection over union", "dice coefficient",
    "mcc", "matthews correlation", "kappa",
]


def _detect_metrics(text: str) -> list[str]:
    text_lower = text.lower()
    found = [m.title() for m in METRIC_KEYWORDS if m in text_lower]
    return list(dict.fromkeys(found))


# ── Accuracy / results extraction ─────────────────────────────────────────────

RESULTS_PATTERNS = [
    re.compile(
        r"(achiev(?:ed?|ing)\s+(?:an?\s+)?(?:accuracy|f1|precision|recall|auc)"
        r"\s+of\s+[\d.]+\s*%?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"((?:accuracy|f1|precision|recall|auc)\s+of\s+[\d.]+\s*%)",
        re.IGNORECASE,
    ),
    re.compile(
        r"((?:outperform|surpass|improve)[^.]{5,100}\.)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(state.of.the.art[^.]{5,120}\.)",
        re.IGNORECASE,
    ),
]


def _extract_results(text: str) -> str:
    snippets = []
    for pattern in RESULTS_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(1).strip()
            if snippet not in snippets:
                snippets.append(snippet)
            if len(snippets) >= 3:
                break
    if snippets:
        return " | ".join(snippets[:3])
    return "Not explicitly identified."


# ── Main function ──────────────────────────────────────────────────────────────

def extract_insights(text: str) -> dict:
    """
    Extract structured research insights from paper text.

    Parameters
    ----------
    text : str   Cleaned full-document text

    Returns
    -------
    dict
        {
            "success"           : bool,
            "domain"            : str,
            "problem_statement" : str,
            "methodology"       : str,
            "datasets"          : list[str],
            "algorithms"        : list[str],
            "metrics"           : list[str],
            "results"           : str,
            "message"           : str,
        }
    """
    result = {
        "success": False,
        "domain": "",
        "problem_statement": "",
        "methodology": "",
        "datasets": [],
        "algorithms": [],
        "metrics": [],
        "results": "",
        "message": "",
    }

    if not text or not text.strip():
        result["message"] = "No text provided for insight extraction."
        return result

    # Preload spaCy (used for future enhancements; regex handles core logic)
    _load_spacy()

    text_lower = text.lower()

    result.update(
        {
            "success": True,
            "domain": _detect_domain(text_lower),
            "problem_statement": _extract_problem_statement(text),
            "methodology": _extract_methodology(text),
            "datasets": _detect_datasets(text),
            "algorithms": _detect_algorithms(text),
            "metrics": _detect_metrics(text),
            "results": _extract_results(text),
            "message": "Research insights extracted successfully.",
        }
    )
    return result
