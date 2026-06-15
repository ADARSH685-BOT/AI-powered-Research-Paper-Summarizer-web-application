"""
setup.py
--------
One-time setup script: installs dependencies and downloads required
NLP models (spaCy en_core_web_sm, NLTK data).

Run once after `pip install -r requirements.txt`:
    python setup.py
"""

import subprocess
import sys


def run(cmd: list[str], desc: str):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"  ⚠️  Command failed (exit code {result.returncode}). Continuing …")
    else:
        print(f"  ✅  Done.")


def main():
    print("\n🔧 Research Paper Summarizer — Setup\n")

    # 1. Upgrade pip
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], "Upgrading pip")

    # 2. Install requirements
    run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        "Installing Python dependencies",
    )

    # 3. Download spaCy model
    run(
        [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
        "Downloading spaCy en_core_web_sm model",
    )

    # 4. Download NLTK data
    print("\n" + "="*60)
    print("  Downloading NLTK data")
    print("="*60)
    try:
        import nltk
        for dataset in ["punkt", "stopwords", "averaged_perceptron_tagger", "wordnet"]:
            nltk.download(dataset, quiet=True)
        print("  ✅  NLTK data downloaded.")
    except Exception as exc:
        print(f"  ⚠️  NLTK download issue: {exc}")

    # 5. Pre-warm HuggingFace models (optional — downloads ~1.6 GB)
    print("\n" + "="*60)
    print("  Pre-warming sentence-transformers model (all-MiniLM-L6-v2)")
    print("  (This downloads ~90 MB on first run)")
    print("="*60)
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("all-MiniLM-L6-v2")
        print("  ✅  Sentence transformer model ready.")
    except Exception as exc:
        print(f"  ⚠️  Pre-warm failed: {exc}. Model will download on first use.")

    print("\n" + "="*60)
    print("  ✅  Setup complete!")
    print("  Run the app with:  streamlit run app.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
