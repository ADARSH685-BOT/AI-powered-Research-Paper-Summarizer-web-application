# 📄 AI-Powered Research Paper Summarizer

<img width="1902" height="915" alt="Screenshot 2026-06-16 035607" src="https://github.com/user-attachments/assets/da2067d3-8e88-4b0c-8fac-a05de9e17ce9" />

> An intelligent web application that transforms dense academic papers into clear, concise insights — powered by BART, KeyBERT, and spaCy.

---

## 🚀 Features

| Feature | Description |
|---|---|
| **PDF Upload & Validation** | Upload PDFs up to 50 MB; validates format and file health |
| **Text Extraction** | Dual-engine extraction (pdfplumber + PyPDF2) with smart cleaning |
| **AI Summarization** | BART-large-CNN generates short / medium / detailed summaries |
| **Keyword Extraction** | KeyBERT with MMR for diverse, relevant keyphrases |
| **Citation Analysis** | Detects reference sections, counts citations, extracts years |
| **Research Insights** | Domain, problem, methodology, datasets, algorithms, metrics |
| **Visual Analytics** | Interactive Plotly charts for citations and keywords |
| **Export** | Download summaries (TXT/PDF), keywords (CSV), full analysis (JSON) |

---

## 🏗️ Project Structure

```
research-paper-summarizer/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md
├── .streamlit/
│   └── config.toml             # Streamlit theme & server config
├── uploads/                    # Temporary upload directory
├── assets/                     # Static assets (logos, CSS)
└── utils/
    ├── __init__.py
    ├── pdf_reader.py           # PDF validation & text extraction
    ├── summarizer.py           # HuggingFace BART summarization
    ├── keyword_extractor.py    # KeyBERT keyword extraction
    ├── citation_analyzer.py    # Reference & citation parsing
    ├── research_insights.py    # NLP-based insight extraction
    └── exporter.py             # TXT / PDF / CSV / JSON export
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.11+
- pip or conda
- ~4 GB disk space (for ML models on first run)

### 1. Clone or download the project

```bash
git clone https://github.com/your-username/research-paper-summarizer.git
cd research-paper-summarizer
```

### 2. Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### 5. (Optional) Download NLTK data

```python
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

---

## ▶️ Usage

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

### Workflow

1. **Upload** — Drag & drop or browse for a PDF research paper.
2. **Extract** — Text is automatically extracted and cleaned.
3. **Summarize** — Choose summary length (short / medium / detailed) and click Generate.
4. **Keywords** — Click Extract Keywords to get top 15 keyphrases with scores.
5. **Citations** — Analyze references section for citation counts and year distribution.
6. **Insights** — Auto-detect research domain, methodology, algorithms, and metrics.
7. **Analytics** — View interactive charts in the Visual Analytics dashboard.
8. **Export** — Download results in TXT, PDF, CSV, or JSON format.

---

## 🤖 Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit 1.28+ |
| Summarization | `facebook/bart-large-cnn` (HuggingFace Transformers) |
| Keyword Extraction | KeyBERT + `all-MiniLM-L6-v2` (sentence-transformers) |
| NLP | spaCy `en_core_web_sm`, NLTK |
| PDF Processing | pdfplumber, PyPDF2 |
| Visualization | Plotly Express |
| Export | fpdf2, pandas, csv |

---

## 💻 System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB |
| CPU | 4-core | 8-core |
| GPU | Not required | CUDA GPU (10× faster) |
| Disk | 4 GB free | 8 GB free |

> **Note:** First run downloads ~1.6 GB of ML models (BART + sentence-transformers). Subsequent runs use the cache.

---

## 📸 Screenshots

> *(Replace with actual screenshots after running the app)*

| Screen | Description |
|---|---|
| `screenshots/upload.png` | PDF upload panel |
| `screenshots/summary.png` | Generated summary |
| `screenshots/keywords.png` | Keyword badges and frequency chart |
| `screenshots/citations.png` | Citation year distribution |
| `screenshots/insights.png` | Research insights panel |

---

## 🔧 Configuration

Edit `.streamlit/config.toml` to customize:
- Theme colors
- Maximum upload size (`maxUploadSize`)
- Server port and host

---

## 🐛 Troubleshooting

| Issue | Solution |
|---|---|
| "No text extracted" | PDF may be scanned — use a text-based PDF |
| Model loading slow | First-run downloads ~1.6 GB; subsequent runs use cache |
| Out of memory | Close other apps; reduce `max_words` in `summarizer.py` |
| spaCy model missing | Run `python -m spacy download en_core_web_sm` |
| Port already in use | Run `streamlit run app.py --server.port 8502` |

---

## 🔮 Future Improvements

- [ ] **Chat with Paper** — Conversational Q&A using RAG (LangChain + FAISS)
- [ ] **Semantic Search** — Find passages by meaning, not just keywords
- [ ] **Multi-PDF Comparison** — Compare methodologies across papers
- [ ] **Literature Review Generator** — Auto-generate related-work sections
- [ ] **Research Gap Identification** — Highlight open problems in a field
- [ ] **OCR Support** — Extract text from scanned PDFs using Tesseract
- [ ] **Citation Graph** — Visualize reference network
- [ ] **LaTeX Export** — Export summaries formatted for academic papers

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Hugging Face](https://huggingface.co/) for BART-large-CNN
- [KeyBERT](https://github.com/MaartenGr/KeyBERT) for keyword extraction
- [Streamlit](https://streamlit.io/) for the web framework
- [pdfplumber](https://github.com/jsvine/pdfplumber) for PDF parsing
