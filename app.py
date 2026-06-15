"""
app.py
------
Main Streamlit application for the AI-powered Research Paper Summarizer.

Run with:
    streamlit run app.py
"""

import io
import logging
import sys
import os

import streamlit as st

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── Streamlit page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Paper Summarizer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    section[data-testid="stSidebar"] * { color: #f8fafc !important; }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stFileUploader label { color: #94a3b8 !important; }

    /* ── Cards ── */
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a8e 100%);
        border-radius: 12px;
        padding: 20px 24px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        margin-bottom: 10px;
    }
    .metric-card h2 { font-size: 2rem; font-weight: 700; margin: 0; }
    .metric-card p  { font-size: 0.85rem; opacity: 0.8; margin: 4px 0 0 0; }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1e3a5f;
        border-left: 4px solid #2d5a8e;
        padding-left: 12px;
        margin: 20px 0 12px 0;
    }

    /* ── Summary box ── */
    .summary-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 20px;
        line-height: 1.7;
        font-size: 0.97rem;
        color: #1e293b;
    }

    /* ── Keyword badges ── */
    .kw-badge {
        display: inline-block;
        background: linear-gradient(135deg, #dbeafe, #bfdbfe);
        color: #1e3a5f;
        border-radius: 20px;
        padding: 4px 12px;
        margin: 4px;
        font-size: 0.85rem;
        font-weight: 500;
    }

    /* ── Insight table ── */
    .insight-row {
        display: flex;
        gap: 12px;
        padding: 8px 0;
        border-bottom: 1px solid #e2e8f0;
        align-items: flex-start;
    }
    .insight-label {
        font-weight: 600;
        color: #2d5a8e;
        min-width: 180px;
        font-size: 0.9rem;
    }
    .insight-value {
        color: #334155;
        font-size: 0.9rem;
        flex: 1;
    }

    /* ── Buttons ── */
    .stDownloadButton button {
        background: linear-gradient(135deg, #1e3a5f, #2d5a8e) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
    }
    .stDownloadButton button:hover {
        opacity: 0.9 !important;
        transform: translateY(-1px);
    }

    /* ── Progress / spinner ── */
    .stProgress > div > div { background-color: #2d5a8e !important; }

    /* ── Upload area ── */
    .uploadedFile { border-radius: 8px !important; }

    /* ── Info / warning boxes ── */
    .stAlert { border-radius: 8px !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Lazy imports (heavy ML libs loaded on demand) ──────────────────────────────

@st.cache_resource(show_spinner=False)
def _get_summarizer():
    from utils.summarizer import summarize_text, get_available_lengths
    return summarize_text, get_available_lengths


@st.cache_resource(show_spinner=False)
def _get_keyword_extractor():
    from utils.keyword_extractor import extract_keywords
    return extract_keywords


@st.cache_resource(show_spinner=False)
def _get_citation_analyzer():
    from utils.citation_analyzer import analyze_citations
    return analyze_citations


@st.cache_resource(show_spinner=False)
def _get_insights_extractor():
    from utils.research_insights import extract_insights
    return extract_insights


# ── Helper: visualizations ─────────────────────────────────────────────────────

def _plot_citation_years(df):
    """Bar chart for citation year distribution using Plotly."""
    import plotly.express as px
    if df.empty:
        st.info("No year data available for charting.")
        return
    fig = px.bar(
        df, x="Year", y="Count",
        title="Citation Year Distribution",
        color="Count",
        color_continuous_scale="Blues",
        labels={"Count": "Number of Citations"},
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        title_font_size=16,
        xaxis_title="Publication Year",
        yaxis_title="Citation Count",
        showlegend=False,
    )
    fig.update_traces(marker_line_width=0)
    st.plotly_chart(fig, use_container_width=True)


def _plot_keyword_frequency(keywords: list[dict]):
    """Horizontal bar chart for keyword frequencies."""
    import plotly.express as px
    import pandas as pd
    df = pd.DataFrame(keywords).sort_values("frequency", ascending=True).tail(15)
    if df.empty:
        st.info("No keyword frequency data.")
        return
    fig = px.bar(
        df, x="frequency", y="keyword",
        orientation="h",
        title="Keyword Frequency in Document",
        color="score",
        color_continuous_scale="Blues",
        labels={"frequency": "Occurrences", "keyword": "Keyword", "score": "Relevance"},
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        title_font_size=16,
        yaxis_title="",
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_keyword_scores(keywords: list[dict]):
    """Treemap / bubble chart for keyword relevance scores."""
    import plotly.express as px
    import pandas as pd
    df = pd.DataFrame(keywords)
    if df.empty:
        return
    fig = px.scatter(
        df, x="frequency", y="score",
        text="keyword",
        size="frequency",
        color="score",
        color_continuous_scale="Blues",
        title="Keyword Relevance vs Frequency",
        labels={"score": "Relevance Score", "frequency": "Occurrences"},
    )
    fig.update_traces(textposition="top center", marker_sizemin=8)
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        title_font_size=16,
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Session state initialisation ───────────────────────────────────────────────

def _init_state():
    defaults = {
        "extracted_text":   None,
        "pdf_meta":         None,
        "summary":          None,
        "keywords":         None,
        "citations":        None,
        "insights":         None,
        "summary_length":   "medium",
        "active_section":   "upload",
        "file_name":        None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ── Sidebar navigation ─────────────────────────────────────────────────────────

def _render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div style='text-align:center; padding: 20px 0 10px 0;'>
                <span style='font-size:3rem;'>📄</span>
                <h2 style='margin:8px 0 4px 0; font-size:1.2rem;'>Research Paper<br>Summarizer</h2>
                <p style='font-size:0.75rem; opacity:0.6;'>AI-Powered Analysis</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("### 🧭 Navigation")

        sections = {
            "upload":    "📤  Upload PDF",
            "summary":   "📝  Summary",
            "keywords":  "🔑  Keywords",
            "citations": "📚  Citations",
            "insights":  "💡  Research Insights",
            "analytics": "📊  Visual Analytics",
            "export":    "💾  Export",
        }

        for key, label in sections.items():
            if st.button(label, key=f"nav_{key}", use_container_width=True):
                st.session_state.active_section = key

        st.markdown("---")

        # Document stats card
        if st.session_state.extracted_text:
            from utils.pdf_reader import get_text_stats
            stats = get_text_stats(st.session_state.extracted_text)
            st.markdown("### 📋 Document Stats")
            st.markdown(
                f"""
                <div style='font-size:0.85rem; line-height:2;'>
                    📄 Pages: <b>{st.session_state.pdf_meta.get('page_count', '—')}</b><br>
                    📝 Words: <b>{stats['word_count']:,}</b><br>
                    💬 Sentences: <b>{stats['sentence_count']:,}</b><br>
                    📑 Paragraphs: <b>{stats['paragraph_count']:,}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown(
            "<p style='font-size:0.7rem; opacity:0.5; text-align:center;'>"
            "Powered by BART · KeyBERT · spaCy</p>",
            unsafe_allow_html=True,
        )


# ── Section: Upload ────────────────────────────────────────────────────────────

def _section_upload():
    st.markdown('<div class="section-header">📤 Upload Research Paper</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "Drop your PDF here or click to browse",
            type=["pdf"],
            help="Supported: PDF with selectable text. Max 50 MB.",
            label_visibility="collapsed",
        )

    with col2:
        st.markdown(
            """
            <div style='background:#f0f9ff; border:1px solid #bae6fd;
                        border-radius:10px; padding:16px; font-size:0.85rem;'>
                <b>📌 Tips</b><br><br>
                ✅ PDF with selectable text<br>
                ✅ Up to 50 MB<br>
                ✅ Multi-page supported<br>
                ❌ Scanned image PDFs<br>
                ❌ Password-protected PDFs
            </div>
            """,
            unsafe_allow_html=True,
        )

    if uploaded_file is not None:
        from utils.pdf_reader import validate_pdf, extract_text

        # Validate
        with st.spinner("Validating PDF …"):
            validation = validate_pdf(uploaded_file)

        if not validation["valid"]:
            st.error(f"❌ {validation['message']}")
            return

        st.success(f"✅ {validation['message']}")

        # Extract text
        with st.spinner("Extracting text from PDF …"):
            extraction = extract_text(uploaded_file)

        if not extraction["success"]:
            st.error(f"❌ {extraction['message']}")
            st.warning(
                "This may be a scanned PDF. "
                "Please use a version with selectable/searchable text."
            )
            return

        # Store in session
        st.session_state.extracted_text = extraction["text"]
        st.session_state.file_name = uploaded_file.name
        st.session_state.pdf_meta = {
            "page_count":  extraction["page_count"],
            "method":      extraction["method"],
            "word_count":  extraction["word_count"],
            "char_count":  extraction["char_count"],
            "file_name":   uploaded_file.name,
            "size_mb":     validation["size_mb"],
        }

        # Reset downstream results when new file is uploaded
        for key in ("summary", "keywords", "citations", "insights"):
            st.session_state[key] = None

        st.success(
            f"✅ Extracted **{extraction['word_count']:,} words** "
            f"from **{extraction['page_count']} page(s)** "
            f"using {extraction['method']}."
        )

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        for col, label, value in [
            (m1, "Pages",     extraction["page_count"]),
            (m2, "Words",     f"{extraction['word_count']:,}"),
            (m3, "Characters",f"{extraction['char_count']:,}"),
            (m4, "Method",    extraction["method"]),
        ]:
            with col:
                st.markdown(
                    f'<div class="metric-card"><h2>{value}</h2><p>{label}</p></div>',
                    unsafe_allow_html=True,
                )

        # Preview
        with st.expander("📖 Preview extracted text (first 1000 chars)"):
            st.text(extraction["text"][:1000] + " …")

        st.info("✨ Text extracted successfully! Use the sidebar to navigate to any analysis section.")


# ── Section: Summary ───────────────────────────────────────────────────────────

def _section_summary():
    st.markdown('<div class="section-header">📝 Research Paper Summary</div>', unsafe_allow_html=True)

    if not st.session_state.extracted_text:
        st.warning("Please upload a PDF first.")
        return

    summarize_text, get_available_lengths = _get_summarizer()
    lengths = get_available_lengths()

    col1, col2 = st.columns([3, 1])
    with col1:
        length_labels = [l["label"] for l in lengths]
        length_keys   = [l["key"]   for l in lengths]
        chosen_label  = st.selectbox(
            "Summary Length",
            length_labels,
            index=length_keys.index(st.session_state.summary_length),
        )
        chosen_key = length_keys[length_labels.index(chosen_label)]
        st.session_state.summary_length = chosen_key

    with col2:
        generate_btn = st.button("🚀 Generate Summary", type="primary", use_container_width=True)

    if generate_btn or (st.session_state.summary and
                        st.session_state.summary.get("length") != chosen_key):
        progress_bar = st.progress(0, text="Initializing model …")

        def _progress(pct: float, msg: str):
            progress_bar.progress(pct, text=msg)

        with st.spinner("Generating summary — this may take a moment …"):
            result = summarize_text(
                st.session_state.extracted_text,
                length=chosen_key,
                progress_callback=_progress,
            )

        progress_bar.empty()

        if result["success"]:
            st.session_state.summary = result
            st.success(f"✅ {result['message']}")
        else:
            st.error(f"❌ {result['message']}")
            return

    if st.session_state.summary and st.session_state.summary.get("success"):
        summary_data = st.session_state.summary
        st.markdown(
            f'<div class="summary-box">{summary_data["summary"]}</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Word count: **{summary_data['word_count']}**")


# ── Section: Keywords ──────────────────────────────────────────────────────────

def _section_keywords():
    st.markdown('<div class="section-header">🔑 Keyword Extraction</div>', unsafe_allow_html=True)

    if not st.session_state.extracted_text:
        st.warning("Please upload a PDF first.")
        return

    extract_keywords = _get_keyword_extractor()

    col1, col2 = st.columns([4, 1])
    with col2:
        extract_btn = st.button("🔍 Extract Keywords", type="primary", use_container_width=True)

    if extract_btn or st.session_state.keywords is None:
        with st.spinner("Extracting keywords using KeyBERT …"):
            result = extract_keywords(st.session_state.extracted_text)
        if result["success"]:
            st.session_state.keywords = result
            st.success(f"✅ {result['message']}")
        else:
            st.error(f"❌ {result['message']}")
            return

    if st.session_state.keywords and st.session_state.keywords.get("success"):
        kw_data = st.session_state.keywords

        # Badge display
        st.markdown("#### Top Keywords")
        badges_html = "".join(
            f'<span class="kw-badge">🏷️ {kw["keyword"]} '
            f'<span style="opacity:0.6">({kw["score"]:.2f})</span></span>'
            for kw in kw_data["keywords"]
        )
        st.markdown(badges_html, unsafe_allow_html=True)

        st.markdown("---")

        # Table
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Keyword Details")
            st.dataframe(
                kw_data["dataframe"],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "keyword":   st.column_config.TextColumn("Keyword"),
                    "score":     st.column_config.NumberColumn("Relevance", format="%.4f"),
                    "frequency": st.column_config.NumberColumn("Frequency"),
                },
            )
        with col2:
            st.markdown("#### Frequency Chart")
            _plot_keyword_frequency(kw_data["keywords"])


# ── Section: Citations ─────────────────────────────────────────────────────────

def _section_citations():
    st.markdown('<div class="section-header">📚 Citation Analysis</div>', unsafe_allow_html=True)

    if not st.session_state.extracted_text:
        st.warning("Please upload a PDF first.")
        return

    analyze_citations = _get_citation_analyzer()

    col1, col2 = st.columns([4, 1])
    with col2:
        analyze_btn = st.button("🔬 Analyze Citations", type="primary", use_container_width=True)

    if analyze_btn or st.session_state.citations is None:
        with st.spinner("Analyzing citations …"):
            result = analyze_citations(st.session_state.extracted_text)
        if result["success"]:
            st.session_state.citations = result
            st.success(f"✅ {result['message']}")
        else:
            st.error(f"❌ {result['message']}")
            return

    if st.session_state.citations and st.session_state.citations.get("success"):
        cit = st.session_state.citations

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        yr = cit.get("year_range")
        for col, label, value in [
            (m1, "Total Citations",   cit["total_citations"]),
            (m2, "Most Common Year",  cit["most_common_year"] or "—"),
            (m3, "Citation Style",    cit["citation_style"].title()),
            (m4, "Year Range",        f"{yr[0]}–{yr[1]}" if yr else "—"),
        ]:
            with col:
                st.markdown(
                    f'<div class="metric-card"><h2>{value}</h2><p>{label}</p></div>',
                    unsafe_allow_html=True,
                )

        if cit.get("references_found"):
            st.success("✅ References section detected.")
        else:
            st.info("ℹ️ No explicit references header found — analysed full text.")

        # Year distribution chart
        st.markdown("#### Citation Year Distribution")
        _plot_citation_years(cit["dataframe"])

        # Year table
        if not cit["dataframe"].empty:
            with st.expander("📋 Year-by-Year Breakdown"):
                st.dataframe(
                    cit["dataframe"],
                    use_container_width=True,
                    hide_index=True,
                )


# ── Section: Research Insights ─────────────────────────────────────────────────

def _section_insights():
    st.markdown('<div class="section-header">💡 Research Insights</div>', unsafe_allow_html=True)

    if not st.session_state.extracted_text:
        st.warning("Please upload a PDF first.")
        return

    extract_insights = _get_insights_extractor()

    col1, col2 = st.columns([4, 1])
    with col2:
        insight_btn = st.button("🧠 Extract Insights", type="primary", use_container_width=True)

    if insight_btn or st.session_state.insights is None:
        with st.spinner("Extracting research insights …"):
            result = extract_insights(st.session_state.extracted_text)
        if result["success"]:
            st.session_state.insights = result
            st.success(f"✅ {result['message']}")
        else:
            st.error(f"❌ {result['message']}")
            return

    if st.session_state.insights and st.session_state.insights.get("success"):
        ins = st.session_state.insights

        fields = [
            ("🌐 Research Domain",    ins.get("domain", "N/A")),
            ("❓ Problem Statement",  ins.get("problem_statement", "N/A")),
            ("⚙️  Methodology",       ins.get("methodology", "N/A")),
            ("🗄️  Datasets Used",     ", ".join(ins.get("datasets", [])) or "Not identified"),
            ("🤖 Algorithms",         ", ".join(ins.get("algorithms", [])) or "Not identified"),
            ("📏 Evaluation Metrics", ", ".join(ins.get("metrics", [])) or "Not identified"),
            ("📈 Results",            ins.get("results", "N/A")),
        ]

        for label, value in fields:
            st.markdown(
                f"""
                <div class="insight-row">
                    <span class="insight-label">{label}</span>
                    <span class="insight-value">{value}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ── Section: Visual Analytics ──────────────────────────────────────────────────

def _section_analytics():
    st.markdown('<div class="section-header">📊 Visual Analytics Dashboard</div>', unsafe_allow_html=True)

    if not st.session_state.extracted_text:
        st.warning("Please upload a PDF first and run the analyses.")
        return

    tabs = st.tabs(["📚 Citations", "🔑 Keywords", "💡 Insights Overview"])

    with tabs[0]:
        if st.session_state.citations and st.session_state.citations.get("success"):
            _plot_citation_years(st.session_state.citations["dataframe"])
        else:
            st.info("Run Citation Analysis first.")

    with tabs[1]:
        if st.session_state.keywords and st.session_state.keywords.get("success"):
            col1, col2 = st.columns(2)
            with col1:
                _plot_keyword_frequency(st.session_state.keywords["keywords"])
            with col2:
                _plot_keyword_scores(st.session_state.keywords["keywords"])
        else:
            st.info("Run Keyword Extraction first.")

    with tabs[2]:
        if st.session_state.insights and st.session_state.insights.get("success"):
            ins = st.session_state.insights
            import plotly.graph_objects as go

            # Algorithms presence gauge
            algos = ins.get("algorithms", [])
            metrics = ins.get("metrics", [])
            datasets = ins.get("datasets", [])

            col1, col2, col3 = st.columns(3)
            for col, label, items, color in [
                (col1, "Algorithms Found", algos, "#2d5a8e"),
                (col2, "Metrics Found",    metrics, "#1e7a5f"),
                (col3, "Datasets Found",   datasets, "#7a3f1e"),
            ]:
                with col:
                    fig = go.Figure(go.Indicator(
                        mode="number+delta",
                        value=len(items),
                        title={"text": label, "font": {"size": 14}},
                        number={"font": {"color": color, "size": 48}},
                    ))
                    fig.update_layout(height=180, margin=dict(t=40, b=10))
                    st.plotly_chart(fig, use_container_width=True)

            if algos:
                st.markdown("**Detected Algorithms:**")
                st.markdown(" · ".join(f"`{a}`" for a in algos))
            if metrics:
                st.markdown("**Evaluation Metrics:**")
                st.markdown(" · ".join(f"`{m}`" for m in metrics))
        else:
            st.info("Run Research Insights extraction first.")


# ── Section: Export ────────────────────────────────────────────────────────────

def _section_export():
    st.markdown('<div class="section-header">💾 Export Results</div>', unsafe_allow_html=True)

    if not st.session_state.extracted_text:
        st.warning("Please upload a PDF and run analyses before exporting.")
        return

    from utils.exporter import (
        export_summary_txt,
        export_summary_pdf,
        export_keywords_csv,
        export_citations_csv,
    )

    fname = st.session_state.file_name or "paper"
    base  = fname.replace(".pdf", "")

    st.markdown("#### 📝 Summary Export")
    col1, col2 = st.columns(2)

    with col1:
        if st.session_state.summary and st.session_state.summary.get("success"):
            txt_bytes = export_summary_txt(
                st.session_state.summary["summary"],
                filename=fname,
                metadata={"Length": st.session_state.summary_length},
            )
            st.download_button(
                "⬇️ Download Summary (TXT)",
                data=txt_bytes,
                file_name=f"{base}_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )
        else:
            st.info("Generate a summary first.")

    with col2:
        if st.session_state.summary and st.session_state.summary.get("success"):
            try:
                pdf_bytes = export_summary_pdf(
                    st.session_state.summary["summary"],
                    filename=fname,
                    keywords=st.session_state.keywords["keywords"] if st.session_state.keywords else None,
                    insights=st.session_state.insights,
                )
                st.download_button(
                    "⬇️ Download Summary (PDF)",
                    data=pdf_bytes,
                    file_name=f"{base}_summary.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"PDF export failed: {exc}")
        else:
            st.info("Generate a summary first.")

    st.markdown("---")
    st.markdown("#### 🔑 Keywords Export")
    col3, col4 = st.columns(2)
    with col3:
        if st.session_state.keywords and st.session_state.keywords.get("success"):
            csv_bytes = export_keywords_csv(st.session_state.keywords["keywords"])
            st.download_button(
                "⬇️ Download Keywords (CSV)",
                data=csv_bytes,
                file_name=f"{base}_keywords.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.info("Extract keywords first.")

    with col4:
        if st.session_state.citations and st.session_state.citations.get("success"):
            cit_csv = export_citations_csv(st.session_state.citations)
            st.download_button(
                "⬇️ Download Citations (CSV)",
                data=cit_csv,
                file_name=f"{base}_citations.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.info("Analyse citations first.")

    # Full JSON export
    st.markdown("---")
    st.markdown("#### 📦 Full Analysis Export (JSON)")
    if any([
        st.session_state.summary,
        st.session_state.keywords,
        st.session_state.citations,
        st.session_state.insights,
    ]):
        import json

        export_data = {
            "source_file": fname,
            "summary": st.session_state.summary["summary"]
                       if st.session_state.summary else None,
            "keywords": st.session_state.keywords["keywords"]
                        if st.session_state.keywords else None,
            "citations": {
                "total": st.session_state.citations["total_citations"],
                "most_common_year": st.session_state.citations["most_common_year"],
                "style": st.session_state.citations["citation_style"],
            } if st.session_state.citations else None,
            "insights": {
                k: v for k, v in st.session_state.insights.items()
                if k not in ("success", "message", "dataframe")
            } if st.session_state.insights else None,
        }

        st.download_button(
            "⬇️ Download Full Analysis (JSON)",
            data=json.dumps(export_data, indent=2, default=str).encode("utf-8"),
            file_name=f"{base}_analysis.json",
            mime="application/json",
            use_container_width=True,
        )
    else:
        st.info("Run at least one analysis section before exporting.")


# ── Header ─────────────────────────────────────────────────────────────────────

def _render_header():
    st.markdown(
        """
        <div style='
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #2d5a8e 100%);
            border-radius: 16px;
            padding: 32px 40px;
            margin-bottom: 24px;
            color: white;
        '>
            <div style='display:flex; align-items:center; gap:16px;'>
                <span style='font-size:3rem;'>📄</span>
                <div>
                    <h1 style='margin:0; font-size:2rem; font-weight:700;'>
                        AI Research Paper Summarizer
                    </h1>
                    <p style='margin:6px 0 0 0; opacity:0.7; font-size:0.95rem;'>
                        Upload a research paper and get instant AI-powered summaries,
                        keyword extraction, citation analysis & research insights.
                    </p>
                </div>
            </div>
            <div style='display:flex; gap:20px; margin-top:20px; flex-wrap:wrap;'>
                <span style='background:rgba(255,255,255,0.15); border-radius:20px;
                             padding:4px 14px; font-size:0.8rem;'>
                    🤖 BART-large-CNN
                </span>
                <span style='background:rgba(255,255,255,0.15); border-radius:20px;
                             padding:4px 14px; font-size:0.8rem;'>
                    🔑 KeyBERT
                </span>
                <span style='background:rgba(255,255,255,0.15); border-radius:20px;
                             padding:4px 14px; font-size:0.8rem;'>
                    🧠 spaCy NLP
                </span>
                <span style='background:rgba(255,255,255,0.15); border-radius:20px;
                             padding:4px 14px; font-size:0.8rem;'>
                    📊 Plotly Charts
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    _init_state()
    _render_sidebar()
    _render_header()

    section = st.session_state.active_section

    section_map = {
        "upload":    _section_upload,
        "summary":   _section_summary,
        "keywords":  _section_keywords,
        "citations": _section_citations,
        "insights":  _section_insights,
        "analytics": _section_analytics,
        "export":    _section_export,
    }

    renderer = section_map.get(section, _section_upload)
    renderer()


if __name__ == "__main__":
    main()
