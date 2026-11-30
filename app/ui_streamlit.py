"""Interactive Streamlit dashboard for VeriText Hybrid Plagiarism & Paraphrase Detection."""

import html
import json
import sys
from pathlib import Path
from typing import Dict, List

import httpx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BENCHMARK_FILE,
    CORPUS_DIR,
    EMBEDDING_MODEL,
    INDEX_DIR,
    SAMPLES_DIR,
    THRESHOLDS,
    TOP_K_CANDIDATES,
)
from src.engines.hybrid_detector import HybridPlagiarismDetector
from src.engines.semantic_engine import SemanticEngine
from src.evaluation.benchmark import evaluate_benchmark
from src.ingestion.parser import extract_text_from_bytes, ingest_corpus_directory
from src.ingestion.preprocessor import TextPreprocessor
from src.schemas import MatchCategory, PlagiarismReport, SentenceMatchResult

st.set_page_config(
    page_title="VeriText — Hybrid Plagiarism & Paraphrase Checker",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORY_META: Dict[str, Dict[str, str]] = {
    MatchCategory.EXACT.value: {
        "label": "Exact Copy",
        "short": "Verbatim match",
        "bg": "#fee2e2",
        "border": "#ef4444",
        "text": "#7f1d1d",
        "pill_bg": "#dc2626",
        "icon": "🟥",
    },
    MatchCategory.EDITED.value: {
        "label": "Lightly Edited",
        "short": "Patchwork / edited",
        "bg": "#fef3c7",
        "border": "#f59e0b",
        "text": "#78350f",
        "pill_bg": "#d97706",
        "icon": "🟧",
    },
    MatchCategory.PARAPHRASED.value: {
        "label": "Paraphrased",
        "short": "Reworded meaning",
        "bg": "#ede9fe",
        "border": "#8b5cf6",
        "text": "#4c1d95",
        "pill_bg": "#7c3aed",
        "icon": "🟪",
    },
    MatchCategory.ORIGINAL.value: {
        "label": "Original",
        "short": "No match found",
        "bg": "#f8fafc",
        "border": "#cbd5e1",
        "text": "#334155",
        "pill_bg": "#16a34a",
        "icon": "🟩",
    },
}

SAMPLE_DESCRIPTIONS: Dict[str, str] = {
    "sample_mixed_essay.txt": "Mixed demo containing Exact Copy, Lightly Edited, Paraphrased, and Original sentences.",
    "sample_paraphrased_report.txt": "Heavy paraphrasing demo where keyword overlap is low but semantic meaning matches.",
    "sample_original_work.txt": "Clean control document on unrelated topics (expected ~0% plagiarism).",
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .vt-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.2rem;
            border: 1px solid #334155;
        }
        .vt-hero h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .vt-hero p {
            margin: 0.35rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.95rem;
        }
        .vt-verdict-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .vt-stat-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .vt-prose-box {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.25rem 1.35rem;
            line-height: 1.95;
            font-size: 0.98rem;
            color: #0f172a;
            max-height: 480px;
            overflow-y: auto;
        }
        .vt-sent-tag {
            font-size: 0.72rem;
            font-weight: 700;
            padding: 1px 6px;
            border-radius: 999px;
            color: #ffffff;
            margin-right: 4px;
            vertical-align: middle;
        }
        .vt-compare-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 0.92rem;
            line-height: 1.55;
            color: #0f172a;
        }
        .vt-chip {
            display: inline-block;
            background: #e0f2fe;
            color: #0369a1;
            border: 1px solid #bae6fd;
            border-radius: 999px;
            padding: 2px 9px;
            font-size: 0.76rem;
            font-weight: 600;
            margin: 2px 4px 2px 0;
        }
        .vt-legend {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 0.65rem;
            font-size: 0.82rem;
        }
        .vt-legend-item {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading VeriText hybrid IR indexes & SBERT model...")
def get_detector() -> HybridPlagiarismDetector:
    semantic = SemanticEngine(model_name=EMBEDDING_MODEL)
    if (INDEX_DIR / "metadata.json").exists():
        return HybridPlagiarismDetector.load_indexes(INDEX_DIR, semantic_engine=semantic)
    prep = TextPreprocessor()
    docs, chunks = ingest_corpus_directory(CORPUS_DIR, prep)
    detector = HybridPlagiarismDetector.build_from_chunks(
        chunks=chunks,
        documents=docs,
        preprocessor=prep,
        semantic_engine=semantic,
    )
    if chunks:
        detector.save_indexes(INDEX_DIR)
    return detector


def rebuild_local_indexes() -> None:
    get_detector.clear()
    prep = TextPreprocessor()
    docs, chunks = ingest_corpus_directory(CORPUS_DIR, prep)
    semantic = SemanticEngine(model_name=EMBEDDING_MODEL)
    detector = HybridPlagiarismDetector.build_from_chunks(
        chunks=chunks,
        documents=docs,
        preprocessor=prep,
        semantic_engine=semantic,
    )
    detector.save_indexes(INDEX_DIR)


def _risk_badge(pct: float) -> tuple[str, str, str]:
    if pct >= 50.0:
        return ("High Similarity", "#dc2626", "#fef2f2")
    if pct >= 15.0:
        return ("Moderate Similarity", "#d97706", "#fffbeb")
    if pct > 0.0:
        return ("Low Similarity", "#2563eb", "#eff6ff")
    return ("Original / Clean", "#16a34a", "#f0fdf4")


def render_verdict_summary(report: PlagiarismReport) -> None:
    label, color, bg = _risk_badge(report.overall_plagiarism_percent)
    left, right = st.columns([1.05, 1.95], gap="medium")

    with left:
        mode_tag = "From-Scratch TF-IDF" if report.mode == "from_scratch" else "Standard Hybrid IR"
        st.markdown(
            f"""
            <div class="vt-verdict-card" style="border-top: 4px solid {color};">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:0.82rem; font-weight:600; color:#64748b; text-transform:uppercase;">
                        Overall Plagiarism
                    </span>
                    <span style="background:{bg}; color:{color}; border:1px solid {color}33;
                                 padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;">
                        {label}
                    </span>
                </div>
                <div style="font-size:2.45rem; font-weight:800; color:#0f172a; margin:0.35rem 0 0.25rem 0;">
                    {report.overall_plagiarism_percent:.1f}%
                </div>
                <div style="font-size:0.85rem; color:#475569;">
                    <strong>{report.flagged_words}</strong> of <strong>{report.total_words}</strong> words flagged
                    across <strong>{report.total_sentences}</strong> sentences
                </div>
                <div style="font-size:0.78rem; color:#94a3b8; margin-top:0.5rem;">
                    Engine: {mode_tag} · {report.processing_time_ms:.1f} ms
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        c1, c2 = st.columns(2, gap="small")
        c3, c4 = st.columns(2, gap="small")
        cards = [
            (c1, MatchCategory.EXACT.value),
            (c2, MatchCategory.EDITED.value),
            (c3, MatchCategory.PARAPHRASED.value),
            (c4, MatchCategory.ORIGINAL.value),
        ]
        for col, cat_key in cards:
            meta = CATEGORY_META[cat_key]
            count = report.counts_by_category.get(cat_key, 0)
            with col:
                st.markdown(
                    f"""
                    <div class="vt-stat-card" style="border-left:4px solid {meta['border']}; margin-bottom:0.5rem;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:0.84rem; font-weight:600; color:#334155;">
                                {meta['icon']} {meta['label']}
                            </span>
                            <span style="font-size:1.35rem; font-weight:800; color:#0f172a;">{count}</span>
                        </div>
                        <div style="font-size:0.76rem; color:#64748b;">{meta['short']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_highlighted_prose(report: PlagiarismReport, only_flagged: bool) -> str:
    legend_items = []
    for cat_key in [
        MatchCategory.EXACT.value,
        MatchCategory.EDITED.value,
        MatchCategory.PARAPHRASED.value,
        MatchCategory.ORIGINAL.value,
    ]:
        meta = CATEGORY_META[cat_key]
        legend_items.append(
            f'<span class="vt-legend-item" style="background:{meta["bg"]}; color:{meta["text"]}; '
            f'border:1px solid {meta["border"]}66;">{meta["icon"]} {meta["label"]}</span>'
        )
    legend_html = f'<div class="vt-legend">{"".join(legend_items)}</div>'

    spans: List[str] = []
    for res in report.sentence_results:
        if only_flagged and res.category == MatchCategory.ORIGINAL:
            continue
        meta = CATEGORY_META[res.category.value]
        escaped = html.escape(res.suspect_text)
        tip = (
            f"S{res.sentence_index + 1} · {meta['label']} | "
            f"Jaccard {res.jaccard_score:.2f} | Lexical {res.lexical_score:.2f} | SBERT {res.semantic_score:.2f}"
        )
        if res.category == MatchCategory.ORIGINAL:
            spans.append(
                f'<span title="{html.escape(tip)}" style="color:#334155; padding:2px 3px;">'
                f'<sup style="color:#64748b; font-weight:700; margin-right:2px;">[S{res.sentence_index + 1}]</sup>'
                f'{escaped}</span>'
            )
        else:
            spans.append(
                f'<mark title="{html.escape(tip)}" style="background:{meta["bg"]}; color:{meta["text"]}; '
                f'border-bottom:2px solid {meta["border"]}; border-radius:4px; padding:2px 5px; margin:0 2px;">'
                f'<span class="vt-sent-tag" style="background:{meta["pill_bg"]};">S{res.sentence_index + 1}</span>'
                f'{escaped}</mark>'
            )

    if not spans:
        body_html = '<span style="color:#16a34a; font-weight:600;">No flagged sentences found — all content appears original.</span>'
    else:
        body_html = " ".join(spans)

    return f'{legend_html}<div class="vt-prose-box">{body_html}</div>'


def _explain_rule(res: SentenceMatchResult, thresholds: Dict[str, float]) -> str:
    if res.category == MatchCategory.EXACT:
        return (
            f"Triggered **Exact Copy**: Jaccard ({res.jaccard_score:.2f} ≥ {thresholds['exact_jaccard']:.2f}) "
            f"or TF-IDF ({res.lexical_score:.2f} ≥ {thresholds['exact_lexical']:.2f})."
        )
    if res.category == MatchCategory.EDITED:
        return (
            f"Triggered **Lightly Edited**: Moderate TF-IDF ({res.lexical_score:.2f} ≥ {thresholds['edited_lexical_min']:.2f}) "
            f"combined with high SBERT meaning ({res.semantic_score:.2f} ≥ {thresholds['edited_semantic_min']:.2f})."
        )
    if res.category == MatchCategory.PARAPHRASED:
        return (
            f"Triggered **Paraphrased**: Low lexical overlap (TF-IDF {res.lexical_score:.2f} < {thresholds['edited_lexical_min']:.2f}), "
            f"but high semantic meaning (SBERT {res.semantic_score:.2f} ≥ {thresholds['paraphrase_semantic_min']:.2f})."
        )
    return "Classified **Original**: No candidate exceeded lexical or semantic plagiarism thresholds."


def run_check_via_api(
    api_url: str,
    text: str,
    top_k: int,
    thresholds: Dict[str, float],
    use_scratch: bool,
) -> PlagiarismReport:
    endpoint = f"{api_url.rstrip('/')}/api/v1/check"
    resp = httpx.post(
        endpoint,
        json={
            "text": text,
            "top_k": top_k,
            "thresholds": thresholds,
            "use_scratch_tfidf": use_scratch,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    return PlagiarismReport(**resp.json())


def main() -> None:
    inject_custom_css()

    st.markdown(
        """
        <div class="vt-hero">
            <h1>🔍 VeriText — Hybrid Plagiarism &amp; Paraphrase Detector</h1>
            <p>
                Three-stage Information Retrieval pipeline combining <strong>MinHash/LSH</strong>,
                <strong>BM25 &amp; TF-IDF</strong>, and <strong>Sentence-BERT + FAISS</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("📚 Reference Corpus")
        backend_mode = "Local Engine"
        api_url = "http://127.0.0.1:8000"

        detector = get_detector()
        st.metric(
            "Indexed Library",
            f"{len(detector.documents)} Documents",
            f"{len(detector.chunks)} sentence chunks",
        )
        with st.expander("Browse Corpus Files"):
            doc_df = pd.DataFrame([d.model_dump() for d in detector.documents])
            if not doc_df.empty:
                clean_docs = doc_df[["filename", "file_type", "num_sentences", "word_count"]].rename(
                    columns={
                        "filename": "Document",
                        "file_type": "Type",
                        "num_sentences": "Sentences",
                        "word_count": "Words",
                    }
                )
                st.dataframe(clean_docs, width="stretch", hide_index=True)

        with st.expander("Upload New Reference File"):
            uploaded_ref = st.file_uploader(
                "Add .txt, .pdf, or .docx to library",
                type=["txt", "pdf", "docx"],
                key="ref_uploader",
            )
            if uploaded_ref is not None and st.button("Ingest & Rebuild Index", width="stretch"):
                CORPUS_DIR.mkdir(parents=True, exist_ok=True)
                (CORPUS_DIR / Path(uploaded_ref.name).name).write_bytes(uploaded_ref.getvalue())
                with st.spinner("Rebuilding LSH, TF-IDF, BM25, and FAISS indexes..."):
                    rebuild_local_indexes()
                st.success(f"Indexed '{uploaded_ref.name}'!")
                st.rerun()

        st.divider()
        st.header("⚙️ Detection Settings")
        use_scratch = st.toggle(
            "From-Scratch TF-IDF Mode",
            value=False,
            help="Educational mode: uses pure-Python TF-IDF & cosine (Lesson 5 Slides 35-36) instead of scikit-learn.",
        )
        top_k = st.slider("Top-K Candidates per Stage", min_value=3, max_value=25, value=TOP_K_CANDIDATES)

        with st.expander("Advanced Thresholds & Backend"):
            t_exact_jac = st.slider("Exact Jaccard ≥", 0.40, 0.95, float(THRESHOLDS["exact_jaccard"]), 0.05)
            t_exact_lex = st.slider("Exact Lexical TF-IDF ≥", 0.50, 0.98, float(THRESHOLDS["exact_lexical"]), 0.05)
            t_edit_lex = st.slider("Edited Lexical ≥", 0.20, 0.80, float(THRESHOLDS["edited_lexical_min"]), 0.05)
            t_edit_sem = st.slider("Edited Semantic ≥", 0.50, 0.95, float(THRESHOLDS["edited_semantic_min"]), 0.05)
            t_para_sem = st.slider("Paraphrase Semantic ≥", 0.55, 0.95, float(THRESHOLDS["paraphrase_semantic_min"]), 0.01)

            backend_mode = st.radio(
                "Execution Mode",
                ["Local Engine", "FastAPI Backend"],
                index=0,
            )
            if backend_mode == "FastAPI Backend":
                api_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")

        thresholds = {
            "exact_jaccard": t_exact_jac,
            "exact_lexical": t_exact_lex,
            "edited_lexical_min": t_edit_lex,
            "edited_semantic_min": t_edit_sem,
            "paraphrase_semantic_min": t_para_sem,
        }

    tab_check, tab_bench, tab_arch = st.tabs(
        ["📝 Plagiarism Checker", "📊 Benchmark Evaluation", "🏗️ Architecture & Rules"]
    )

    with tab_check:
        input_mode = st.radio(
            "Choose Input Method",
            ["Load Demo Sample", "Paste Suspect Text", "Upload Document"],
            horizontal=True,
            label_visibility="collapsed",
        )

        default_text = ""
        sample_files = sorted(SAMPLES_DIR.glob("*.txt")) if SAMPLES_DIR.exists() else []
        if input_mode == "Load Demo Sample" and sample_files:
            sel_col, hint_col = st.columns([1.2, 1.8], gap="medium")
            with sel_col:
                selected_sample = st.selectbox(
                    "Select a built-in demo file",
                    sample_files,
                    format_func=lambda p: p.name,
                )
            with hint_col:
                st.caption("Demo Preview Note")
                st.info(SAMPLE_DESCRIPTIONS.get(selected_sample.name, "Built-in demo text file."))
            default_text = selected_sample.read_text(encoding="utf-8")
        elif input_mode == "Upload Document":
            uploaded_suspect = st.file_uploader(
                "Upload suspect document (.txt, .pdf, .docx)",
                type=["txt", "pdf", "docx"],
                key="suspect_uploader",
            )
            if uploaded_suspect is not None:
                default_text = extract_text_from_bytes(uploaded_suspect.name, uploaded_suspect.getvalue())

        suspect_text = st.text_area(
            "Suspect Text",
            value=default_text,
            height=175,
            placeholder="Paste an essay, paragraph, or assignment here to check against the reference corpus...",
        )

        word_cnt = len(suspect_text.split()) if suspect_text.strip() else 0
        sent_cnt = len(detector.preprocessor.split_sentences(suspect_text)) if suspect_text.strip() else 0
        act_col, meta_col, dl_col = st.columns([1.2, 1.8, 1.0], vertical_alignment="center")
        with act_col:
            analyze_clicked = st.button(
                "🚀 Run Hybrid Plagiarism Check",
                type="primary",
                width="stretch",
            )
        with meta_col:
            st.caption(f"Input length: **{word_cnt} words** · **{sent_cnt} sentences**")

        if analyze_clicked:
            if not suspect_text.strip():
                st.warning("Please enter or upload some text before running the check.")
            else:
                with st.spinner("Analyzing with LSH + BM25/TF-IDF + SBERT/FAISS..."):
                    if backend_mode == "FastAPI Backend":
                        report = run_check_via_api(api_url, suspect_text, top_k, thresholds, use_scratch)
                    else:
                        report = detector.check_document(
                            suspect_text=suspect_text,
                            top_k=top_k,
                            thresholds=thresholds,
                            use_scratch_tfidf=use_scratch,
                        )
                st.session_state["last_report"] = report

        if "last_report" in st.session_state:
            report: PlagiarismReport = st.session_state["last_report"]
            with dl_col:
                st.download_button(
                    "⬇️ Export JSON",
                    data=report.model_dump_json(indent=2),
                    file_name="veritext_report.json",
                    mime="application/json",
                    width="stretch",
                )

            st.divider()
            render_verdict_summary(report)
            st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

            left_pane, right_pane = st.columns([1.35, 1.0], gap="large")

            with left_pane:
                hdr_l, hdr_r = st.columns([1.6, 1.0], vertical_alignment="center")
                with hdr_l:
                    st.subheader("Highlighted Document")
                with hdr_r:
                    only_flagged = st.toggle("Show flagged only", value=False)
                st.markdown(render_highlighted_prose(report, only_flagged), unsafe_allow_html=True)

            with right_pane:
                st.subheader("Matched Reference Sources")
                if report.top_matched_sources:
                    for src in report.top_matched_sources:
                        with st.container(border=True):
                            sc1, sc2 = st.columns([2.2, 1.0])
                            sc1.markdown(f"**📄 `{src.source_name}`**")
                            sc2.markdown(
                                f"<div style='text-align:right; font-weight:700; color:#dc2626;'>"
                                f"{src.contribution_percent:.1f}%</div>",
                                unsafe_allow_html=True,
                            )
                            st.progress(min(1.0, src.contribution_percent / 100.0))
                            st.caption(
                                f"{src.matched_sentences} sentence(s) · {src.matched_words} words · "
                                f"Max score {src.max_score:.2f}"
                            )
                else:
                    st.success("No matching reference sources exceeded plagiarism thresholds.")

                st.subheader("Sentence Inspector")
                if report.sentence_results:
                    # Default to first flagged sentence so the user sees an immediate match explanation
                    flagged_indices = [
                        i for i, r in enumerate(report.sentence_results)
                        if r.category != MatchCategory.ORIGINAL
                    ]
                    default_idx = flagged_indices[0] if flagged_indices else 0

                    selected_idx = st.selectbox(
                        "Inspect Sentence",
                        options=list(range(len(report.sentence_results))),
                        index=default_idx,
                        format_func=lambda i: (
                            f"S{i + 1} · {CATEGORY_META[report.sentence_results[i].category.value]['icon']} "
                            f"{CATEGORY_META[report.sentence_results[i].category.value]['label']} — "
                            f"{report.sentence_results[i].suspect_text[:52]}"
                            f"{'...' if len(report.sentence_results[i].suspect_text) > 52 else ''}"
                        ),
                    )
                    res = report.sentence_results[selected_idx]
                    with st.container(border=True):
                        st.markdown(_explain_rule(res, thresholds))

                        m1, m2, m3 = st.columns(3)
                        m1.metric("Jaccard", f"{res.jaccard_score:.2f}")
                        lex_title = "TF-IDF (Scratch)" if res.scratch_lexical_score is not None else "TF-IDF"
                        m2.metric(lex_title, f"{res.lexical_score:.2f}")
                        m3.metric("SBERT", f"{res.semantic_score:.2f}")

                        st.markdown("**Suspect Sentence**")
                        st.markdown(
                            f'<div class="vt-compare-card">{html.escape(res.suspect_text)}</div>',
                            unsafe_allow_html=True,
                        )
                        if res.matched_source_text:
                            st.markdown(f"**Matched Source (`{res.matched_source_name}`)**")
                            st.markdown(
                                f'<div class="vt-compare-card" style="background:#fffbeb; border-color:#fde68a;">'
                                f'{html.escape(res.matched_source_text)}</div>',
                                unsafe_allow_html=True,
                            )
                        if res.overlap_terms:
                            chips = "".join(
                                f'<span class="vt-chip">{html.escape(t)}</span>'
                                for t in res.overlap_terms
                            )
                            st.markdown(f"**Shared Stems:** {chips}", unsafe_allow_html=True)

    with tab_bench:
        st.subheader("Empirical Comparison: Lexical vs. Semantic vs. Hybrid")
        st.write(
            f"Evaluates **{BENCHMARK_FILE.name}** (60 labeled sentences across Exact Copy, Lightly Edited, "
            "Paraphrased, and same-domain Original) against the 22-document corpus."
        )
        cached_bench_path = INDEX_DIR / "benchmark_results.json"
        if st.button("▶️ Run Live Benchmark Evaluation", type="primary"):
            with st.spinner("Evaluating all 4 methods on labeled benchmark..."):
                bench_results = evaluate_benchmark(detector, BENCHMARK_FILE)
                cached_bench_path.write_text(json.dumps(bench_results, indent=2), encoding="utf-8")
                st.session_state["bench_results"] = bench_results
        elif "bench_results" not in st.session_state and cached_bench_path.exists():
            st.session_state["bench_results"] = json.loads(cached_bench_path.read_text(encoding="utf-8"))

        if "bench_results" in st.session_state:
            bres = st.session_state["bench_results"]
            hyb = next(m for m in bres["methods"] if "Hybrid" in m["method"])

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Hybrid Exact & Edited", f"{hyb['exact_recall']*100:.0f}% / {hyb['edited_recall']*100:.0f}%")
            b2.metric("Hybrid Paraphrase Recall", f"{hyb['paraphrase_recall']*100:.1f}%", "vs 13.3% TF-IDF")
            b3.metric("False Positive Rate", f"{hyb['false_positive_rate']*100:.1f}%")
            b4.metric("4-Class Accuracy", f"{bres['hybrid_4class_accuracy']*100:.1f}%")

            df_m = pd.DataFrame(bres["methods"])
            display_df = pd.DataFrame(
                {
                    "Method": df_m["method"],
                    "Exact Recall": (df_m["exact_recall"] * 100).round(1).astype(str) + "%",
                    "Edited Recall": (df_m["edited_recall"] * 100).round(1).astype(str) + "%",
                    "Paraphrase Recall": (df_m["paraphrase_recall"] * 100).round(1).astype(str) + "%",
                    "False Positive Rate": (df_m["false_positive_rate"] * 100).round(1).astype(str) + "%",
                    "Precision": (df_m["precision"] * 100).round(1).astype(str) + "%",
                    "Macro F1": (df_m["macro_f1"] * 100).round(1).astype(str) + "%",
                    "Hit@3": (df_m["hit_at_3"] * 100).round(1).astype(str) + "%",
                }
            )
            st.dataframe(display_df, width="stretch", hide_index=True)

            chart_df = df_m.set_index("method")[
                ["exact_recall", "edited_recall", "paraphrase_recall", "macro_f1"]
            ].rename(
                columns={
                    "exact_recall": "Exact Recall (%)",
                    "edited_recall": "Edited Recall (%)",
                    "paraphrase_recall": "Paraphrase Recall (%)",
                    "macro_f1": "Macro F1 (%)",
                }
            ) * 100.0
            st.bar_chart(chart_df, width="stretch")

    with tab_arch:
        st.subheader("VeriText 3-Stage Hybrid IR Architecture")
        s1, s2, s3 = st.columns(3, gap="medium")
        with s1:
            with st.container(border=True):
                st.markdown("### 1. Candidate Filter")
                st.markdown(
                    "- **MinHash + LSH (`k=3`)** catches near-duplicate phrases quickly.\n"
                    "- **BM25 (`BM25Okapi`)** retrieves top keyword matches.\n"
                    "- **FAISS (`IndexFlatIP`)** retrieves top semantic neighbors."
                )
        with s2:
            with st.container(border=True):
                st.markdown("### 2. Hybrid Scoring")
                st.markdown(
                    "- **Jaccard:** $|A \\cap B| / |A \\cup B|$ on 3-word shingles.\n"
                    "- **TF-IDF Cosine:** Weighted 1–2 gram angle comparison.\n"
                    "- **SBERT Cosine:** `all-MiniLM-L6-v2` 384-d unit vectors."
                )
        with s3:
            with st.container(border=True):
                st.markdown("### 3. Decision Fusion")
                st.markdown(
                    "- **Exact:** $S_{\\text{jac}} \\ge 0.75$ or $S_{\\text{lex}} \\ge 0.85$\n"
                    "- **Edited:** $S_{\\text{lex}} \\ge 0.42$ & $S_{\\text{sem}} \\ge 0.72$\n"
                    "- **Paraphrased:** $S_{\\text{lex}} < 0.42$ & $S_{\\text{sem}} \\ge 0.67$\n"
                    "- **Original:** Otherwise"
                )


if __name__ == "__main__":
    main()
