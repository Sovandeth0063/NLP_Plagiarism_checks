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
from src.schemas import MatchCategory, PlagiarismReport

st.set_page_config(
    page_title="VeriText — Hybrid Plagiarism & Paraphrase Checker",
    page_icon="🔍",
    layout="wide",
)

CATEGORY_STYLES: Dict[str, Dict[str, str]] = {
    MatchCategory.EXACT.value: {
        "label": "Exact Copy",
        "bg": "#fee2e2",
        "border": "#ef4444",
        "text": "#991b1b",
        "badge_bg": "#dc2626",
    },
    MatchCategory.EDITED.value: {
        "label": "Lightly Edited",
        "bg": "#fef3c7",
        "border": "#f59e0b",
        "text": "#92400e",
        "badge_bg": "#d97706",
    },
    MatchCategory.PARAPHRASED.value: {
        "label": "Paraphrased",
        "bg": "#ede9fe",
        "border": "#8b5cf6",
        "text": "#5b21b6",
        "badge_bg": "#7c3aed",
    },
    MatchCategory.ORIGINAL.value: {
        "label": "Original",
        "bg": "#f0fdf4",
        "border": "#22c55e",
        "text": "#166534",
        "badge_bg": "#16a34a",
    },
}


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


def render_highlighted_document(report: PlagiarismReport) -> str:
    blocks: List[str] = []
    for res in report.sentence_results:
        style = CATEGORY_STYLES[res.category.value]
        escaped = html.escape(res.suspect_text)
        badge = style["label"]
        title_tip = (
            f"S{res.sentence_index + 1} | {badge} | "
            f"Jaccard={res.jaccard_score:.2f}, Lexical={res.lexical_score:.2f}, "
            f"Semantic={res.semantic_score:.2f}"
        )
        blocks.append(
            f'<span title="{html.escape(title_tip)}" style="display:inline-block; '
            f'background:{style["bg"]}; color:{style["text"]}; '
            f'border-left:4px solid {style["border"]}; padding:4px 8px; margin:4px 4px 4px 0; '
            f'border-radius:4px; line-height:1.6;">'
            f'<strong style="font-size:0.75em; background:{style["badge_bg"]}; color:#fff; '
            f'padding:1px 6px; border-radius:10px; margin-right:6px;">'
            f'S{res.sentence_index + 1} · {badge}</strong>{escaped}</span>'
        )
    return (
        '<div style="background:#ffffff; border:1px solid #e5e7eb; border-radius:10px; '
        'padding:16px; max-height:420px; overflow-y:auto;">'
        + " ".join(blocks)
        + "</div>"
    )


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
    st.title("🔍 VeriText: Hybrid Plagiarism & Paraphrase Detection")
    st.caption(
        "Three-Stage IR Pipeline (Lesson 5): MinHash/LSH + BM25/TF-IDF + Sentence-BERT (`all-MiniLM-L6-v2`) & FAISS"
    )

    with st.sidebar:
        st.header("⚙️ Configuration")
        backend_mode = st.radio(
            "Execution Mode",
            ["Local Engine (In-Process)", "FastAPI REST Backend"],
            index=0,
        )
        api_url = "http://127.0.0.1:8000"
        if backend_mode == "FastAPI REST Backend":
            api_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")

        top_k = st.slider("Top-K Candidates per Stage", min_value=3, max_value=25, value=TOP_K_CANDIDATES)
        use_scratch = st.toggle(
            "From-Scratch TF-IDF Mode (Educational FR-09)",
            value=False,
            help="Compare using the pure-Python TF-IDF & cosine implementation from Lesson 5 Slides 35-36.",
        )

        with st.expander("🎚️ Classification Thresholds"):
            t_exact_jac = st.slider("Exact Jaccard ≥", 0.40, 0.95, float(THRESHOLDS["exact_jaccard"]), 0.05)
            t_exact_lex = st.slider("Exact Lexical TF-IDF ≥", 0.50, 0.98, float(THRESHOLDS["exact_lexical"]), 0.05)
            t_edit_lex = st.slider("Edited Lexical ≥", 0.20, 0.80, float(THRESHOLDS["edited_lexical_min"]), 0.05)
            t_edit_sem = st.slider("Edited Semantic ≥", 0.50, 0.95, float(THRESHOLDS["edited_semantic_min"]), 0.05)
            t_para_sem = st.slider("Paraphrase Semantic ≥", 0.55, 0.95, float(THRESHOLDS["paraphrase_semantic_min"]), 0.02)

        thresholds = {
            "exact_jaccard": t_exact_jac,
            "exact_lexical": t_exact_lex,
            "edited_lexical_min": t_edit_lex,
            "edited_semantic_min": t_edit_sem,
            "paraphrase_semantic_min": t_para_sem,
        }

        st.divider()
        st.header("📚 Reference Corpus")
        detector = get_detector() if backend_mode == "Local Engine (In-Process)" else None
        if detector is not None:
            st.metric("Indexed Documents", len(detector.documents), f"{len(detector.chunks)} chunks")
            with st.expander("View Corpus Documents"):
                doc_df = pd.DataFrame([d.model_dump() for d in detector.documents])
                if not doc_df.empty:
                    st.dataframe(doc_df[["filename", "file_type", "num_sentences", "word_count"]], use_container_width=True)

        uploaded_ref = st.file_uploader(
            "Add Reference File (.txt, .pdf, .docx)",
            type=["txt", "pdf", "docx"],
            key="ref_uploader",
        )
        if uploaded_ref is not None and st.button("Ingest & Rebuild Index", use_container_width=True):
            if backend_mode == "FastAPI REST Backend":
                files = {"file": (uploaded_ref.name, uploaded_ref.getvalue())}
                r = httpx.post(f"{api_url.rstrip('/')}/api/v1/corpus/upload", files=files, timeout=60.0)
                r.raise_for_status()
                st.success(f"Uploaded and indexed via API: {uploaded_ref.name}")
            else:
                CORPUS_DIR.mkdir(parents=True, exist_ok=True)
                (CORPUS_DIR / Path(uploaded_ref.name).name).write_bytes(uploaded_ref.getvalue())
                with st.spinner("Rebuilding LSH, TF-IDF, BM25, and FAISS indexes..."):
                    rebuild_local_indexes()
                st.success(f"Indexed '{uploaded_ref.name}'! Reloading corpus.")
                st.rerun()

    tab_check, tab_bench, tab_arch = st.tabs(
        ["📝 Plagiarism Checker", "📊 Benchmark Evaluation", "🏗️ Architecture & Formulas"]
    )

    with tab_check:
        col_in1, col_in2 = st.columns([1, 2])
        with col_in1:
            input_source = st.radio(
                "Input Source",
                ["Load Demo Sample", "Paste Suspect Text", "Upload Suspect Document"],
            )
            sample_files = sorted(SAMPLES_DIR.glob("*.txt")) if SAMPLES_DIR.exists() else []
            selected_sample = None
            uploaded_suspect = None
            if input_source == "Load Demo Sample" and sample_files:
                selected_sample = st.selectbox(
                    "Choose Sample File",
                    sample_files,
                    format_func=lambda p: p.name,
                )
            elif input_source == "Upload Suspect Document":
                uploaded_suspect = st.file_uploader(
                    "Upload suspect file (.txt, .pdf, .docx)",
                    type=["txt", "pdf", "docx"],
                    key="suspect_uploader",
                )

        with col_in2:
            default_text = ""
            if input_source == "Load Demo Sample" and selected_sample is not None:
                default_text = selected_sample.read_text(encoding="utf-8")
            elif input_source == "Upload Suspect Document" and uploaded_suspect is not None:
                default_text = extract_text_from_bytes(uploaded_suspect.name, uploaded_suspect.getvalue())
            elif not sample_files:
                default_text = (
                    "Cosine similarity treats each document as a vector of word weights and measures the angle between two vectors. "
                    "By turning documents into weighted term vectors, cosine similarity evaluates how closely aligned their directions are. "
                    "In our independent research project, we designed a custom user interface to visualize retrieval logs clearly."
                )

            suspect_text = st.text_area(
                "Suspect Text to Analyze",
                value=default_text,
                height=190,
                placeholder="Paste suspect essay, paragraph, or assignment here...",
            )

        analyze_clicked = st.button("🚀 Run Hybrid Plagiarism Check", type="primary")

        if analyze_clicked:
            if not suspect_text.strip():
                st.warning("Please enter or upload some text before running the check.")
            else:
                with st.spinner("Running Stage 1 (LSH/BM25/FAISS) -> Stage 2 (Jaccard/TF-IDF/SBERT) -> Stage 3 (Fusion)..."):
                    if backend_mode == "FastAPI REST Backend":
                        report = run_check_via_api(api_url, suspect_text, top_k, thresholds, use_scratch)
                    else:
                        report = get_detector().check_document(
                            suspect_text=suspect_text,
                            top_k=top_k,
                            thresholds=thresholds,
                            use_scratch_tfidf=use_scratch,
                        )
                st.session_state["last_report"] = report

        if "last_report" in st.session_state:
            report: PlagiarismReport = st.session_state["last_report"]
            st.divider()
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Overall Plagiarism", f"{report.overall_plagiarism_percent:.1f}%", f"{report.flagged_words}/{report.total_words} words")
            m2.metric("Sentences", report.total_sentences)
            m3.metric("🟥 Exact Copy", report.counts_by_category.get(MatchCategory.EXACT.value, 0))
            m4.metric("🟧 Lightly Edited", report.counts_by_category.get(MatchCategory.EDITED.value, 0))
            m5.metric("🟪 Paraphrased", report.counts_by_category.get(MatchCategory.PARAPHRASED.value, 0))
            m6.metric("🟩 Original", report.counts_by_category.get(MatchCategory.ORIGINAL.value, 0), f"{report.processing_time_ms:.1f} ms")

            st.subheader("🎨 Highlighted Document Report")
            st.markdown(render_highlighted_document(report), unsafe_allow_html=True)

            if report.top_matched_sources:
                st.subheader("📑 Top Matched Reference Sources")
                src_df = pd.DataFrame([s.model_dump() for s in report.top_matched_sources])
                st.dataframe(src_df, use_container_width=True)

            st.subheader("🔎 Sentence-by-Sentence Score Breakdown & Source Attribution")
            filter_opt = st.multiselect(
                "Filter Categories",
                options=[c.value for c in MatchCategory],
                default=[c.value for c in MatchCategory],
            )
            filtered = [r for r in report.sentence_results if r.category.value in filter_opt]

            for res in filtered:
                style = CATEGORY_STYLES[res.category.value]
                header = (
                    f"S{res.sentence_index + 1} [{style['label']}] — "
                    f"Jac: {res.jaccard_score:.2f} | Lex: {res.lexical_score:.2f} | Sem: {res.semantic_score:.2f} — "
                    f"{res.suspect_text[:85]}{'...' if len(res.suspect_text) > 85 else ''}"
                )
                with st.expander(header, expanded=(res.category != MatchCategory.ORIGINAL)):
                    c_left, c_right = st.columns(2)
                    with c_left:
                        st.markdown("**Suspect Sentence**")
                        st.info(res.suspect_text)
                        if res.overlap_terms:
                            st.caption(f"Shared stemmed content terms: `{', '.join(res.overlap_terms)}`")
                    with c_right:
                        if res.matched_source_text:
                            st.markdown(f"**Matched Source:** `{res.matched_source_name}` (`{res.matched_chunk_id}`)")
                            st.warning(res.matched_source_text)
                        else:
                            st.markdown("**Matched Source**")
                            st.success("No matching plagiarized source above thresholds.")

                    s1, s2, s3 = st.columns(3)
                    s1.metric("Jaccard (k-shingles)", f"{res.jaccard_score:.3f}")
                    lex_label = "Lexical (From-Scratch TF-IDF)" if res.scratch_lexical_score is not None else "Lexical (TF-IDF Cosine)"
                    s2.metric(lex_label, f"{res.lexical_score:.3f}")
                    s3.metric("Semantic (SBERT Cosine)", f"{res.semantic_score:.3f}")

    with tab_bench:
        st.subheader("📊 Comparative Evaluation: Lexical vs. Semantic vs. Hybrid")
        st.write(
            f"Evaluates `{BENCHMARK_FILE.name}` comparing standalone **Shingling + Jaccard**, "
            "**TF-IDF + Cosine**, **SBERT Embeddings Only**, and **Hybrid (VeriText)**."
        )
        cached_bench_path = INDEX_DIR / "benchmark_results.json"
        if st.button("▶️ Run Live Benchmark Evaluation", type="primary"):
            with st.spinner("Evaluating all 4 methods on labeled dataset..."):
                bench_results = evaluate_benchmark(get_detector(), BENCHMARK_FILE)
                cached_bench_path.write_text(json.dumps(bench_results, indent=2), encoding="utf-8")
                st.session_state["bench_results"] = bench_results
        elif "bench_results" not in st.session_state and cached_bench_path.exists():
            st.session_state["bench_results"] = json.loads(cached_bench_path.read_text(encoding="utf-8"))

        if "bench_results" in st.session_state:
            bres = st.session_state["bench_results"]
            df_m = pd.DataFrame(bres["methods"])
            display_df = df_m.copy()
            for col in [
                "exact_recall", "edited_recall", "paraphrase_recall",
                "overall_recall", "false_positive_rate", "precision",
                "macro_f1", "precision_at_3", "hit_at_3",
            ]:
                display_df[col] = (display_df[col] * 100).round(1).astype(str) + "%"
            st.dataframe(display_df, use_container_width=True)

            st.markdown(
                f"**Hybrid 4-Class Category Accuracy:** `{bres['hybrid_4class_accuracy']*100:.1f}%` &nbsp;|&nbsp; "
                f"**4-Class Macro F1:** `{bres['hybrid_4class_macro_f1']*100:.1f}%`"
            )

            chart_df = df_m.set_index("method")[
                ["exact_recall", "edited_recall", "paraphrase_recall", "precision", "macro_f1"]
            ] * 100.0
            st.bar_chart(chart_df)

    with tab_arch:
        st.subheader("🏗️ VeriText 3-Stage Hybrid IR Architecture")
        st.markdown(
            """
1. **Stage 1 — Fast Candidate Retrieval (Sub-linear Filtering)**
   - **MinHash + LSH (`datasketch`)**: Hashes overlapping 3-word shingles (`k=3`, 128 permutations, seed 42) to catch near-duplicates in sub-linear time.
   - **BM25 (`BM25Okapi`)**: Inverted-index probabilistic keyword retrieval with term saturation and length normalization.
   - **FAISS (`IndexFlatIP`)**: Dense cosine nearest-neighbor lookup using `all-MiniLM-L6-v2` 384-d L2-normalized embeddings.
2. **Stage 2 — Fine-Grained Hybrid Scoring**
   - Computes **Jaccard Shingle Similarity**, **TF-IDF Cosine Similarity** (both `scikit-learn` and Lesson 5 pure-Python from-scratch modes), and **SBERT Semantic Cosine** across the union of Stage 1 candidates.
3. **Stage 3 — Rule-Based Decision Fusion & Word-Weighted Aggregation**
   - **Exact Copy:** $S_{\\text{jac}} \\ge 0.75$ or $S_{\\text{lex}} \\ge 0.85$
   - **Lightly Edited:** $0.42 \\le S_{\\text{lex}} < 0.85$ and $S_{\\text{sem}} \\ge 0.72$
   - **Paraphrased:** $S_{\\text{lex}} < 0.42$ and $S_{\\text{sem}} \\ge 0.67$
   - **Original:** Otherwise
            """
        )


if __name__ == "__main__":
    main()
