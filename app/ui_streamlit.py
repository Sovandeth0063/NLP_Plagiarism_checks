"""Minimal Dynamic Compare-Two-Texts Streamlit UI for VeriText."""

import importlib
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import ui_components as _ui_components

if not hasattr(_ui_components, "render_highlighted_source_html"):
    importlib.reload(_ui_components)

CUSTOM_CSS = _ui_components.CUSTOM_CSS
DEMO_PAIRS = _ui_components.DEMO_PAIRS
build_compact_summary_html = _ui_components.build_compact_summary_html
build_markdown_report = _ui_components.build_markdown_report
compute_document_stats = _ui_components.compute_document_stats
load_demo_pair = _ui_components.load_demo_pair
render_highlighted_document_html = _ui_components.render_highlighted_document_html
render_highlighted_source_html = _ui_components.render_highlighted_source_html
render_legend_html = _ui_components.render_legend_html

from config import EMBEDDING_MODEL, SAMPLES_DIR, THRESHOLDS, TOP_K_CANDIDATES
from src.engines import hybrid_detector as _hybrid_mod

if not hasattr(_hybrid_mod.HybridPlagiarismDetector, "build_from_source_text"):
    importlib.reload(_hybrid_mod)
HybridPlagiarismDetector = _hybrid_mod.HybridPlagiarismDetector

from src.engines.semantic_engine import SemanticEngine
from src.evaluation import benchmark as _benchmark_mod

if not hasattr(_benchmark_mod, "benchmark_custom_texts"):
    importlib.reload(_benchmark_mod)
benchmark_custom_texts = _benchmark_mod.benchmark_custom_texts
from src.ingestion.parser import extract_text_from_bytes
from src.ingestion.preprocessor import TextPreprocessor
from src.schemas import PlagiarismReport

st.set_page_config(
    page_title="VeriText — Compare Two Texts",
    page_icon="V",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading Sentence-BERT model...")
def get_shared_engines() -> tuple[SemanticEngine, TextPreprocessor]:
    """Load the shared SBERT encoder and preprocessor once (no static corpus needed)."""
    return SemanticEngine(model_name=EMBEDDING_MODEL), TextPreprocessor()


def _reset_thresholds() -> None:
    st.session_state["t_exact_jac"] = float(THRESHOLDS["exact_jaccard"])
    st.session_state["t_exact_lex"] = float(THRESHOLDS["exact_lexical"])
    st.session_state["t_edit_lex"] = float(THRESHOLDS["edited_lexical_min"])
    st.session_state["t_edit_sem"] = float(THRESHOLDS["edited_semantic_min"])
    st.session_state["t_para_sem"] = float(THRESHOLDS["paraphrase_semantic_min"])


def _render_sidebar() -> tuple[bool, int, Dict[str, float]]:
    with st.sidebar:
        st.subheader("Settings")
        use_scratch = st.toggle(
            "From-Scratch TF-IDF Mode",
            value=False,
            help="Use pure-Python TF-IDF & cosine instead of scikit-learn.",
        )
        top_k = st.slider("Top-K Candidates", 3, 25, TOP_K_CANDIDATES)

        with st.expander("Thresholds", expanded=False):
            t_exact_jac = st.slider(
                "Exact Jaccard ≥", 0.40, 0.95,
                float(st.session_state.get("t_exact_jac", THRESHOLDS["exact_jaccard"])), 0.05, key="t_exact_jac",
            )
            t_exact_lex = st.slider(
                "Exact TF-IDF ≥", 0.50, 0.98,
                float(st.session_state.get("t_exact_lex", THRESHOLDS["exact_lexical"])), 0.05, key="t_exact_lex",
            )
            t_edit_lex = st.slider(
                "Edited TF-IDF ≥", 0.20, 0.80,
                float(st.session_state.get("t_edit_lex", THRESHOLDS["edited_lexical_min"])), 0.05, key="t_edit_lex",
            )
            t_edit_sem = st.slider(
                "Edited SBERT ≥", 0.50, 0.95,
                float(st.session_state.get("t_edit_sem", THRESHOLDS["edited_semantic_min"])), 0.05, key="t_edit_sem",
            )
            t_para_sem = st.slider(
                "Paraphrase SBERT ≥", 0.55, 0.95,
                float(st.session_state.get("t_para_sem", THRESHOLDS["paraphrase_semantic_min"])), 0.01, key="t_para_sem",
            )
            st.button("Reset Defaults", on_click=_reset_thresholds, width="stretch")

        thresholds = {
            "exact_jaccard": t_exact_jac,
            "exact_lexical": t_exact_lex,
            "edited_lexical_min": t_edit_lex,
            "edited_semantic_min": t_edit_sem,
            "paraphrase_semantic_min": t_para_sem,
        }
        return use_scratch, top_k, thresholds


def _render_results(
    report: PlagiarismReport,
    source_text: Optional[str],
    suspect_text: Optional[str],
    comparison_label: str,
    preprocessor: TextPreprocessor,
) -> None:
    st.divider()

    sum_col, exp1, exp2 = st.columns([4.2, 0.75, 0.75], vertical_alignment="center")
    with sum_col:
        st.markdown(build_compact_summary_html(report, comparison_label), unsafe_allow_html=True)
    with exp1:
        st.download_button(
            "Export .md",
            data=build_markdown_report(report),
            file_name="veritext_report.md",
            mime="text/markdown",
            width="stretch",
        )
    with exp2:
        st.download_button(
            "Export JSON",
            data=report.model_dump_json(indent=2),
            file_name="veritext_report.json",
            mime="application/json",
            width="stretch",
        )

    h_left, h_right = st.columns([3.5, 1.0], vertical_alignment="center")
    with h_left:
        st.markdown("#### Highlighted Comparison")
    with h_right:
        only_flagged = st.toggle("Flagged only", value=False, key="doc_only_flagged")

    st.markdown(render_legend_html(report), unsafe_allow_html=True)

    col_orig, col_sus = st.columns(2, gap="medium")
    with col_orig:
        st.caption("Original / Source Text (matched passages tagged with matching S#)")
        src_html = render_highlighted_source_html(
            report=report,
            source_text=source_text,
            preprocessor=preprocessor,
            only_flagged=only_flagged,
        )
        st.markdown(src_html, unsafe_allow_html=True)

    with col_sus:
        st.caption("Suspect / Paraphrased Text (hover any sentence for scores)")
        sus_html = render_highlighted_document_html(
            report=report,
            suspect_text=suspect_text,
            preprocessor=preprocessor,
            only_flagged=only_flagged,
            include_legend=False,
        )
        st.markdown(sus_html, unsafe_allow_html=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    shared_semantic, preprocessor = get_shared_engines()
    use_scratch, top_k, thresholds = _render_sidebar()

    st.markdown("### VeriText — Plagiarism & Paraphrase Checker")

    tab_compare, tab_bench = st.tabs(["Compare Two Texts", "Benchmark"])

    with tab_compare:
        pair_labels = {key: label for key, label, _, _ in DEMO_PAIRS}
        selected_pair = st.selectbox(
            "Demo Sample Pair",
            options=[key for key, _, _, _ in DEMO_PAIRS],
            format_func=lambda k: pair_labels[k],
        )
        default_source, default_suspect = load_demo_pair(selected_pair, SAMPLES_DIR)
        editor_height = 260 if max(len(default_source.split()), len(default_suspect.split())) > 150 else 190

        src_col, sus_col = st.columns(2, gap="medium")
        with src_col:
            up_src = st.file_uploader(
                "Upload Original / Source (.txt, .pdf, .docx)",
                type=["txt", "pdf", "docx"],
                key="two_src_up",
            )
            src_val = (
                extract_text_from_bytes(up_src.name, up_src.getvalue())
                if up_src is not None
                else default_source
            )
            source_text = st.text_area(
                "Original / Source Text",
                value=src_val,
                height=editor_height,
                placeholder="Paste or upload the original reference text here...",
                key=f"cmp_src_{selected_pair}_{up_src.name if up_src is not None else 'demo'}",
            )

        with sus_col:
            up_sus = st.file_uploader(
                "Upload Suspect / Submitted (.txt, .pdf, .docx)",
                type=["txt", "pdf", "docx"],
                key="two_sus_up",
            )
            sus_val = (
                extract_text_from_bytes(up_sus.name, up_sus.getvalue())
                if up_sus is not None
                else default_suspect
            )
            suspect_text = st.text_area(
                "Suspect / Submitted Text",
                value=sus_val,
                height=editor_height,
                placeholder="Paste or upload the text you want to check here...",
                key=f"cmp_sus_{selected_pair}_{up_sus.name if up_sus is not None else 'demo'}",
            )

        src_stats = compute_document_stats(source_text, preprocessor)
        sus_stats = compute_document_stats(suspect_text, preprocessor)

        btn_col, meta_col = st.columns([1.2, 2.8], vertical_alignment="center")
        with btn_col:
            compare_clicked = st.button("Compare Texts", type="primary", width="stretch")
        with meta_col:
            st.caption(
                f"Source: **{src_stats['words']} words** ({src_stats['paragraphs']} para.)  ·  "
                f"Suspect: **{sus_stats['words']} words** ({sus_stats['paragraphs']} para.)"
            )

        if compare_clicked:
            if not source_text.strip() or not suspect_text.strip():
                st.warning("Please provide both Original / Source Text and Suspect / Submitted Text.")
            else:
                src_label = up_src.name if up_src is not None else "Original Source Text"
                with st.spinner("Comparing Suspect Text against Source Text..."):
                    dyn_detector = HybridPlagiarismDetector.build_from_source_text(
                        source_text=source_text,
                        source_label=src_label,
                        preprocessor=preprocessor,
                        shared_semantic=shared_semantic,
                        thresholds=thresholds,
                    )
                    report = dyn_detector.check_document(
                        suspect_text=suspect_text,
                        top_k=top_k,
                        thresholds=thresholds,
                        use_scratch_tfidf=use_scratch,
                    )
                st.session_state["last_report"] = report
                st.session_state["last_source_text"] = source_text
                st.session_state["last_suspect_text"] = suspect_text
                st.session_state["last_comparison_label"] = f"vs. {src_label}"

        if "last_report" in st.session_state:
            _render_results(
                report=st.session_state["last_report"],
                source_text=st.session_state.get("last_source_text"),
                suspect_text=st.session_state.get("last_suspect_text"),
                comparison_label=st.session_state.get("last_comparison_label", "vs. Original Source Text"),
                preprocessor=preprocessor,
            )

    with tab_bench:
        st.caption(
            "Upload or paste your own **Source** and **Suspect** text files (`.txt`, `.pdf`, `.docx`) "
            "to benchmark **Shingling + Jaccard**, **TF-IDF**, **SBERT**, and **Hybrid (VeriText)** side by side."
        )

        b_col1, b_col2 = st.columns(2, gap="medium")
        with b_col1:
            b_up_src = st.file_uploader(
                "Upload Source File (.txt, .pdf, .docx)",
                type=["txt", "pdf", "docx"],
                key="bench_src_up",
            )
            b_src_val = (
                extract_text_from_bytes(b_up_src.name, b_up_src.getvalue())
                if b_up_src is not None
                else ""
            )
            b_src_text = st.text_area(
                "Source Text",
                value=b_src_val,
                height=200,
                placeholder="Paste or upload the original source text...",
                key="bench_src_text",
            )
        with b_col2:
            b_up_sus = st.file_uploader(
                "Upload Suspect File (.txt, .pdf, .docx)",
                type=["txt", "pdf", "docx"],
                key="bench_sus_up",
            )
            b_sus_val = (
                extract_text_from_bytes(b_up_sus.name, b_up_sus.getvalue())
                if b_up_sus is not None
                else ""
            )
            b_sus_text = st.text_area(
                "Suspect Text",
                value=b_sus_val,
                height=200,
                placeholder="Paste or upload the suspect text to benchmark...",
                key="bench_sus_text",
            )

        if st.button("Run Benchmark", type="primary", key="btn_run_custom_bench"):
            if not b_src_text.strip() or not b_sus_text.strip():
                st.warning("Please provide both Source Text and Suspect Text.")
            else:
                src_name = b_up_src.name if b_up_src is not None else "Source Text"
                sus_name = b_up_sus.name if b_up_sus is not None else "Suspect Text"
                with st.spinner("Running Jaccard, TF-IDF, SBERT, and Hybrid on your text..."):
                    custom_det = HybridPlagiarismDetector.build_from_source_text(
                        source_text=b_src_text,
                        source_label=src_name,
                        preprocessor=preprocessor,
                        shared_semantic=shared_semantic,
                        thresholds=thresholds,
                    )
                    custom_res = benchmark_custom_texts(
                        detector=custom_det,
                        suspect_text=b_sus_text,
                        jaccard_cutoff=0.35,
                        tfidf_cutoff=thresholds["edited_lexical_min"],
                        sbert_cutoff=thresholds["paraphrase_semantic_min"],
                    )
                    custom_res["source_name"] = src_name
                    custom_res["suspect_name"] = sus_name
                    st.session_state["custom_bench_results"] = custom_res

        if "custom_bench_results" in st.session_state:
            cres = st.session_state["custom_bench_results"]
            st.caption(
                f"Benchmarked **{cres['suspect_name']}** ({cres['total_sentences']} sentences, "
                f"{cres['total_words']} words) against **{cres['source_name']}**"
            )
            cdf = pd.DataFrame(cres["methods"])
            cdisplay = pd.DataFrame(
                {
                    "Method": cdf["method"],
                    "Flagged Sentences": cdf["flagged_sentences"].astype(str) + " / " + cdf["total_sentences"].astype(str),
                    "Detected Similarity": cdf["similarity_percent"].astype(str) + "%",
                    "Avg Top Score": cdf["avg_score"],
                    "Runtime (ms)": cdf["latency_ms"],
                }
            )
            st.dataframe(cdisplay, width="stretch", hide_index=True)

            cchart = cdf.set_index("method")[["similarity_percent"]].rename(
                columns={"similarity_percent": "Detected Similarity (%)"}
            )
            st.bar_chart(cchart, width="stretch")

            with st.expander(f"View Per-Sentence Scores ({cres['total_sentences']} sentences)", expanded=False):
                st.dataframe(pd.DataFrame(cres["per_sentence"]), width="stretch", hide_index=True, height=300)


if __name__ == "__main__":
    main()
