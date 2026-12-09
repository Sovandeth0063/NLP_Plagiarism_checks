"""Automated Streamlit UI tests using streamlit.testing.v1.AppTest."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

from app.ui_components import (
    DEFAULT_TWO_TEXT_SOURCE,
    DEFAULT_TWO_TEXT_SUSPECT,
    group_results_by_paragraph,
    render_highlighted_source_html,
)
from src.ingestion.preprocessor import TextPreprocessor

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "ui_streamlit.py")


def test_streamlit_ui_compares_short_pair():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    # Default pair is 1. Short Pair — Original vs. Paraphrased
    cmp_btn = next(b for b in at.button if "Compare Texts" in b.label)
    cmp_btn.click().run()
    assert not at.exception

    assert "last_report" in at.session_state
    assert "last_source_text" in at.session_state
    report = at.session_state["last_report"]
    assert report.total_sentences == 5
    assert report.counts_by_category["paraphrased"] >= 3
    assert report.overall_plagiarism_percent >= 80.0

    src_html = render_highlighted_source_html(
        report,
        at.session_state["last_source_text"],
        TextPreprocessor(),
    )
    assert "<mark" in src_html
    assert ">S1<" in src_html


def test_streamlit_ui_compares_long_pair():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    pair_box = at.selectbox[0]
    long_idx = next(i for i, opt in enumerate(pair_box.options) if "2. Long Pair" in str(opt))
    pair_box.select_index(long_idx).run()
    assert not at.exception

    cmp_btn = next(b for b in at.button if "Compare Texts" in b.label)
    cmp_btn.click().run()
    assert not at.exception

    report = at.session_state["last_report"]
    assert report.total_words >= 500
    assert report.counts_by_category["paraphrased"] >= 10

    paragraphs = group_results_by_paragraph(
        report,
        at.session_state["last_suspect_text"],
        TextPreprocessor(),
    )
    assert len(paragraphs) == 7
    assert sum(len(p) for p in paragraphs) == report.total_sentences


def test_streamlit_ui_compares_long_complex_pair():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    pair_box = at.selectbox[0]
    cplx_idx = next(i for i, opt in enumerate(pair_box.options) if "3. Long & Complex Pair" in str(opt))
    pair_box.select_index(cplx_idx).run()
    assert not at.exception

    cmp_btn = next(b for b in at.button if "Compare Texts" in b.label)
    cmp_btn.click().run()
    assert not at.exception

    report = at.session_state["last_report"]
    assert report.total_words >= 800
    assert report.counts_by_category["exact_copy"] > 0
    assert report.counts_by_category["lightly_edited"] > 0
    assert report.counts_by_category["paraphrased"] > 0
    assert report.counts_by_category["original"] > 0

    paragraphs = group_results_by_paragraph(
        report,
        at.session_state["last_suspect_text"],
        TextPreprocessor(),
    )
    assert len(paragraphs) == 8
    assert sum(len(p) for p in paragraphs) == report.total_sentences

    flagged_toggle = next(t for t in at.toggle if t.key == "doc_only_flagged")
    flagged_toggle.set_value(True).run()
    assert not at.exception


def test_streamlit_ui_user_input_benchmark_runs():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    src_area = next(ta for ta in at.text_area if ta.key == "bench_src_text")
    sus_area = next(ta for ta in at.text_area if ta.key == "bench_sus_text")
    src_area.set_value(DEFAULT_TWO_TEXT_SOURCE).run()
    sus_area.set_value(DEFAULT_TWO_TEXT_SUSPECT).run()
    assert not at.exception

    run_btn = next(b for b in at.button if b.key == "btn_run_custom_bench")
    run_btn.click().run()
    assert not at.exception

    assert "custom_bench_results" in at.session_state
    cres = at.session_state["custom_bench_results"]
    assert len(cres["methods"]) == 4
    assert cres["total_sentences"] == 4
    assert len(cres["per_sentence"]) == 4

    by_method = {m["method"]: m for m in cres["methods"]}
    assert by_method["Hybrid (VeriText)"]["flagged_sentences"] == 3
    assert by_method["Hybrid (VeriText)"]["similarity_percent"] > by_method["Shingling + Jaccard"]["similarity_percent"]
