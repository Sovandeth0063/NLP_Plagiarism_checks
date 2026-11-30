"""Automated Streamlit UI tests using streamlit.testing.v1.AppTest."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "ui_streamlit.py")


def test_streamlit_ui_renders_and_checks_sample():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    # Default mode loads sample_mixed_essay.txt; click Run Hybrid Plagiarism Check
    run_btn = next(b for b in at.button if "Run Hybrid Plagiarism Check" in b.label)
    run_btn.click().run()
    assert not at.exception

    # Report should be stored in session_state with all 4 categories in sample_mixed_essay.txt
    assert "last_report" in at.session_state
    report = at.session_state["last_report"]
    assert report.total_sentences == 5
    assert report.counts_by_category["exact_copy"] == 2
    assert report.counts_by_category["lightly_edited"] == 1
    assert report.counts_by_category["paraphrased"] == 1
    assert report.counts_by_category["original"] == 1
    assert report.overall_plagiarism_percent > 0.0


def test_streamlit_ui_benchmark_tab_renders():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    # Cached benchmark_results.json should load cleanly into session_state
    assert "bench_results" in at.session_state
    bench = at.session_state["bench_results"]
    assert bench["total_cases"] == 60
    assert len(bench["methods"]) == 4
