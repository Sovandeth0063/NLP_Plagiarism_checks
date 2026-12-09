"""Reusable UI styling, sample pairs, and HTML/Markdown renderers for VeriText."""

import html
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.ingestion.preprocessor import TextPreprocessor
from src.schemas import MatchCategory, PlagiarismReport, SentenceMatchResult

CATEGORY_META: Dict[str, Dict[str, str]] = {
    MatchCategory.EXACT.value: {
        "label": "Exact Copy",
        "code": "EXACT",
        "bg": "#fef2f2",
        "border": "#dc2626",
        "underline": "solid",
        "text": "#991b1b",
        "pill_bg": "#dc2626",
        "bar": "#ef4444",
    },
    MatchCategory.EDITED.value: {
        "label": "Lightly Edited",
        "code": "EDITED",
        "bg": "#fffbeb",
        "border": "#d97706",
        "underline": "dashed",
        "text": "#92400e",
        "pill_bg": "#d97706",
        "bar": "#f59e0b",
    },
    MatchCategory.PARAPHRASED.value: {
        "label": "Paraphrased",
        "code": "PARAPHRASED",
        "bg": "#f5f3ff",
        "border": "#7c3aed",
        "underline": "dotted",
        "text": "#5b21b6",
        "pill_bg": "#7c3aed",
        "bar": "#8b5cf6",
    },
    MatchCategory.ORIGINAL.value: {
        "label": "Original",
        "code": "ORIGINAL",
        "bg": "#f8fafc",
        "border": "#cbd5e1",
        "underline": "none",
        "text": "#334155",
        "pill_bg": "#059669",
        "bar": "#10b981",
    },
}

DEFAULT_TWO_TEXT_SOURCE = (
    "Cosine similarity treats each document as a vector of word weights and measures the angle between two vectors. "
    "Okapi BM25 is a probabilistic ranking function widely adopted as the default lexical scorer in Lucene, Elasticsearch, and OpenSearch. "
    "Unlike lexical scoring, dense bi-encoders recognize synonyms and paraphrases even when two sentences share zero exact words. "
    "Evaluating search quality requires comparing ranked system outputs against human relevance judgments using standardized retrieval metrics."
)

DEFAULT_TWO_TEXT_SUSPECT = (
    "Cosine similarity treats each document as a vector of word weights and measures the angle between two vectors. "
    "Okapi BM25 is a widely used probabilistic ranking formula adopted as the default scorer in Lucene, Elasticsearch, and OpenSearch. "
    "Bi-encoder models identify synonymous phrasing and reworded ideas despite having zero matching terms. "
    "Our study group met at the campus library on Thursday afternoon to plan our final presentation slides."
)

# Curated Compare-Two-Texts demo pairs: (key, label, source_file, suspect_file)
DEMO_PAIRS: List[Tuple[str, str, Optional[str], Optional[str]]] = [
    (
        "demo_1_short",
        "1. Short Pair — Original vs. Paraphrased (~95 words · 1 paragraph)",
        "1_short_original.txt",
        "1_short_paraphrased.txt",
    ),
    (
        "demo_2_long",
        "2. Long Pair — Original vs. Paraphrased (~580 words · 7 paragraphs)",
        "2_long_original.txt",
        "2_long_paraphrased.txt",
    ),
    (
        "demo_3_long_complex",
        "3. Long & Complex Pair — Original vs. Paraphrased (~860 words · 8 paragraphs)",
        "3_long_complex_original.txt",
        "3_long_complex_paraphrased.txt",
    ),
    ("custom_blank", "Custom — Blank (paste or upload your own texts)", "__BLANK__", "__BLANK__"),
]


def load_demo_pair(pair_key: str, samples_dir: Path) -> Tuple[str, str]:
    """Return (source_text, suspect_text) for the chosen demo pair key."""
    for key, _, src_file, sus_file in DEMO_PAIRS:
        if key == pair_key:
            if src_file is None and sus_file is None:
                return DEFAULT_TWO_TEXT_SOURCE, DEFAULT_TWO_TEXT_SUSPECT
            if src_file == "__BLANK__":
                return "", ""
            src_path = samples_dir / src_file
            sus_path = samples_dir / sus_file
            src_txt = src_path.read_text(encoding="utf-8") if src_path.exists() else DEFAULT_TWO_TEXT_SOURCE
            sus_txt = sus_path.read_text(encoding="utf-8") if sus_path.exists() else DEFAULT_TWO_TEXT_SUSPECT
            return src_txt, sus_txt
    return DEFAULT_TWO_TEXT_SOURCE, DEFAULT_TWO_TEXT_SUSPECT


def compute_document_stats(text: str, preprocessor: TextPreprocessor) -> Dict[str, object]:
    """Return words, sentences, paragraphs, and estimated pages."""
    if not text or not text.strip():
        return {"words": 0, "sentences": 0, "paragraphs": 0, "pages": 0.0}
    normalized = preprocessor.normalize_whitespace(text)
    paragraphs = [p for p in normalized.split("\n\n") if p.strip()]
    sentences = preprocessor.split_sentences(text)
    words = len(text.split())
    return {
        "words": words,
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
        "pages": round(words / 450.0, 1),
    }


def group_results_by_paragraph(
    report: PlagiarismReport,
    suspect_text: Optional[str],
    preprocessor: TextPreprocessor,
) -> List[List[SentenceMatchResult]]:
    """Map flat SentenceMatchResults back onto the original document's paragraph breaks."""
    results = report.sentence_results
    if not results:
        return []
    if suspect_text and suspect_text.strip():
        normalized = preprocessor.normalize_whitespace(suspect_text)
        raw_paragraphs = [p for p in normalized.split("\n\n") if p.strip()]
        counts = [len(preprocessor.split_sentences(p)) for p in raw_paragraphs]
        if sum(counts) == len(results) and len(counts) > 0:
            grouped: List[List[SentenceMatchResult]] = []
            cursor = 0
            for count in counts:
                if count > 0:
                    grouped.append(results[cursor : cursor + count])
                    cursor += count
            if grouped:
                return grouped
    if len(results) <= 8:
        return [results]
    return [results[i : i + 5] for i in range(0, len(results), 5)]


def risk_badge(pct: float) -> Tuple[str, str, str]:
    """Return (label, text_color, bg_color) for overall similarity percentage."""
    if pct >= 50.0:
        return ("High Similarity", "#b91c1c", "#fef2f2")
    if pct >= 20.0:
        return ("Moderate Similarity", "#b45309", "#fffbeb")
    if pct > 0.0:
        return ("Low Similarity", "#1d4ed8", "#eff6ff")
    return ("Original", "#047857", "#ecfdf5")


def build_compact_summary_html(report: PlagiarismReport, comparison_label: str) -> str:
    """Render one slim summary strip with overall %, stacked bar, and comparison context."""
    label, color, bg = risk_badge(report.overall_plagiarism_percent)

    word_totals = {k: 0 for k in CATEGORY_META}
    for r in report.sentence_results:
        word_totals[r.category.value] = word_totals.get(r.category.value, 0) + r.word_count
    denom = max(1, report.total_words)

    segments: List[str] = []
    for cat_key in [
        MatchCategory.EXACT.value,
        MatchCategory.EDITED.value,
        MatchCategory.PARAPHRASED.value,
        MatchCategory.ORIGINAL.value,
    ]:
        pct = (word_totals[cat_key] / denom) * 100.0
        if pct > 0.0:
            meta = CATEGORY_META[cat_key]
            segments.append(
                f'<div title="{meta["label"]}: {pct:.1f}% ({word_totals[cat_key]} words)" '
                f'style="width:{pct:.2f}%; background:{meta["bar"]}; height:100%;"></div>'
            )
    bar_html = "".join(segments) if segments else '<div style="width:100%; background:#10b981; height:100%;"></div>'

    return f"""
    <div class="vt-summary-strip" style="border-left: 4px solid {color};">
        <div class="vt-summary-main">
            <div class="vt-summary-left">
                <span class="vt-summary-pct">{report.overall_plagiarism_percent:.1f}%</span>
                <span class="vt-status-pill" style="background:{bg}; color:{color}; border:1px solid {color}44;">
                    {label}
                </span>
                <span class="vt-summary-detail">
                    <strong>{report.flagged_words}</strong> / {report.total_words} words flagged
                    · {html.escape(comparison_label)}
                </span>
            </div>
            <div class="vt-summary-time">{report.processing_time_ms:.0f} ms</div>
        </div>
        <div class="vt-stacked-bar" role="img" aria-label="Document similarity composition">
            {bar_html}
        </div>
    </div>
    """


_CATEGORY_SEVERITY: Dict[str, int] = {
    MatchCategory.ORIGINAL.value: 0,
    MatchCategory.PARAPHRASED.value: 1,
    MatchCategory.EDITED.value: 2,
    MatchCategory.EXACT.value: 3,
}


def render_legend_html(report: PlagiarismReport) -> str:
    """Render shared color-coded legend pills with counts."""
    legend_items: List[str] = []
    for cat_key in [
        MatchCategory.EXACT.value,
        MatchCategory.EDITED.value,
        MatchCategory.PARAPHRASED.value,
        MatchCategory.ORIGINAL.value,
    ]:
        meta = CATEGORY_META[cat_key]
        cnt = report.counts_by_category.get(cat_key, 0)
        underline_css = (
            f"border-bottom: 2px {meta['underline']} {meta['border']};"
            if meta["underline"] != "none"
            else ""
        )
        legend_items.append(
            f'<span class="vt-legend-item" style="background:{meta["bg"]}; color:{meta["text"]}; '
            f'border:1px solid {meta["border"]}44; {underline_css}">'
            f'<span class="vt-dot" style="background:{meta["pill_bg"]};"></span>'
            f'{meta["label"]} ({cnt})</span>'
        )
    return f'<div class="vt-legend">{"".join(legend_items)}</div>'


def render_highlighted_document_html(
    report: PlagiarismReport,
    suspect_text: Optional[str],
    preprocessor: TextPreprocessor,
    only_flagged: bool = False,
    include_legend: bool = True,
) -> str:
    """Render the clean paragraph-preserving highlighted suspect document card."""
    legend_html = render_legend_html(report) if include_legend else ""

    paragraphs = group_results_by_paragraph(report, suspect_text, preprocessor)
    para_html_blocks: List[str] = []

    for p_idx, para_sents in enumerate(paragraphs):
        spans: List[str] = []
        for res in para_sents:
            if only_flagged and res.category == MatchCategory.ORIGINAL:
                continue

            meta = CATEGORY_META[res.category.value]
            escaped = html.escape(res.suspect_text)
            tip = (
                f"S{res.sentence_index + 1} · {meta['label']} | "
                f"Jaccard {res.jaccard_score:.2f} · TF-IDF {res.lexical_score:.2f} · SBERT {res.semantic_score:.2f}"
            )

            if res.category == MatchCategory.ORIGINAL:
                spans.append(
                    f'<span class="vt-sent-original" title="{html.escape(tip)}">'
                    f'<span class="vt-sent-num">S{res.sentence_index + 1}</span>{escaped}</span>'
                )
            else:
                spans.append(
                    f'<mark class="vt-sent-mark" title="{html.escape(tip)}" '
                    f'style="background:{meta["bg"]}; color:{meta["text"]}; '
                    f'border-bottom:2px {meta["underline"]} {meta["border"]};">'
                    f'<span class="vt-sent-tag" style="background:{meta["pill_bg"]};">S{res.sentence_index + 1}</span>'
                    f'{escaped}</mark>'
                )

        if spans:
            para_html_blocks.append(
                f'<div class="vt-para-row">'
                f'<div class="vt-para-num" title="Paragraph {p_idx + 1}">¶{p_idx + 1}</div>'
                f'<p class="vt-para-text">{" ".join(spans)}</p>'
                f'</div>'
            )

    if not para_html_blocks:
        body_html = (
            '<div class="vt-empty-doc" style="color:#047857;">'
            'No flagged sentences found — all content appears original.</div>'
        )
    else:
        body_html = "".join(para_html_blocks)

    return f'{legend_html}<div class="vt-prose-box">{body_html}</div>'


def render_highlighted_source_html(
    report: PlagiarismReport,
    source_text: Optional[str],
    preprocessor: TextPreprocessor,
    only_flagged: bool = False,
) -> str:
    """Render paragraph-preserving highlighted original/source text synced to suspect S# tags."""
    if not source_text or not source_text.strip():
        return '<div class="vt-prose-box"><div class="vt-empty-doc">No source text provided.</div></div>'

    # Map source chunk_id (src_s0000, src_s0001, ...) -> list of matching SentenceMatchResults
    matches_by_src_idx: Dict[int, List[SentenceMatchResult]] = {}
    for res in report.sentence_results:
        if res.category == MatchCategory.ORIGINAL or not res.matched_chunk_id:
            continue
        cid = res.matched_chunk_id
        if cid.startswith("src_s"):
            try:
                src_idx = int(cid[5:])
                matches_by_src_idx.setdefault(src_idx, []).append(res)
            except ValueError:
                pass

    normalized = preprocessor.normalize_whitespace(source_text)
    raw_paragraphs = [p for p in normalized.split("\n\n") if p.strip()]

    para_html_blocks: List[str] = []
    sent_cursor = 0

    for p_idx, para in enumerate(raw_paragraphs):
        para_sents = preprocessor.split_sentences(para)
        spans: List[str] = []
        for sent in para_sents:
            src_idx = sent_cursor
            sent_cursor += 1
            matched = matches_by_src_idx.get(src_idx, [])
            escaped = html.escape(sent)

            if not matched:
                if only_flagged:
                    continue
                spans.append(
                    f'<span class="vt-sent-original" title="Source sentence {src_idx + 1} · Not matched">'
                    f'<span class="vt-sent-num">O{src_idx + 1}</span>{escaped}</span>'
                )
            else:
                # Choose highest-severity category among matching suspect sentences
                best = max(
                    matched,
                    key=lambda r: (
                        _CATEGORY_SEVERITY.get(r.category.value, 0),
                        max(r.jaccard_score, r.lexical_score, r.semantic_score),
                    ),
                )
                meta = CATEGORY_META[best.category.value]
                tag_text = ",".join(f"S{r.sentence_index + 1}" for r in matched)
                tip = (
                    f"Matched by {tag_text} · {meta['label']} | "
                    f"Jaccard {best.jaccard_score:.2f} · TF-IDF {best.lexical_score:.2f} · SBERT {best.semantic_score:.2f}"
                )
                spans.append(
                    f'<mark class="vt-sent-mark" title="{html.escape(tip)}" '
                    f'style="background:{meta["bg"]}; color:{meta["text"]}; '
                    f'border-bottom:2px {meta["underline"]} {meta["border"]};">'
                    f'<span class="vt-sent-tag" style="background:{meta["pill_bg"]};">{tag_text}</span>'
                    f'{escaped}</mark>'
                )

        if spans:
            para_html_blocks.append(
                f'<div class="vt-para-row">'
                f'<div class="vt-para-num" title="Paragraph {p_idx + 1}">¶{p_idx + 1}</div>'
                f'<p class="vt-para-text">{" ".join(spans)}</p>'
                f'</div>'
            )

    if not para_html_blocks:
        body_html = (
            '<div class="vt-empty-doc" style="color:#047857;">'
            'No matched passages in the original source text.</div>'
        )
    else:
        body_html = "".join(para_html_blocks)

    return f'<div class="vt-prose-box">{body_html}</div>'


def build_markdown_report(report: PlagiarismReport) -> str:
    """Export a clean human-readable Markdown plagiarism summary."""
    label, _, _ = risk_badge(report.overall_plagiarism_percent)
    lines = [
        "# VeriText Plagiarism & Paraphrase Report",
        "",
        f"- **Overall Similarity:** {report.overall_plagiarism_percent:.1f}% ({label})",
        f"- **Flagged Words:** {report.flagged_words} / {report.total_words} across {report.total_sentences} sentences",
        "",
        "## Flagged Sentences",
    ]
    flagged = [r for r in report.sentence_results if r.category != MatchCategory.ORIGINAL]
    if not flagged:
        lines.append("- No flagged sentences.")
    else:
        for r in flagged:
            cat_label = CATEGORY_META[r.category.value]["label"]
            lines.append(
                f"### S{r.sentence_index + 1} — {cat_label} "
                f"(Jaccard {r.jaccard_score:.2f} | TF-IDF {r.lexical_score:.2f} | SBERT {r.semantic_score:.2f})"
            )
            lines.append(f"- **Suspect:** {r.suspect_text}")
            if r.matched_source_text:
                lines.append(f"- **Matched Source:** {r.matched_source_text}")
            lines.append("")
    return "\n".join(lines)


CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.1rem;
    padding-bottom: 2rem;
    max-width: 1240px;
}

/* Compact Summary Strip */
.vt-summary-strip {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.75rem;
}
.vt-summary-main {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
}
.vt-summary-left {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.65rem;
}
.vt-summary-pct {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.02em;
    line-height: 1;
}
.vt-status-pill {
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
}
.vt-summary-detail {
    font-size: 0.84rem;
    color: #475569;
}
.vt-summary-time {
    font-size: 0.76rem;
    color: #64748b;
    font-variant-numeric: tabular-nums;
}
.vt-stacked-bar {
    display: flex;
    width: 100%;
    height: 7px;
    border-radius: 999px;
    overflow: hidden;
    background: #f1f5f9;
    margin-top: 0.55rem;
}

/* Highlighted Document Card */
.vt-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.65rem;
    font-size: 0.78rem;
}
.vt-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 2px 9px;
    border-radius: 6px;
    font-weight: 600;
}
.vt-dot {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
}
.vt-prose-box {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1.15rem 1.25rem;
    max-height: 620px;
    overflow-y: auto;
}
.vt-para-row {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    margin-bottom: 1.05rem;
    padding-bottom: 0.9rem;
    border-bottom: 1px solid #f1f5f9;
}
.vt-para-row:last-child {
    margin-bottom: 0;
    padding-bottom: 0;
    border-bottom: none;
}
.vt-para-num {
    font-size: 0.72rem;
    font-weight: 700;
    color: #94a3b8;
    min-width: 24px;
    padding-top: 0.35rem;
    user-select: none;
}
.vt-para-text {
    margin: 0;
    line-height: 1.9;
    font-size: 0.95rem;
    color: #1e293b;
}
.vt-sent-original {
    color: #334155;
    padding: 1px 3px;
    border-radius: 4px;
}
.vt-sent-num {
    font-size: 0.68rem;
    font-weight: 700;
    color: #94a3b8;
    margin-right: 3px;
    vertical-align: super;
}
.vt-sent-mark {
    border-radius: 4px;
    padding: 2px 5px;
    margin: 0 2px;
    box-decoration-break: clone;
    -webkit-box-decoration-break: clone;
}
.vt-sent-tag {
    font-size: 0.68rem;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 4px;
    color: #ffffff;
    margin-right: 4px;
    vertical-align: middle;
}
.vt-empty-doc {
    padding: 2rem 1rem;
    text-align: center;
    color: #475569;
    font-size: 0.9rem;
}
</style>
"""
