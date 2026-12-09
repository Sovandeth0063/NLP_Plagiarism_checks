# VeriText: Hybrid Plagiarism & Paraphrase Detection System

**Course Context:** Natural Language Processing — Chapter 5: Text Similarity and Information Retrieval

**VeriText** is a three-stage hybrid Information Retrieval (IR) plagiarism and paraphrase checker. It compares suspect text with a supplied source text or file to detect **verbatim copying**, **lightly edited / patchwork text**, and **semantic paraphrases**, while providing sentence-level attribution, score breakdowns, a FastAPI REST backend, and an interactive Streamlit dashboard.

---

## Why Hybrid Retrieval?

Traditional plagiarism detectors rely on exact keyword or $n$-gram overlap (Shingling/Jaccard, TF-IDF), which completely miss paraphrased passages when authors swap synonyms or restructure sentences. Conversely, running neural embeddings pairwise across every sentence in a large corpus scales poorly ($O(N^2)$) and lacks exact token attribution.

VeriText resolves both limitations using a **3-stage hybrid IR pipeline**:

1. **Stage 1 — Fast Candidate Filtering (Sub-linear Retrieval)**
   - **k-Shingling + MinHash LSH (`src/engines/shingling_lsh.py`)**: Hashes 3-word overlapping shingles (`k=3`, 128 permutations, seed `42`) via `datasketch` to surface near-duplicates.
   - **BM25 (`src/engines/lexical_engine.py`)**: Inverted-index probabilistic keyword retrieval (`BM25Okapi`) with term-frequency saturation and document length normalization.
   - **FAISS Dense Search (`src/engines/semantic_engine.py`)**: `all-MiniLM-L6-v2` L2-normalized 384-d embeddings indexed with `faiss.IndexFlatIP`.

2. **Stage 2 — Fine-Grained Hybrid Scoring**
   - Scores the union of Stage 1 candidate chunks using:
     - **Jaccard Similarity** on $k$-word shingles
     - **TF-IDF Cosine Similarity** (both `scikit-learn` `ngram_range=(1, 2)` and a pure-Python from-scratch reference mode from Lesson 5 Slides 35–36)
     - **SBERT Semantic Cosine Similarity**

3. **Stage 3 — Rule-Based Decision Fusion & Word-Weighted Aggregation (`src/engines/hybrid_detector.py`)**
   - Applies the classification rules below in order.
   - Computes word-weighted overall plagiarism percentage, top matched source attribution, and overlapping content terms.

### How Similarity Results Are Classified

The detector compares shingle overlap (Jaccard), lexical similarity (TF-IDF), and semantic similarity (SBERT). It applies these rules in order, so the first matching category wins:

- **Exact Copy (Red):** Jaccard $\ge 0.75$ or TF-IDF $\ge 0.85$ — indicates a near-verbatim match.
- **Lightly Edited (Amber):** TF-IDF $\ge 0.42$ and $< 0.85$, and SBERT $\ge 0.72$ — indicates substantial wording overlap with some edits.
- **Paraphrased (Purple):** If neither rule above matched and SBERT $\ge 0.67$ — indicates a semantic match. This can also apply when TF-IDF is $\ge 0.42$ but SBERT is below $0.72$.
- **Original (Plain):** None of the rules above matched.

---

## Demo Evaluation

Run `python scripts/run_eval.py` to compare the three bundled source/suspect pairs in `data/samples/` using Jaccard, TF-IDF, SBERT, and the hybrid detector. The script prints per-method results; it does not require a prebuilt corpus index.

---

## Repository Structure

```text
veritext-plagiarism-checker/
├── config.py                      # Paths, retrieval hyperparameters, calibrated thresholds
├── pyproject.toml                 # Pytest & Ruff settings
├── requirements.txt               # Python dependencies
├── README.md
├── app/
│   ├── api.py                     # FastAPI v2 source/suspect comparison API
│   ├── ui_components.py           # Shared Streamlit components
│   └── ui_streamlit.py            # Interactive Streamlit dashboard
├── data/
│   └── samples/                   # Three bundled source/suspect pairs
├── scripts/
│   └── run_eval.py                # Compare the bundled source/suspect pairs
├── src/
│   ├── schemas.py                 # Pydantic request/response/report schemas
│   ├── ingestion/
│   │   ├── parser.py              # Text extraction for .txt, .pdf, .docx
│   │   └── preprocessor.py        # Consistent tokenize, lowercase, stopwords, PorterStemmer
│   ├── engines/
│   │   ├── shingling_lsh.py       # k-shingling, Jaccard, MinHash + LSH
│   │   ├── lexical_engine.py      # sklearn TF-IDF, BM25Okapi, pure-Python from-scratch TF-IDF
│   │   ├── semantic_engine.py     # Sentence-BERT (all-MiniLM-L6-v2) + FAISS IndexFlatIP
│   │   └── hybrid_detector.py     # Stage 1 -> Stage 2 -> Stage 3 detector
│   └── evaluation/
│       └── benchmark.py           # Precision, Recall, Macro F1, FPR, Precision@3, Hit@3
└── tests/
    ├── test_preprocessor.py       # Case insensitivity, stopwords, stemming, abbreviations
    ├── test_lexical_scratch.py    # Worked cosine math, zero-vector/OOV guards, BM25
    ├── test_hybrid_pipeline.py    # Exact, edited, paraphrase gap, short sentence, scratch mode
    ├── test_parser_and_api.py     # .txt/.docx/.pdf parsing and FastAPI endpoint tests
    └── test_ui_streamlit.py       # Automated Streamlit AppTest UI tests
```

---

## Quickstart

### 1. Environment Setup
Requires Python 3.10+.
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Demo Comparisons
Compares the three bundled source/suspect sample pairs:
```powershell
python scripts/run_eval.py
```

### 3. Run Automated Tests (Including UI & API)
```powershell
pytest
# Or run only the automated Streamlit UI tests:
pytest tests/test_ui_streamlit.py
```

### 4. Launch the Interactive Streamlit Dashboard
```powershell
streamlit run app/ui_streamlit.py
```
Features:
- Paste text, pick a sample from `data/samples/`, or upload `.txt`/`.pdf`/`.docx` suspect files
- Color-coded sentence highlights (**Exact Copy**, **Lightly Edited**, **Paraphrased**, **Original**)
- Side-by-side source attribution & score breakdowns (`Jaccard`, `TF-IDF`, `SBERT`)
- Educational toggle for **From-Scratch TF-IDF Mode**
- Live **Reference Corpus Upload** & **Benchmark Comparison Tab**

### 5. (Optional) Launch the FastAPI Backend
```powershell
uvicorn app.api:app --reload --port 8000
```
Open Swagger docs at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v2/health` | Check service status and embedding model |
| `POST` | `/api/v2/compare` | Compare source and suspect text or files |
| `POST` | `/api/v2/benchmark` | Compare retrieval methods for source and suspect input |

The dynamic source/suspect API uses version 2 because its request contract differs from the retired corpus-based v1 API. For `/api/v2/compare`, send `source_text` and `suspect_text` in JSON, or `source_file` and `suspect_file` as multipart form fields.
