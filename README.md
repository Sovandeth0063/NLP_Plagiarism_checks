# VeriText: Hybrid Plagiarism & Paraphrase Detection System

**Course Context:** Natural Language Processing — Chapter 5: Text Similarity and Information Retrieval

**VeriText** is a complete three-stage hybrid Information Retrieval (IR) plagiarism and paraphrase checker. It detects **verbatim copying**, **lightly edited / patchwork text**, and **semantic paraphrases** against a local reference corpus (`.txt`, `.pdf`, `.docx`), while providing sentence-level attribution, score breakdowns, a FastAPI REST backend, and an interactive Streamlit dashboard.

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
   - **Exact Copy:** $S_{\text{jac}} \ge 0.75$ or $S_{\text{lex}} \ge 0.85$
   - **Lightly Edited:** $0.42 \le S_{\text{lex}} < 0.85$ and $S_{\text{sem}} \ge 0.72$
   - **Paraphrased:** $S_{\text{lex}} < 0.42$ and $S_{\text{sem}} \ge 0.67$
   - **Original:** Otherwise
   - Computes word-weighted overall plagiarism percentage, top matched source attribution, and overlapping content terms.

---

## Empirical Benchmark Results (60 Labeled Sentences)

Evaluated on `data/benchmark/labeled_dataset.json` (15 Exact Copy, 15 Lightly Edited, 15 Paraphrased, 15 same-domain Original) against the 22-document corpus (106 chunks across `.txt`, `.docx`, `.pdf`):

| Detection Method | Exact Recall | Edited Recall | Paraphrase Recall | FPR | Precision | Overall Recall | Macro F1 | P@3 | Hit@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shingling + Jaccard | 100.0% | 6.7% | 0.0% | 0.0% | 100.0% | 35.6% | 51.6% | 26.7% | 73.3% |
| TF-IDF + Cosine | 100.0% | 100.0% | 13.3% | 0.0% | 100.0% | 71.1% | 76.4% | 52.6% | 100.0% |
| SBERT Embeddings Only | 100.0% | 100.0% | 93.3% | 0.0% | 100.0% | 97.8% | 97.8% | 54.8% | 100.0% |
| **Hybrid (VeriText)** | **100.0%** | **100.0%** | **93.3%** | **0.0%** | **100.0%** | **97.8%** | **97.8%** | **54.8%** | **100.0%** |

- **Hybrid 4-Class Exact Category Accuracy:** `96.7%`
- **Hybrid 4-Class Macro F1:** `96.6%`
- **CPU Inference Latency:** `1.11s` for a 1,068-word (60-sentence) suspect document.

---

## Repository Structure

```text
veritext-plagiarism-checker/
├── config.py                      # Paths, retrieval hyperparameters, calibrated thresholds
├── pyproject.toml                 # Pytest & Ruff settings
├── requirements.txt               # Python dependencies
├── README.md
├── app/
│   ├── api.py                     # FastAPI REST backend
│   └── ui_streamlit.py            # Interactive Streamlit dashboard
├── data/
│   ├── corpus/                    # 22 reference files (18 .txt, 2 .docx, 2 .pdf)
│   ├── samples/                   # Sample suspect files for live demo
│   ├── benchmark/
│   │   └── labeled_dataset.json   # 60 labeled test sentences
│   └── index_store/               # Persisted LSH, TF-IDF/BM25, and FAISS indexes
├── scripts/
│   ├── build_index.py             # Ingest data/corpus/ and persist indexes
│   └── run_eval.py                # Benchmark Jaccard, TF-IDF, SBERT, and Hybrid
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
    └── test_ui_streamlit.py       # Automated Streamlit AppTest UI & benchmark tab tests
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

### 2. Build Corpus Indexes
Ingests all `.txt`, `.pdf`, and `.docx` files in `data/corpus/` and persists the LSH, lexical, and FAISS indexes to `data/index_store/`:
```powershell
python scripts/build_index.py
```

### 3. Run Benchmark Evaluation
```powershell
python scripts/run_eval.py
```

### 4. Run Automated Tests (Including UI & API)
```powershell
pytest
# Or run only the automated Streamlit UI tests:
pytest tests/test_ui_streamlit.py
```

### 5. Launch the Interactive Streamlit Dashboard
```powershell
streamlit run app/ui_streamlit.py
```
Features:
- Paste text, pick a sample from `data/samples/`, or upload `.txt`/`.pdf`/`.docx` suspect files
- Color-coded sentence highlights (**Exact Copy**, **Lightly Edited**, **Paraphrased**, **Original**)
- Side-by-side source attribution & score breakdowns (`Jaccard`, `TF-IDF`, `SBERT`)
- Educational toggle for **From-Scratch TF-IDF Mode**
- Live **Reference Corpus Upload** & **Benchmark Comparison Tab**

### 6. (Optional) Launch the FastAPI Backend
```powershell
uvicorn app.api:app --reload --port 8000
```
Open Swagger docs at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Check index status, document/chunk count, embedding model |
| `GET` | `/api/v1/corpus/list` | List all indexed reference documents |
| `POST` | `/api/v1/corpus/upload` | Upload `.txt`/`.pdf`/`.docx` reference file and rebuild indexes |
| `DELETE` | `/api/v1/corpus/{doc_id}` | Remove reference document and rebuild indexes |
| `POST` | `/api/v1/check` | Check suspect text (JSON) or file (`multipart/form-data`) |
| `POST` | `/api/v1/check/file` | Typed file upload endpoint for Swagger UI |
