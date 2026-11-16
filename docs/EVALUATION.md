# Enterprise Document Intelligence & RAG Platform: Offline Evaluation Framework

This document outlines the architecture, metrics, methodologies, and operational usage of the **Offline Evaluation Framework** implemented under `evaluation/`.

---

## 1. Motivation & The RAG Triad Methodology

Deploying a RAG system to production without continuous evaluation creates significant risks of silent degradation: retrieval queries may drift, LLM responses may hallucinate outside provided context, or cost/latency may spike.

To ensure deterministic quality, our framework implements the **RAG Triad** evaluation methodology combined with classical information retrieval metrics and programmatic cost tracking:

```mermaid
flowchart TD
    subgraph QueryContext ["1. Context Relevance"]
        Q[User Inquiry] <-->|Are retrieved chunks relevant to query?| C[Retrieved Chunks]
        CR_Metrics["Precision@k, Recall@k, MRR@k, NDCG@k"]
    end

    subgraph ContextAnswer ["2. Groundedness (Faithfulness)"]
        C <-->|Is every claim in the answer backed by context?| A[Synthesized Answer]
        G_Metrics["LLM-as-a-Judge Claim Entailment (0.0 to 1.0)"]
    end

    subgraph QueryAnswer ["3. Answer Relevance"]
        Q <-->|Does the answer fully address the user inquiry?| A
        AR_Metrics["Semantic Embedding Alignment (Cosine Similarity)"]
    end
```

### Triad Evaluation Dimensions:
1. **Context Relevance:** Evaluates the retriever. Did the hybrid search engine surface the ground-truth document chunks necessary to answer the question?
2. **Groundedness (Faithfulness):** Evaluates the generator. Does the generated answer contain solely claims entailed by the retrieved context, or did the model invent information?
3. **Answer Relevance:** Evaluates the end-to-end response. Does the answer directly answer the user's specific inquiry without conversational drifting?

---

## 2. Evaluation System Architecture

The evaluation framework is decoupled from the live serving application, operating against disposable isolated storage environments to prevent mutating production ChromaDB or registry states.

```mermaid
flowchart LR
    Dataset[evaluation_questions.json] --> CLI[evaluation.cli Runner]

    subgraph IsolatedEnvironment ["Storage Isolation Layer"]
        TempChroma[("Ephemeral ChromaDB")]
        TempRegistry[("Disposable Registry")]
    end

    CLI --> IsolatedEnvironment
    IsolatedEnvironment --> RAGRunner[RAG Pipeline Runner]

    RAGRunner --> RetrievalEval[retrieval_evaluator.py<br/>MRR@k, NDCG@k, Precision, Recall]
    RAGRunner --> Judge[judge.py<br/>LLM-as-a-Judge Entailment]
    RAGRunner --> CostTracker[cost_tracker.py<br/>Token Counts & API Pricing]

    RetrievalEval --> RunStore[(run_store.py<br/>SQLite Run Storage)]
    Judge --> RunStore
    CostTracker --> RunStore

    RunStore --> Reporter[reporter.py<br/>CLI Tables & Markdown Reports]
```

### Key Modules:
- **`dataset_loader.py`**: Loads structured evaluation datasets (`evaluation_questions.json`) containing queries, expected target document IDs, ground-truth chunks, and reference answers.
- **`retrieval_evaluator.py`**: Computes ranking metrics:
  - **Precision@k:** Fraction of retrieved top-$k$ chunks that are relevant.
  - **Recall@k:** Fraction of ground-truth chunks retrieved in top-$k$.
  - **MRR@k (Mean Reciprocal Rank):** Reciprocal rank of the first relevant chunk ($1/\text{rank}$).
  - **NDCG@k (Normalized Discounted Cumulative Gain):** Measures ranking quality with logarithmic position discounting:
    $$\text{DCG}@k = \sum_{i=1}^k \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \quad \text{NDCG}@k = \frac{\text{DCG}@k}{\text{IDCG}@k}$$
- **`judge.py`**: An automated LLM judge using `gemini-3.1-flash-lite` with a deterministic prompt schema. Chunks claims from the generated answer and checks each claim for strict entailment against the context (scoring `1.0` for full entailment, `0.5` for partial, and `0.0` for hallucination). Includes disk-backed caching (`cache.py`) to minimize evaluation costs.
- **`cost_tracker.py`**: Tracks input/output token counts, execution durations (retrieval ms, rerank ms, generation ms), and calculates estimated API costs per run.
- **`run_store.py`**: SQLite database recording individual run parameters, metric vectors, question-level results, and timestamps for regression comparisons over time.
- **`storage_isolation.py`**: Context manager creating isolated temporary directories, copying test fixtures, and destroying ephemeral indexes post-run.

---

## 3. Operational Usage

The evaluation suite is operated via `python -m evaluation.cli`:

### Run Baseline Evaluation
```bash
# Execute evaluation on the default benchmark dataset
python -m evaluation.cli evaluate --dataset tests/evaluation_questions.json --top-k 4
```

### Compare Against a Previous Run
```bash
# Compare current run against a previous baseline run ID
python -m evaluation.cli compare --run-id-1 run_20261114_180000 --run-id-2 run_20261116_020000
```

### Export Markdown Evaluation Report
```bash
# Generate a formatted markdown summary
python -m evaluation.cli report --run-id run_20261116_020000 --output evaluation_report.md
```

---

## 4. Benchmark Quality Thresholds

Our automated continuous integration testing enforces the following minimum quality gates:

| Metric | Target Production Threshold | Rationale |
| :--- | :--- | :--- |
| **Groundedness Score** | $\ge 0.95$ | Maximum acceptable hallucination rate is $< 5\%$. |
| **Context Recall@4** | $\ge 0.85$ | Retriever must find the primary source passage for $\ge 85\%$ of queries. |
| **MRR@4** | $\ge 0.75$ | The most relevant evidence must rank in position 1 or 2. |
| **Answer Relevance** | $\ge 0.88$ | High semantic fidelity between question intent and synthesized answer. |
| **Citation Validity** | $100\%$ | Zero hallucinated `[C#]` tags allowed; all must resolve to real files and pages. |

---

## 5. Automated Regression Test Coverage

The platform maintains a 25-suite unit and integration test framework in `tests/`:

```text
tests/
├── test_agentic_rag.py             # LangGraph state machine, query classification, rewriting (14 tests)
├── test_auth_and_rbac.py           # Bcrypt hashing, JWT tokens, RBAC roles, tenant isolation (28 tests)
├── test_b1_2_integration.py        # Ingestion, deduplication, distance threshold checks (11 tests)
├── test_b3_5_integration.py        # Ingestion rollback guards & error translation (6 tests)
├── test_backup_restore.py          # Quiescent backup archive validation & restore guards (2 tests)
├── test_bm25_lifecycle.py          # BM25 persistence, manifest validation, atomic sync (10 tests)
├── test_citation_verifier.py       # Programmatic [C#] resolution & invalid ID stripping (5 tests)
├── test_cli.py                     # Evaluation CLI commands & report rendering (4 tests)
├── test_cost_tracker.py            # Token counting, pricing models, run latency tracking (8 tests)
├── test_document_loaders.py        # PDF, DOCX, XLSX, TXT parsers & magic bytes (12 tests)
├── test_document_versioning.py     # Revision indexing, superseding, soft delete & restore (18 tests)
├── test_evaluation_dataset.py      # Benchmark schema and question dataset validation (4 tests)
├── test_evaluation_isolation.py    # Ephemeral storage isolation during evaluation runs (5 tests)
├── test_judge.py                   # LLM-as-a-Judge entailment scoring & prompt fixtures (15 tests)
├── test_milestone_h.py             # Multi-doc selection, scoped filtering, trace events (6 tests)
├── test_n8n_automation.py          # Lifecycle webhook dispatch & health monitoring tests (8 tests)
├── test_observability_metrics.py   # Prometheus exposition format & latency histograms (3 tests)
├── test_ocr_evaluation.py          # Synthetic scanned image evaluation & OCR accuracy (6 tests)
├── test_ocr_loader.py              # Tesseract OCR fallback engine on image PDFs (8 tests)
├── test_rag_runner.py              # End-to-end evaluation runner orchestration (10 tests)
├── test_reporter.py                # Console table formatting & markdown report generator (5 tests)
├── test_retrieval_metrics.py       # Precision, Recall, MRR, NDCG calculation accuracy (10 tests)
└── test_run_store.py               # SQLite run store persistence & querying (8 tests)
```

**Overall Test Results:** **202 passed, 1 skipped, 0 failures, 0 errors** across all test suites.
