# Enterprise Document Intelligence & RAG Platform

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg)](https://react.dev/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorStore-orange.svg)](https://www.trychroma.com/)
[![Gemini](https://img.shields.io/badge/Google%20GenAI-Gemini%203.7%20Flash-4285F4.svg)](https://ai.google.dev/)

An enterprise-focused Retrieval-Augmented Generation (RAG) prototype designed for citation-backed natural language query resolution over internal organizational policy and operational documents.

Built with **FastAPI**, **Sentence Transformers**, **ChromaDB**, **BM25 Lexical Retrieval**, **Cross-Encoder Reranking**, and **Google Gemini 3.7 Flash**, coupled with a **React 19 + Vite** web interface.

---

## 🏛 System Architecture

```
[ User PDF Upload ]
       │
       ▼
[ FastAPI Ingestion API: POST /documents/upload ]
  ├── 1. Filename sanitization (Path traversal protection)
  ├── 2. Extension validation (.pdf only)
  ├── 3. File size limit enforcement (10 MB maximum)
  ├── 4. SHA-256 duplicate content detection
  └── 5. PyMuPDF page-aware text extraction (< 20 char scanned-PDF guard)
       │
       ▼
[ Chunking Engine (RecursiveCharacterTextSplitter) ]
  ├── chunk_size = 800, chunk_overlap = 120
  └── Tracks unique chunk_id, page_number, and source filename
       │
       ▼
[ SentenceTransformer: all-MiniLM-L6-v2 ]
  └── Generates 384-dimensional normalized dense vector embeddings
       │
       ▼
[ ChromaDB Persistent Vector Store ]
  └── Persists vectors and metadata in collection "enterprise_documents"

────────────────────────────────────────────────────────────────────────────

[ User Natural Language Question: POST /query ]
       │
       ▼
[ RAGService Orchestration ]
       │
       ├─► [ Dense Semantic Search ] ──────┐
       │   (ChromaDB top_k * 2)             │
       │                                    ├──► [ Reciprocal Rank Fusion (RRF) ]
       ├─► [ Sparse Lexical Search ] ──────┘    score = Σ 1 / (60 + rank + 1)
       │   (BM25Okapi top_k)                     │
       │                                         ▼
       ├───────────────────────────────► [ Cross-Encoder Reranker (Optional) ]
       │                                 (ms-marco-MiniLM-L-6-v2 over top 15 pool)
       │                                         │
       ▼                                         ▼
[ Relevance & Distance Threshold Filter ] ◄──────┘
  └── If min(distance) > 0.95:
        Short-circuit: "I could not find this information in the provided documents."
       │
       ▼ (if distance <= 0.95)
[ Prompt Assembly with Internal Citation IDs ]
  ├── Grounding context formatted with [C1], [C2], ... tags
  ├── Strict grounding rules (<CRITICAL_RULES>) prohibiting external knowledge
  └── Untrusted context handling: XML delimiters (<context>, <user_question>) and directives to mitigate prompt injection
       │
       ▼
[ Gemini 3.7 Flash Generation ]
  └── Generates response with inline [C#] references
       │
       ▼
[ Programmatic Citation Resolution ]
  ├── Resolves internal [C#] tags to verified metadata: [Filename.pdf, Page X]
  ├── Automatically detects and strips invalid/hallucinated citation IDs
  └── Produces deduplicated source reference array
       │
       ▼
[ API JSON Response / React UI ]
```

---

## 🚀 Key Features

### 1. Document Management & Ingestion
- **Strict Ingestion Validation:** Enforces PDF file type checks, 10 MB payload limits, and filename sanitization against directory traversal.
- **SHA-256 Deduplication:** Computes hash fingerprints to reject duplicate uploads with `409 Conflict`.
- **Scanned-PDF Guard:** PyMuPDF extraction enforces minimum character thresholds (`MIN_TEXT_LENGTH = 20`) to flag image-only or scanned PDFs requiring OCR.
- **Page-Level Traceability:** Every chunk maintains its origin page number, chunk index, and source document name.

### 2. Advanced Multi-Stage Retrieval
- **Hybrid Search (Dense + Sparse):** Combines persistent dense vector similarity (`all-MiniLM-L6-v2` in ChromaDB) with an in-memory sparse keyword index (`BM25Okapi`) dynamically refreshed from ChromaDB upon document upload and deletion.
- **Reciprocal Rank Fusion (RRF):** Merges semantic and lexical candidate lists using reciprocal rank scores ($k = 60$) to balance exact terminology with conceptual meaning.
- **Cross-Encoder Reranking:** Re-scores retrieved candidate pools using `cross-encoder/ms-marco-MiniLM-L-6-v2` for high-precision passage relevance.

### 3. Grounding, Security & Verified Citations

- **Relevance-Based Rejection & Grounded Generation:** Enforces pre-generation distance thresholding ($\min(\text{distance}) \le 0.95$). If retrieved documents lack sufficient relevance, the request short-circuits with an unsupported-question fallback without consuming LLM quota. When relevant chunks are found, strict grounding rules require answers to be derived exclusively from the provided context.
- **Untrusted Context Handling:** User queries and retrieved document excerpts are isolated within XML boundary tags (`<context>`, `<user_question>`) accompanied by explicit grounding directives to mitigate indirect prompt injection and maintain context separation.
- **Programmatic Citation Resolution:** The LLM cites internal IDs (`[C1]`, `[C2]`), which the application resolves against real metadata into `[filename.pdf, Page X]`. Any out-of-bounds citation ID is detected and removed.

### 4. Interactive Interfaces
- **FastAPI REST API:** Fully documented interactive Swagger UI at `/docs`.
- **React 19 Frontend:** Clean user interface supporting PDF upload, natural language queries, and source citation cards.

---

## 📊 Evaluation & Benchmark Methodology

The system includes an automated evaluation suite ([`tests/evaluation_questions.json`](tests/evaluation_questions.json) and [`scripts/compare_retrieval.py`](scripts/compare_retrieval.py)) consisting of 20 benchmark questions (15 in-scope answerable questions and 5 out-of-scope negative probes).

### Metrics Definition
Retrieval routing accuracy is evaluated using distance threshold classification ($\min(\text{distance}) \le 0.95$):
- **Accuracy:** Proportion of queries correctly routed (accepted when answerable, rejected when out-of-scope).
- **Precision:** Proportion of accepted queries that are genuinely answerable from corpus.
- **Recall:** Proportion of answerable queries successfully retrieved within threshold.
- **F1 Score:** Harmonic mean of precision and recall.

### Verified Benchmark Performance

| Retrieval Configuration | Questions | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense Semantic Baseline** (`all-MiniLM-L6-v2`) | 20 | **95.00%** | **93.75%** | **100.00%** | **96.77%** |
| **Hybrid Search** (Dense + BM25Okapi + RRF) | 20 | **95.00%** | **93.75%** | **100.00%** | **96.77%** |
| **Hybrid + Cross-Encoder Reranker** | 20 | **95.00%** | **93.75%** | **100.00%** | **96.77%** |

*Note: Confusion matrix across 20 test queries: $\text{True Positives} = 15$, $\text{True Negatives} = 4$, $\text{False Positives} = 1$, $\text{False Negatives} = 0$. The single false positive corresponds to Question 16 (maternity leave), which is marked negative in the dataset but is present in the policy document under Section 13.*

---

## 🛠 Project Structure

```
enterprise-rag/
├── app/
│   ├── api/
│   │   └── routes.py              # FastAPI endpoints (/query, /documents)
│   ├── embeddings/
│   │   └── embedder.py            # SentenceTransformer embedding generation
│   ├── generation/
│   │   ├── llm.py                 # Gemini 3.7 Flash API client wrapper
│   │   └── prompt.py              # Grounding prompts with [C#] citation markers
│   ├── ingestion/
│   │   ├── ingestion_service.py   # PDF ingestion pipeline coordinator
│   │   ├── pdf_loader.py          # PyMuPDF text and page extraction
│   │   └── text_cleaner.py        # Text sanitization and Unicode normalization
│   ├── processing/
│   │   └── chunker.py             # Recursive character chunking engine
│   ├── retrieval/
│   │   ├── hybrid_search.py       # BM25 + ChromaDB + RRF hybrid retriever
│   │   └── reranker.py            # Cross-encoder neural reranker
│   ├── vectorstore/
│   │   └── chroma_store.py        # Persistent ChromaDB vector repository
│   ├── logging_config.py          # Structured logging setup
│   ├── main.py                    # FastAPI application initialization & CORS
│   └── rag_service.py             # Complete RAG pipeline coordinator
├── frontend/                      # React 19 + Vite web interface
├── scripts/                       # Evaluation, ingestion, and testing scripts
├── tests/
│   └── evaluation_questions.json  # 20-question benchmark dataset
├── .env.example                   # Environment variable template
├── .gitignore                     # Git exclusion rules
├── requirements.txt               # Backend dependencies
└── README.md                      # Project documentation
```

---

## ⚙️ Getting Started

### Prerequisites
- **Python 3.10 or 3.11** (Recommended for C-extension compatibility)
- **Node.js 18+** & npm (for frontend)
- **Google Gemini API Key** ([Google AI Studio](https://aistudio.google.com/))

### 1. Backend Setup

```bash
# Clone the repository
git clone https://github.com/kushkoul/enterprise-rag.git
cd enterprise-rag

# Create and activate virtual environment
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install backend dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Edit .env and insert your GEMINI_API_KEY
```

### 2. Start the FastAPI Server

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Alternative ReDoc View: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### 3. Start the React Frontend

```bash
cd frontend
npm install
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## 🧪 Running Evaluations

Run retrieval comparisons and grounding tests:

```bash
# Run 3-way retrieval evaluation (Baseline vs Hybrid vs Cross-Encoder)
python scripts/compare_retrieval.py

# Run RAG threshold evaluation on the 20-question benchmark
python scripts/evaluate_rag.py

# Run grounding, injection resistance, and citation unit tests
python scripts/test_grounding.py
```

---

## 📌 Current Limitations & Roadmap

- **Document Formats:** Currently supports PDF files. Future milestones include DOCX, PPTX, and TXT loaders.
- **Asynchronous Ingestion:** Current ingestion runs synchronously during upload. Planned integration with Celery / Redis or background worker tasks for multi-page bulk processing.
- **BM25 In-Memory Index:** The BM25 index is maintained in-memory and dynamically refreshed from ChromaDB upon document upload and deletion; persistent external lexical storage (e.g. Tantivy or Elasticsearch) is planned for large-scale distributed deployments.
- **Authentication & RBAC:** Role-based access control and tenant isolation are planned for enterprise multi-user deployment.
- **Containerization:** Planned Docker and docker-compose configurations for containerized deployment.

---

## 📄 License

This project is licensed under the Apache 2.0 License - see the [LICENSE](LICENSE) file for details.
