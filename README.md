# Enterprise Document Intelligence & RAG Platform

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg)](https://react.dev/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorStore-orange.svg)](https://www.trychroma.com/)
[![Google GenAI](https://img.shields.io/badge/Google%20GenAI-Gemini%20Flash-4285F4.svg)](https://ai.google.dev/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

An enterprise-focused Retrieval-Augmented Generation (RAG) prototype designed for verifiable, citation-backed natural language query resolution over internal organizational policy and operational PDF documents.

Built with **Python 3.14**, **FastAPI**, **Sentence Transformers**, **ChromaDB**, **Rank-BM25**, **Cross-Encoder Reranking**, and **Google Gemini** (`gemini-3.1-flash-lite`), alongside a **React 19 + Vite** web interface and an orchestrated **Docker Compose** container stack.

> [!NOTE]
> Detailed technical specifications, pipeline diagrams, and component interactions are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 📖 Problem Statement & Overview

Enterprise operational knowledge (HR policies, travel manuals, standard operating procedures, compliance guides) is typically stored in lengthy, dense PDF documents. Finding answers to specific questions often requires tedious manual searching across multiple files.

Traditional search solutions present significant trade-offs:
- **Lexical keyword search:** Fails when questions use synonyms or natural phrasing differing from document text.
- **Pure LLM answering (without RAG):** Prone to hallucinations, lacks verifiable source attribution, and cannot answer questions accurately based on private internal organizational policies not present in its training data.
- **Basic vector search:** Struggles with exact terminology, clause numbers, acronyms, or specific organizational names.

**The Solution:** This platform implements a hybrid, multi-stage RAG architecture:
1. **Hybrid Retrieval:** Fuses dense semantic embeddings (`all-MiniLM-L6-v2` in ChromaDB) with sparse lexical search (`BM25Okapi`) via Reciprocal Rank Fusion (RRF, $k=60$).
2. **Relevance Gating:** Applies a cosine distance threshold ($\min(\text{distance}) \le 0.95$) that refuses out-of-scope questions deterministically without burning LLM API quota.
3. **Strict Grounding:** Restricts LLM generation exclusively to the provided context chunks.
4. **Verifiable Citations:** Replaces internal citation tokens programmatically with validated `[Document.pdf, Page X]` citations, stripping any hallucinated citation references.

---

## 🏛 System Architecture

```
[ User PDF Upload ]
       │
       ▼
[ FastAPI Ingestion Engine: POST /documents/upload ]
  ├── 1. Filename sanitization (Path traversal protection via Path.name)
  ├── 2. Extension validation (.pdf only)
  ├── 3. Binary header check (Validate %PDF- magic bytes & BOM)
  ├── 4. Payload size limit enforcement (10 MB maximum)
  ├── 5. SHA-256 content deduplication (409 Conflict if duplicate)
  └── 6. PyMuPDF page-aware text extraction (< 20 char scanned-PDF guard)
       │
       ▼
[ Chunking Engine (RecursiveCharacterTextSplitter) ]
  ├── chunk_size = 800 chars, chunk_overlap = 120 chars
  └── Tracks unique chunk_id, page_number, and source filename
       │
       ▼
[ Dense Embedder: all-MiniLM-L6-v2 (CPU-only PyTorch) ]
  └── Generates normalized 384-dimensional dense vectors
       │
       ▼
[ ChromaDB Persistent Vector Store ]
  └── Persists vectors and metadata in collection "enterprise_documents"
       │
       ▼
[ Document Registry & Atomic BM25 Refresh ]
  └── Updates document_registry.json and rebuilds in-memory BM25Okapi index

────────────────────────────────────────────────────────────────────────────

[ User Natural Language Question: POST /query ]
       │
       ▼
[ RAGService Orchestration ]
       │
       ├─► [ Dense Semantic Search ] ──────┐
       │   (ChromaDB top_k * 2)             │
       │                                    ├──► [ Reciprocal Rank Fusion (RRF) ]
       ├─► [ Sparse Lexical Search ] ──────┘    score = Σ 1 / (60 + rank)
       │   (BM25Okapi in-memory index)           │
       │                                         ▼
       ├───────────────────────────────► [ Cross-Encoder Reranker (Optional) ]
       │                                 (ms-marco-MiniLM-L-6-v2 over top pool)
       │                                         │
       ▼                                         ▼
[ Relevance Distance Threshold Filter ] ◄────────┘
  └── If min(distance) > 0.95:
        Short-circuit: "I could not find this information in the provided documents."
       │
       ▼ (if distance <= 0.95)
[ Prompt Assembly with Internal Citation IDs ]
  ├── Grounding context formatted with [C1], [C2], ... tags
  ├── Strict grounding rules (<CRITICAL_RULES>) prohibiting external knowledge
  └── Boundary delimiter sanitization (<context>, <user_question>)
       │
       ▼
[ Google Gemini LLM Generation ]
  └── Generates response with inline [C#] references (gemini-3.1-flash-lite)
       │
       ▼
[ Programmatic Citation Resolution ]
  ├── Resolves internal [C#] tags to verified metadata: [Filename.pdf, Page X]
  ├── Detects and automatically strips invalid/hallucinated citation IDs
  └── Produces deduplicated source reference array
       │
       ▼
[ React 19 Frontend / REST JSON Response ]
```

---

## 🚀 Key Features

### 1. Document Management & Ingestion
- **Multi-Layer Upload Validation:** Enforces `.pdf` extension validation, binary `%PDF-` magic-byte checking on chunk 0, 10 MB payload limits, and path traversal sanitization (`Path(filename).name`). Aborted or malformed uploads are immediately unlinked from disk.
- **SHA-256 Deduplication:** Fingerprints uploaded files against `document_registry.json`, rejecting duplicates with `409 Conflict`.
- **Scanned-PDF Guard:** PyMuPDF extraction verifies that extracted text exceeds minimum character thresholds (`MIN_TEXT_LENGTH = 20` chars/page), rejecting image-only scanned PDFs that require OCR.
- **Page-Level Traceability:** Every chunk preserves source document name, page number, and unique chunk identifier.
- **Cascading Deletion:** `DELETE /documents/{filename}` removes the raw PDF from disk, purges associated chunks from ChromaDB, updates the registry, and triggers an atomic rebuild of the BM25 index.

### 2. Multi-Stage Hybrid Retrieval
- **Dense + Sparse Hybrid Search:** Combines persistent vector search (`all-MiniLM-L6-v2` in ChromaDB) with an in-memory keyword index (`BM25Okapi`).
- **Reciprocal Rank Fusion (RRF):** Fuses semantic and lexical candidate rankings using RRF ($k = 60$) to capture conceptual synonyms while preserving exact policy codes and terminology.
- **Fail-Safe Retrieval Fallback:** If the BM25 index is uninitialized or invalidated, the retriever automatically falls back to dense semantic search without query interruptions.
- **Cross-Encoder Neural Reranking:** Supports optional cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) over retrieved candidates for high-precision query-passage joint attention.

### 3. Grounding, Security & Verified Citations
- **Relevance Gate ($\min(\text{distance}) \le 0.95$):** Out-of-scope questions short-circuit before LLM generation, saving API costs and eliminating hallucinations on unsupported topics.
- **Programmatic Citation Resolution:** The LLM references internal IDs (`[C1]`, `[C2]`), which the application replaces with verified `[filename.pdf, Page X]` strings. Hallucinated or out-of-range IDs are automatically detected and stripped.
- **Delimiter Hardening:** XML boundary tags (`<user_question>`, `<context>`, `<critical_rules>`) are escaped to safe entities (`&lt;...&gt;`) to mitigate structural prompt tag injection attempts.
- **CORS Hardening:** Configurable via `CORS_ORIGINS` environment variable, strictly prohibiting wildcard (`*`) origins when credentials are enabled.

### 4. Interactive Web Interface (React 19)
- **Upload Progress Feedback:** Real-time feedback displaying uploaded filename, processed page count, and chunks created.
- **Document Management:** Total indexed document count badge, human-readable file sizes, refresh control, empty state guidance, and delete confirmation with loading state.
- **Citation-Tagged Answers:** Inline citation highlights in answer text.
- **Source Classification:** Visually distinguishes **Cited Sources** (green badge for sources referenced in the answer) from **Retrieved Sources (Context)** (grey badge for passages retrieved by search but not cited in the answer).

---

## 💻 User Interface & Screenshots

> [!NOTE]
> Visual interface mockups representing the running React 19 web application:

### Document Management & Upload View
```
┌────────────────────────────────────────────────────────────────────────┐
│ Enterprise Document Intelligence & RAG Platform                        │
│ Grounded, citation-backed answers over internal organizational policies│
├──────────────────────────────────┬─────────────────────────────────────┤
│ 📄 Document Management (3)       │ 💬 Enterprise Policy Query          │
├──────────────────────────────────┼─────────────────────────────────────┤
│ [ Select PDF File ] [ Upload ]   │ [ Ask a question about policies... ]│
│                                  │                                     │
│ Indexed Documents:               │ [ Submit Query ]                    │
│ • Leanworx-Leave-Policy.pdf      │                                     │
│   494.2 KB | [ Delete ]          │                                     │
│ • HR-Policy-Manual-Template.pdf  │                                     │
│   1.8 MB | [ Delete ]            │                                     │
│ • 04-Policy-Manual-Apr-2016.pdf  │                                     │
│   329.7 KB | [ Delete ]          │                                     │
└──────────────────────────────────┴─────────────────────────────────────┘
```

### Query & Grounded Answer View
```
┌────────────────────────────────────────────────────────────────────────┐
│ 💬 Enterprise Policy Query                                             │
├────────────────────────────────────────────────────────────────────────┤
│ Question: What is the annual leave entitlement for full-time staff?    │
│                                                                        │
│ Generated Answer:                                                      │
│ Full-time employees are entitled to 21 working days of paid annual     │
│ leave per calendar year [Leanworx-Leave-Policy.pdf, Page 4]. Leave      │
│ accrues on a monthly basis from the commencement date.                 │
│                                                                        │
│ Sources (2 retrieved):                                                 │
│ ┌────────────────────────────────────────────────────────────────────┐ │
│ │ 🟢 CITED SOURCE                                                    │ │
│ │ Leanworx-Leave-Policy.pdf — Page 4 (Distance: 0.2814)              │ │
│ └────────────────────────────────────────────────────────────────────┘ │
│ ┌────────────────────────────────────────────────────────────────────┐ │
│ │ ⚪ RETRIEVED SOURCE (CONTEXT)                                      │ │
│ │ HR-Policy-Manual-Template.pdf — Page 12 (Distance: 0.6120)         │ │
│ └────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🛠 Technology Stack

| Domain | Technology | Version / Specification | Purpose |
| :--- | :--- | :--- | :--- |
| **Language Runtime** | Python | **3.14** (Required baseline) | Backend application runtime |
| **Web Framework** | FastAPI | 0.115+ | High-performance ASGI REST API |
| **ASGI Server** | Uvicorn | Standard | Asynchronous HTTP server |
| **PDF Extraction** | PyMuPDF (`fitz`) | 1.25+ | Fast page-aware PDF text extraction |
| **Text Chunking** | LangChain Text Splitters | 0.3+ | Recursive character boundary splitting |
| **Dense Embeddings** | Sentence Transformers | `all-MiniLM-L6-v2` | 384-dimensional dense vectors (CPU) |
| **Vector Database** | ChromaDB | 0.6+ (`PersistentClient`) | Persistent cosine vector collection |
| **Sparse Retrieval** | Rank-BM25 | `BM25Okapi` | In-memory lexical keyword indexing |
| **Reranker** | Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Neural query-passage cross-attention |
| **Generative LLM** | Google GenAI SDK | `gemini-3.1-flash-lite` | Grounded answer generation |
| **Frontend UI** | React | 19.x + Vite 6.x | Single-Page Application (SPA) |
| **Container Engine** | Docker & Docker Compose | Compose v2 | Multi-container orchestration |
| **Web Server / Proxy**| Nginx | Alpine baseline | Frontend host & API reverse proxy |

---

## 📊 Evaluation & Benchmark Methodology

The platform includes an automated evaluation suite ([`tests/evaluation_questions.json`](tests/evaluation_questions.json) and [`scripts/compare_retrieval.py`](scripts/compare_retrieval.py)) consisting of 20 benchmark questions (15 in-scope answerable questions and 5 out-of-scope negative probes).

### Metrics Definition
Retrieval routing accuracy is evaluated using distance threshold classification ($\min(\text{distance}) \le 0.95$):
- **Accuracy:** Proportion of queries correctly routed (accepted when answerable, rejected when out-of-scope).
- **Precision:** Proportion of accepted queries that are genuinely answerable from the corpus.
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

## 📁 Project Structure

```
enterprise-rag/
├── app/
│   ├── api/
│   │   └── routes.py              # FastAPI endpoints (/query, /documents)
│   ├── embeddings/
│   │   └── embedder.py            # SentenceTransformer embedding generation
│   ├── generation/
│   │   ├── llm.py                 # Gemini API client wrapper with retries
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
│   ├── config.py                  # Dynamic path and CORS configuration
│   ├── logging_config.py          # Structured logging setup
│   ├── main.py                    # FastAPI application initialization & CORS
│   └── rag_service.py             # Complete RAG pipeline coordinator
├── docs/
│   └── ARCHITECTURE.md            # Comprehensive architecture documentation
├── frontend/                      # React 19 + Vite web interface
│   ├── src/                       # React source code (App.jsx, App.css)
│   ├── Dockerfile                 # Multi-stage Node 22 + Nginx Alpine build
│   └── nginx.conf                 # Nginx SPA & reverse proxy configuration
├── scripts/                       # Evaluation, ingestion, and verification scripts
│   ├── backup_volume.ps1          # Docker volume snapshot backup script
│   ├── compare_retrieval.py       # 3-way retrieval benchmark comparison
│   ├── evaluate_rag.py            # RAG pipeline evaluation
│   ├── ingest.py                  # CLI bulk document ingestion
│   ├── restore_volume.ps1         # Volume restore & safety rollback script
│   └── test_grounding.py          # Grounding and citation tests
├── tests/
│   ├── evaluation_questions.json  # 20-question benchmark dataset
│   └── test_bm25_lifecycle.py     # Unit test suite for BM25 lifecycle & threading
├── .dockerignore                  # Docker build context exclusions
├── .env.example                   # Environment variable template
├── .gitignore                     # Git exclusion rules
├── docker-compose.yml             # Docker Compose multi-service orchestration
├── Dockerfile.backend             # Python 3.14 backend container specification
├── nginx.conf                     # Root Nginx configuration
├── requirements.txt               # Backend dependencies
└── README.md                      # Project documentation
```

---

## ⚙️ Environment Configuration

Create a `.env` file in the project root based on `.env.example`:

```bash
cp .env.example .env
```

| Variable | Description | Default | Required |
| :--- | :--- | :--- | :---: |
| `GEMINI_API_KEY` | Google Gemini API key used for answer generation ([Google AI Studio](https://aistudio.google.com/)) | *(None)* | **Yes** |
| `GEMINI_MODEL` | Google Gemini model identifier | `gemini-3.1-flash-lite` | No |
| `DATA_DIR` | Base storage directory for ChromaDB, documents, and registry | `data` | No |
| `CORS_ORIGINS` | Comma-separated list of allowed CORS origins | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174` | No |

*Frontend Configuration:*
The React frontend in `frontend/` reads `VITE_API_BASE_URL` from `frontend/.env` (template: `frontend/.env.example`), defaulting to `http://127.0.0.1:8000` when omitted in local development. In Docker, requests are proxied via Nginx.

---

## 🚀 Execution & Setup Instructions

### Option A: Docker Compose Deployment (Recommended)

Docker Compose starts the backend, pre-caches the embedding models, builds the React frontend, and configures the Nginx reverse proxy automatically.

#### Prerequisites
- Docker Engine & Docker Compose installed and running.
- Valid `GEMINI_API_KEY` in `.env`.

#### 1. Build and Start Services
```bash
docker-compose up -d --build
```

#### 2. Check Service Status & Health
```bash
docker-compose ps
```
Both `enterprise_rag_backend` and `enterprise_rag_frontend` will report `Up (healthy)`.

#### 3. Access the Applications
- **Application Entry Point (Web Interface):** [http://localhost:3000](http://localhost:3000)
- **Swagger API Documentation:** [http://localhost:3000/docs](http://localhost:3000/docs)
- **Alternative ReDoc API View:** [http://localhost:3000/redoc](http://localhost:3000/redoc)
- **Service Health Check:** [http://localhost:3000/health](http://localhost:3000/health)

> [!NOTE]
> In Docker Compose, backend port 8000 is internal to the Docker network (`enterprise-rag_default`) and is **not published to the host**. All client interactions and API documentation are routed through the Nginx reverse proxy on host port 3000. Direct access to FastAPI on port 8000 (`http://localhost:8000` / `http://127.0.0.1:8000`) is available only in local development mode (see Option B).

#### 4. View Container Logs
```bash
# All logs
docker-compose logs -f

# Backend logs only
docker-compose logs -f backend

# Frontend logs only
docker-compose logs -f frontend
```

#### 5. Stop Containers
```bash
# Stop containers (preserves persistent volume enterprise_rag_data)
docker-compose down

# Stop containers and reset database volume
docker-compose down -v
```

#### 6. Docker Volume Backup & Restore

##### Local Data vs. Docker Named Volume Data
- **Local Development Data (`data/`):** When running Uvicorn and Vite directly on your host machine, persistent ChromaDB records, uploaded documents, and `document_registry.json` are stored in the root `data/` directory.
- **Docker Volume Data (`enterprise_rag_data`):** When running under Docker Compose, the backend container mounts the named volume `enterprise_rag_data` to `/app/data`. The host `data/` directory is completely isolated and never modified by Docker containers.

##### Why the Backend Must Be Quiescent During Backup
ChromaDB utilizes SQLite metadata alongside discrete HNSW vector index binary files (`data_level0.bin`, `header.bin`, `length.bin`, `link_lists.bin`). If a filesystem-level archive is created while the application is actively processing uploads or writing records, the SQLite database and HNSW binary indices may become desynchronized or suffer torn pages. The provided backup script safely stops `enterprise_rag_backend` during snapshot creation and restarts it immediately upon completion to guarantee a consistent snapshot.

##### Create a Backup
Backups are archived outside Docker storage into the host `backups/` directory (ignored by Git):
```powershell
# Windows PowerShell (backs up enterprise_rag_data to backups/ by default)
.\scripts\backup_volume.ps1

# Specify a custom volume or backup directory
.\scripts\backup_volume.ps1 -VolumeName "enterprise_rag_data" -BackupDir "C:\backups"
```
The backup script:
1. Gracefully pauses the backend container to ensure SQLite transaction consistency.
2. Creates a timestamped `.tar.gz` archive with preserved file permissions.
3. Verifies archive structure and integrity via test extraction (`tar tzf`).
4. Restarts the backend service and outputs the archive path, size, and SHA-256 fingerprint.

##### Restore from a Backup
To restore a volume from an existing archive:
```powershell
# Interactive restore (prompts for confirmation before modifying volume)
.\scripts\restore_volume.ps1 -ArchivePath "backups\rag_backup_enterprise_rag_data_YYYYMMDD_HHMMSS.tar.gz"

# Non-interactive / CI automation (bypasses prompt with -Force)
.\scripts\restore_volume.ps1 -ArchivePath "backups\rag_backup_enterprise_rag_data_YYYYMMDD_HHMMSS.tar.gz" -Force
```
The restore script:
1. Scans all archive entries for directory traversal sequences (`..`, absolute paths, drive letters) and validates archive readability.
2. Stops running backend and frontend containers to prevent concurrent database writes.
3. Creates a pre-restore safety snapshot of the target volume (`rag_safety_pre_restore_*.tar.gz`) before making any changes.
4. Cleans the target volume (without deleting the named volume) and extracts archive contents with correct `raguser:raggroup` non-root permissions.
5. Verifies post-restore filesystem integrity (`chroma.sqlite3` and `document_registry.json`).
6. Restarts services and confirms healthcheck status.

---

### Option B: Local Development Setup (Manual)

#### Prerequisites
- **Python 3.14** (Supported development baseline)
- **Node.js 18+** & npm
- Google Gemini API key

#### 1. Backend Setup
```bash
# 1. Clone repository
git clone https://github.com/kushkoul/enterprise-rag.git
cd enterprise-rag

# 2. Create and activate Python 3.14 virtual environment
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3. Install backend dependencies (installs CPU PyTorch and requirements)
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and set GEMINI_API_KEY

# 5. Start FastAPI development server
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Alternative ReDoc View: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

#### 2. Frontend Setup
In a separate terminal window:
```bash
cd frontend
npm install
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## 📡 REST API Reference

The backend exposes the following REST endpoints:

| Method | Endpoint | Description | Request Payload / Params | Response |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/documents/upload` | Upload and ingest PDF document | `multipart/form-data` with `file: <binary>` | `{filename, pages_processed, chunks_created, status}` |
| `GET` | `/documents` | List all indexed documents | None | `{documents: [{filename, size, document_hash, status}], total}` |
| `DELETE` | `/documents/{filename}` | Delete document and purge vector chunks | Path parameter `filename` | `{message: "Document deleted successfully.", filename}` |
| `POST` | `/query` | Execute grounded natural language RAG query | JSON: `{question: str, top_k: int}` | `{answer: str, sources: [{source, page_number, distance}]}` |
| `GET` | `/docs` | Interactive OpenAPI Swagger UI | None | HTML Swagger UI |
| `GET` | `/redoc` | Interactive ReDoc Documentation | None | HTML ReDoc |
| `GET` | `/openapi.json` | OpenAPI 3.0 JSON Specification | None | JSON schema |

---

## 🧪 Testing & Verification

### 1. Run Unit Tests
Execute the fast in-memory unit test suite (validates BM25 lifecycle, thread-safe snapshot updates, and eviction safety):
```bash
python -m unittest discover -s tests
```

### 2. Run Retrieval Benchmarks
Compare retrieval configurations against the 20-question benchmark dataset:
```bash
python scripts/compare_retrieval.py
```

### 3. Run Grounding & Citation Tests
Test relevance thresholding, XML delimiter sanitization, and programmatic citation resolution:
```bash
python scripts/test_grounding.py
```

### 4. Run RAG Pipeline Evaluation
Evaluate end-to-end question answering and refusal behavior:
```bash
python scripts/evaluate_rag.py
```

---

## 🔒 Security Posture & Limitations

### Defenses Implemented
- **PDF Binary Signature Verification:** Streams and validates `%PDF-` bytes on chunk 0, rejecting malicious non-PDF files.
- **Path Traversal Protection:** Strips directory separators using `Path(filename).name`.
- **Structural XML Delimiter Hardening:** `build_rag_prompt` disarms structural XML breakout tags (`<user_question>`, `<context>`, `<critical_rules>`) by converting them to safe entities (`&lt;...&gt;`).
- **Strict Distance Threshold:** Short-circuits queries when vector distance exceeds 0.95.
- **Environment-Driven CORS:** Restricts cross-origin requests via `CORS_ORIGINS` and rejects wildcard (`*`) origins when credentials are enabled.
- **Container Isolation:** Backend container runs under non-root user `raguser`.

### External Provider Data Handling & Privacy
- **Transmission to Google Gemini API:** While document ingestion, text extraction, chunking, dense vector embeddings (`all-MiniLM-L6-v2`), and BM25 lexical retrieval execute locally on your infrastructure, queries that pass the similarity distance threshold transmit the user question and the retrieved document context excerpts over HTTPS to Google's Gemini API for answer generation.
- **API Key Confidentiality:** The `GEMINI_API_KEY` must be treated as a sensitive secret. It is loaded strictly into the backend server environment and should never be committed to version control, embedded in client-side bundles, or shared publicly.
- **Confidential & Regulated Data:** Organizations should carefully review Google Cloud's data governance, terms of service, and retention policies applicable to their specific Gemini API account/tier before indexing confidential, sensitive, or regulated documents. The application cannot independently guarantee that data is never retained or reviewed; this depends on the external provider's applicable policies and terms.

### Known Architectural Limitations
- **External Cloud API Dependency:** Answer generation relies on an external cloud LLM (Google Gemini). Grounding prompts containing user questions and retrieved document passages leave the local environment during generation requests.
- **Semantic Prompt Injection:** Delimiter sanitization is strictly a structural boundary mitigation against tag escaping; it does **not** provide complete prompt-injection protection. Semantic prompt injection remains possible (for example, indirect instructions embedded in authentic document text that attempt to persuade the model to disregard instructions).
- **Single-Tenant Storage:** Operates in a single-tenant storage structure without multi-tenant cryptographic partitioning or row-level access control.
- **Synchronous Ingestion:** PDF ingestion runs synchronously within the HTTP request thread. Large documents (100+ pages) will hold open the HTTP connection.
- **In-Memory BM25 Index:** The BM25 index is stored in process memory and refreshed dynamically from ChromaDB. Not designed for distributed multi-node horizontal scaling.
- **PDF Only:** Currently supports PDF documents only. Scanned image-only PDFs without a text layer are rejected by design.

---

## 📌 Planned Roadmap

The following capabilities are **not yet implemented** and represent future milestones:
- [ ] **Multi-Format Ingestion:** Support for DOCX, PPTX, and TXT files.
- [ ] **OCR Ingestion Engine:** Tesseract or cloud OCR integration for scanned, image-only documents.
- [ ] **Asynchronous Task Queue:** Background worker queue (Celery + Redis) for asynchronous multi-page ingestion.
- [ ] **Distributed Lexical Index:** External search cluster (Tantivy or Elasticsearch) replacing in-memory BM25.
- [ ] **Authentication & RBAC:** Multi-tenant role-based access control and user authentication.
- [ ] **Agentic Workflows:** Autonomous multi-hop reasoning and external workflow orchestration (e.g. n8n).

---

## 📄 License

This project is licensed under the Apache 2.0 License - see the [LICENSE](LICENSE) file for details.
