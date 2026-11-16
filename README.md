# Enterprise Document Intelligence & Agentic RAG Platform

[![Python](https://img.shields.io/badge/Python-3.14.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19.0-61DAFB.svg?logo=react&logoColor=black)](https://react.dev/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2.22-FF6F00.svg)](https://langchain-ai.github.io/langgraph/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-FF6600.svg)](https://www.trychroma.com/)
[![n8n](https://img.shields.io/badge/n8n-2.47.5-EA4B71.svg?logo=n8n&logoColor=white)](https://n8n.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Tests-202%20Passed-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

An enterprise-grade, multi-tenant Document Intelligence and Retrieval-Augmented Generation (RAG) platform. Designed for verifiable, citation-backed query resolution over internal organizational knowledge with strict tenant isolation, role-based access control (RBAC), multi-format ingestion, agentic LangGraph reasoning cycles, n8n business process automation, and production observability.

---

## 📑 Table of Contents

- [Executive Summary & Business Value](#-executive-summary--business-value)
- [Key Capabilities](#-key-capabilities)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Core Subsystems](#-core-subsystems)
  - [1. Multi-Format Ingestion & OCR Fallback](#1-multi-format-ingestion--ocr-fallback)
  - [2. Persistent Hybrid Retrieval & Reranking](#2-persistent-hybrid-retrieval--reranking)
  - [3. LangGraph Agentic RAG Workflow](#3-langgraph-agentic-rag-workflow)
  - [4. Authentication, RBAC & Tenant Isolation](#4-authentication-rbac--tenant-isolation)
  - [5. Document Versioning & Soft Deletion](#5-document-versioning--soft-deletion)
  - [6. n8n Enterprise Workflow Automation](#6-n8n-enterprise-workflow-automation)
  - [7. Interactive Multi-Doc UI & Execution Trace Viewer](#7-interactive-multi-doc-ui--execution-trace-viewer)
  - [8. Offline Evaluation Framework (RAG Triad)](#8-offline-evaluation-framework-rag-triad)
- [Quickstart: Local Docker Deployment](#-quickstart-local-docker-deployment)
- [Default Verified Demo Accounts](#-default-verified-demo-accounts)
- [AWS Cloud Deployment Preparation](#-aws-cloud-deployment-preparation)
- [Production Observability & Metrics](#-production-observability--metrics)
- [Documentation Index](#-documentation-index)
- [License](#-license)

---

## 💼 Executive Summary & Business Value

Enterprise knowledge is frequently locked inside dense, unstructured documents (HR policies, technical runbooks, compliance standards, contracts, and financial spreadsheets). Traditional keyword search fails when inquiries use conversational language, while ungrounded LLMs produce confident hallucinations without verifiable source attribution.

This platform bridges that gap by combining **dense semantic embeddings**, **sparse lexical search (BM25)**, **cross-encoder reranking**, and **state-machine agentic workflows** with enterprise security constraints:
- **Zero Hallucination Tolerance:** Answers are synthesized exclusively from retrieved document chunks and verified against explicit citation claims. Unverifiable claims trigger deterministic fallback.
- **Strict Multi-Tenant Isolation:** Complete logical separation across tenants with defense-in-depth authorization fences across both retrieval and generation stages.
- **Explainable Reasoning:** Users inspect full LangGraph reasoning steps (Query Classification, Retrieval, Relevance Grading, Query Rewriting, Grounded Generation, Citation Verification) directly in the web UI.
- **Operational Automation:** Document lifecycle events (ingestion, new revisions, restoration, deletion) automatically trigger business workflows via an embedded, secure n8n instance.

---

## 🚀 Key Capabilities

| Capability | Technical Implementation |
| :--- | :--- |
| **Multi-Format Ingestion** | Native extraction for PDF (PyMuPDF), Word DOCX (defusedxml / python-docx), Excel XLSX (openpyxl tabular row linearizer), and Plain Text. |
| **Local OCR Fallback** | Automated fallback to local Tesseract OCR engine for scanned image PDFs containing $< 20$ native text characters. |
| **Hybrid Retrieval** | Reciprocal Rank Fusion ($k=60$) fusing ChromaDB dense vector search (`all-MiniLM-L6-v2`) with in-memory `BM25Okapi`. |
| **Cross-Encoder Reranking** | Optional second-stage cross-encoder (`ms-marco-MiniLM-L-6-v2`) scoring query-chunk relevance. |
| **LangGraph Agentic RAG** | 7-node cyclical state machine implementing query classification, authorized retrieval, LLM relevance grading, bounded query rewriting, grounded generation, citation verification, and deterministic fallback. |
| **Multi-Tenant RBAC** | Role hierarchy (`admin`, `contributor`, `viewer`) with tenant isolation, bcrypt password hashing, and token-versioned JWT session invalidation. |
| **Document Versioning** | SHA-256 content deduplication, automatic version numbering (`v1`, `v2`), revision superseding, and reversible soft deletion. |
| **Interactive Trace UI** | Real-time visual timeline showing step execution durations, outcomes, query categories, and diagnostic metadata in React 19. |
| **Enterprise Automation** | Containerized n8n workflow engine executing webhook-driven document lifecycle automations and scheduled health monitoring. |
| **Offline Evaluation** | Automated evaluation suite measuring RAG Triad metrics (Context Relevance, Groundedness, Answer Relevance), MRR@k, NDCG@k, and cost tracking. |
| **Production Observability** | Prometheus-compatible `/metrics` endpoint, structured logging, CloudWatch agent integration, and encrypted S3 backup scripts. |

---

## 🏛 System Architecture

```mermaid
flowchart TD
    subgraph Client ["Client Layer"]
        Browser["React 19 SPA (Vite)"]
    end

    subgraph Gateway ["Reverse Proxy & Security"]
        Nginx["Nginx Reverse Proxy (Port 80/443)<br/>• TLS 1.2/1.3 Termination<br/>• Rate Limiting (/auth/login, /query)<br/>• Security Headers & CSP"]
    end

    subgraph Application ["FastAPI Application Backend (Port 8000)"]
        AuthMiddleware["JWT Auth & Tenant Context Middleware"]
        Router["API Router (/query, /documents, /auth, /metrics)"]

        subgraph Engine ["RAG & Agentic Engine"]
            LangGraphWF["LangGraph Agentic Workflow<br/>(StateGraph 7-Node State Machine)"]
            StandardRAG["Standard Hybrid RAG Pipeline"]
            Retriever["Hybrid Retriever<br/>(ChromaDB Dense + BM25Okapi Sparse)"]
            Reranker["Cross-Encoder Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
            LLM["Gemini LLM Integration<br/>(gemini-3.1-flash-lite)"]
        end

        subgraph Ingestion ["Document Ingestion Subsystem"]
            IngestService["Ingestion Service & File Sanitizer"]
            Loaders["Loaders: PDF, DOCX, XLSX, TXT"]
            OCR["Local Tesseract OCR Engine"]
            Chunker["Recursive Token Chunker (500 tokens, 50 overlap)"]
            Registry["Document Registry & Version Store"]
        end

        MetricsCollector["Prometheus Metrics Collector<br/>(/metrics Endpoint)"]
    end

    subgraph Automation ["Workflow Automation"]
        N8N["n8n Automation Engine (Port 5678)<br/>• Document Lifecycle Webhook<br/>• Scheduled Health Monitoring"]
    end

    subgraph Storage ["Persistent Storage Layer"]
        ChromaStore[("ChromaDB Vector Store<br/>(HNSW + SQLite3)")]
        BM25Store[("BM25 Pickled Index & Manifest")]
        DocStore[("Raw Uploaded Documents Storage")]
        UserStore[("Atomic User & Tenant Store (users.json)")]
        N8NStore[("n8n SQLite Database (database.sqlite)")]
    end

    Browser -->|HTTP/HTTPS| Nginx
    Nginx -->|Proxy Pass /auth, /query, /documents, /metrics| AuthMiddleware
    AuthMiddleware --> Router
    Router --> Engine
    Router --> Ingestion
    Router --> MetricsCollector
    Ingestion --> Chunker --> ChromaStore
    Ingestion --> Registry --> DocStore
    Ingestion --> OCR
    Engine --> Retriever
    Retriever --> ChromaStore
    Retriever --> BM25Store
    Retriever --> Reranker --> LLM
    Ingestion -->|Webhook Event Dispatch| N8N
    Router --> UserStore
    N8N --> N8NStore
```

---

## 🛠 Technology Stack

- **Backend Runtime:** Python 3.14.10, FastAPI 0.115+, Uvicorn
- **Agentic Workflow Engine:** LangGraph 1.2.22, LangChain Core 1.8.0
- **Frontend Application:** React 19.0, Vite 8.2, Modern Vanilla CSS
- **Vector Database:** ChromaDB 0.5+ (HNSW index, embedded persistent mode)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors)
- **Lexical Search:** Rank-BM25 (`BM25Okapi`) with disk serialization and SHA-256 checksum manifests
- **Reranking:** Cross-Encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Large Language Model:** Google Gemini (`gemini-3.1-flash-lite` via `google-genai` SDK)
- **Document Extractors:** PyMuPDF (fitz), python-docx, openpyxl, defusedxml, pytesseract, Pillow
- **OCR Engine:** Tesseract OCR (native binary in backend image)
- **Workflow Automation:** n8n 2.47.5 (Docker service)
- **Web Server / Reverse Proxy:** Nginx (Alpine-unprivileged)
- **Containerization:** Docker Compose v2 (multi-stage builds, non-root users, security profiles)
- **Observability:** Custom Prometheus 0.0.4 exposition format, AWS CloudWatch Agent integration

---

## 🔍 Core Subsystems

### 1. Multi-Format Ingestion & OCR Fallback
- Supports `.pdf`, `.docx`, `.xlsx`, and `.txt` up to 10 MB per file.
- Strict path traversal prevention via `Path.name` sanitization and binary magic-byte inspection (`%PDF-`, `PK\x03\x04`).
- Scanned PDF detection: When native text extraction yields $< 20$ characters on a page, the page is rendered at 300 DPI and processed through local Tesseract OCR.
- Excel spreadsheet linearizer converts rows and tables into semantically tagged chunks preserving header relationships.

### 2. Persistent Hybrid Retrieval & Reranking
- Combines dense semantic vector retrieval with sparse BM25 keyword scoring using **Reciprocal Rank Fusion (RRF)**:
  $$\text{RRF\_Score}(d) = \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1}{60 + \text{rank}_{\text{sparse}}(d)}$$
- The BM25 index is maintained in memory for sub-millisecond retrieval and persisted to disk alongside a SHA-256 manifest to detect tampering or index desynchronization.
- Top candidate chunks are evaluated by a Cross-Encoder reranker to select the most relevant evidence for generation.

### 3. LangGraph Agentic RAG Workflow
A state machine compiled via LangGraph StateGraph:
1. **Query Classification:** Determines intent (`document_qa`, `direct_greeting`, `out_of_scope`, `summarization`). Greetings and out-of-scope queries bypass retrieval immediately.
2. **Authorized Retrieval:** Executes hybrid search strictly constrained to the authenticated user's tenant and document-level ACLs. Supports legacy chunks via verified tenant and source bounds.
3. **Relevance Grading:** Grades retrieved chunks against the inquiry. If evidence is insufficient, triggers query rewriting.
4. **Bounded Query Rewriting:** Rewrites the query up to 2 times to expand acronyms or clarify terminology before retrying retrieval.
5. **Grounded Generation:** Enforces strict evidence synthesis with exact citation requirements (`[Document.pdf, Page X]`).
6. **Citation Verification:** Confirms all cited chunk IDs exist, resolves document names and page references, and validates citation structural compliance.
7. **Deterministic Fallback:** Returns an honest refusal message if evidence is missing or unverified.

### 4. Authentication, RBAC & Tenant Isolation
- **Role Hierarchy:**
  - `admin`: Full tenant administration, user provisioning, role promotion, document upload/deletion/restore, and querying.
  - `contributor`: Document upload, revision indexing, soft deletion, document restoration, and querying.
  - `viewer`: Read-only access to query knowledge base and inspect authorized citations.
- **Tenant Isolation:** Enforced at the database query layer, vector metadata filter layer, post-retrieval security fence, and LLM evidence packer. Cross-tenant queries return `HTTP 404 Not Found` to eliminate existence leakage.

### 5. Document Versioning & Soft Deletion
- SHA-256 content deduplication rejects identical duplicate uploads with `HTTP 409 Conflict`.
- Revisions uploaded for an existing document ID automatically increment version numbers (`v1` $\rightarrow$ `v2`), mark previous version chunks as `superseded`, and maintain historical version audit records.
- Soft-deleted documents have their active chunks excluded from retrieval immediately while retaining version records for one-click restoration.

### 6. n8n Enterprise Workflow Automation
- Containerized n8n engine configured with separate persistent volume storage and encrypted credential handling.
- **Document Lifecycle Automation Workflow:** Listens for backend webhook events (`document.ingested`, `document.version_created`, `document.soft_deleted`, `document.restored`, `document.ingestion_failed`) and executes automated processing logic.
- **Health Monitoring Workflow:** Periodically polls the backend `/health` endpoint, logs service availability, and dispatches alerts on health failure.

### 7. Interactive Multi-Doc UI & Execution Trace Viewer
- Built in React 19 with a responsive layout:
  - **Multi-Document Selector:** Multi-select interactive document chips with filename, version badge (`v1`), file type badge (`PDF`), and lifecycle status. Supports "Select All" and "Search All".
  - **Workflow Mode Selector:** Toggle between **LangGraph Agentic RAG** (default) and **Standard Hybrid RAG**.
  - **Collapsible Agentic Trace Viewer:** Displays real-time step cards for each LangGraph node with status badges (`completed`, `verified`, `rewritten`, `fallback`), execution duration in milliseconds, and expandable diagnostic metadata.
  - **Formatted Citations:** Grounded inline citation tags linking directly to the retrieved reference cards.

### 8. Offline Evaluation Framework (RAG Triad)
- Built-in evaluation framework in `evaluation/`:
  - **Context Relevance:** Precision, recall, MRR@k, and NDCG@k against ground-truth chunks.
  - **Groundedness:** Automated LLM-as-a-Judge entailment verification detecting hallucinations.
  - **Answer Relevance:** Semantic inquiry alignment and completeness scoring.
  - **Cost & Latency Tracking:** Token counts, duration breakdown, and estimated API costs stored in an isolated SQLite `RunStore`.

---

## ⚡ Quickstart: Local Docker Deployment

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (v25+) with Docker Compose v2.
- A Google Gemini API key ([Google AI Studio](https://aistudio.google.com/)).

### 1. Clone & Configure Environment
```bash
git clone https://github.com/your-org/enterprise-rag.git
cd enterprise-rag

# Copy environment template
cp .env.example .env
```

Edit `.env` and set your secrets:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
JWT_SECRET_KEY=generate_64_char_hex_secret
INITIAL_ADMIN_PASSWORD=your_strong_admin_password_min_8_chars
N8N_ENCRYPTION_KEY=generate_32_char_hex_key
N8N_WEBHOOK_SECRET=generate_32_char_hex_secret
```

### 2. Launch the Platform
```bash
# Start all services (Backend, Frontend, n8n Automation)
docker compose --profile automation up -d --build
```

### 3. Verify Health
```bash
docker compose ps
```
All three services (`enterprise_rag_backend`, `enterprise_rag_frontend`, `enterprise_rag_n8n`) will report `(healthy)`.

### 4. Open Application
Navigate to [http://localhost:3000](http://localhost:3000) in your browser.

---

## 👥 User Accounts & Role-Based Access Control

The platform uses an atomic, bcrypt-hashed user store. The following standard organizational accounts are pre-configured in the platform user store for testing:

| Email | Role | Access Scope |
| :--- | :--- | :--- |
| `admin@enterprise.local` | `admin` | Full tenant administration, user management, document upload, delete, restore, querying |
| `contributor@enterprise.local` | `contributor` | Document upload, new version indexing, soft delete, restore, querying |
| `viewer@enterprise.local` | `viewer` | Read-only querying, authorized citation inspection |

> [!TIP]
> **Secure Administrator Password Reset:**
> To reset an account password securely without exposing credentials in shell history or logs:
> ```bash
> docker exec -it enterprise_rag_backend python scripts/reset_password.py --email admin@enterprise.local
> ```

---

## 🚀 Future Scope: Cloud Deployment & Scaling

The current application has been thoroughly verified locally using Docker Compose. Future production deployment to public cloud providers is documented in [docs/FUTURE_SCOPE.md](docs/FUTURE_SCOPE.md):

- **AWS Production Target:** Staged EC2 / ECS deployment running multi-container workloads, hardened Nginx TLS proxy, encrypted EBS volumes, and automated S3 database backup syncing.
- **Kubernetes / Auto-scaling:** Horizontal scaling of inference workers and stateful sets for distributed vector storage.
- **Advanced Verification:** Integrating NLI (Natural Language Inference) models for formal semantic entailment scoring on generated citations.
- **Managed Vector Store Support:** Exploration of managed vector backends (pgvector, Qdrant) for high-scale enterprise knowledge bases.

---

## 📊 Production Observability & Metrics

The backend exposes a standard Prometheus exposition endpoint at `/metrics` (accessible via reverse proxy at `http://localhost:3000/metrics` or `http://localhost:8000/metrics`):
- `http_requests_total{method, path, status}`
- `http_request_duration_seconds{method, path}` (Histogram)
- `rag_queries_total{workflow, status}`
- `rag_query_duration_seconds{workflow}` (Histogram)
- `rag_retrieval_duration_seconds` (Histogram)
- `rag_reranking_duration_seconds` (Histogram)
- `rag_verification_status_total{status}`
- `document_ingestion_total{doc_type, status}`
- `process_resident_memory_bytes` & `process_uptime_seconds`

---

## 📚 Documentation Index

| Guide | Description |
| :--- | :--- |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | In-depth technical architecture, data flows, and Mermaid diagrams |
| [LOCAL_SETUP.md](docs/LOCAL_SETUP.md) | Comprehensive local development, Docker, and testing setup guide |
| [FUTURE_SCOPE.md](docs/FUTURE_SCOPE.md) | Planned cloud deployment architectures, scaling roadmap, and enhancements |
| [SECURITY.md](docs/SECURITY.md) | Security specifications, tenant isolation, RBAC, and threat mitigations |
| [EVALUATION.md](docs/EVALUATION.md) | Offline evaluation framework, RAG Triad methodology, and test results |
| [DEMO_GUIDE.md](docs/DEMO_GUIDE.md) | Step-by-step reproducible demonstration script for all 10 platform scenarios |
| [KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | Architectural trade-offs, scaling limits, and legacy chunk audit findings |

---

## 📄 License

This project is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
