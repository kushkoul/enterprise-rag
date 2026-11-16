# Enterprise Document Intelligence & RAG Platform: Known Limitations & Roadmap

This document outlines the current technical trade-offs, scaling boundaries, architectural assumptions, and the engineering roadmap for transitioning the Enterprise Document Intelligence & RAG Platform to high-concurrency, distributed enterprise scale.

---

## 1. Architectural Trade-offs & Current Boundaries

| Subsystem | Current Implementation | Current Boundary / Constraint | Production Scaling Impact |
| :--- | :--- | :--- | :--- |
| **Vector Database** | Embedded ChromaDB (`PersistentClient` + SQLite3 + HNSW) | Single-writer SQLite file locks; limited to a single host filesystem. | Suitable for up to ~500,000 document chunks and single-node instances. Concurrent ingestion batches may encounter SQLite lock contention. |
| **Sparse Retrieval** | In-Memory `BM25Okapi` + Pickled Disk Cache | $O(N)$ memory footprint; entire tokenized corpus resides in process RAM. | Memory usage scales linearly (~1.5 GB RAM per 100,000 chunks). Cluster synchronization requires explicit pub/sub cache invalidation across workers. |
| **Ingestion Pipeline** | Synchronous FastAPI HTTP Request Cycle | Client connection remains open during parsing, OCR fallback, and embedding generation. | Ingesting a 100-page scanned PDF holding the HTTP connection for 20-30 seconds can hit proxy timeouts if not tuned. |
| **LLM Inference** | Google Gemini Cloud API (`gemini-3.1-flash-lite`) | Requires outbound HTTPS connectivity to external cloud provider. | Air-gapped or classified networks cannot route prompt context outside corporate boundaries without an on-premises model. |
| **Neural Reranking** | CPU Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) | Joint query-passage cross-attention on CPU. | Evaluating $> 20$ candidate chunks adds 150-300 ms latency per query on standard 4-core CPUs. |
| **Multi-Worker Scaling** | Single Uvicorn Process Model | In-memory thread locks coordinate BM25 rebuilds. | Running multiple Uvicorn worker processes (`--workers 4`) requires shared memory or distributed index coordination to prevent state divergence. |
| **Legacy Vector Metadata** | Bijective `$or` Fallback (Source & Document ID) | Legacy chunks lack `document_id` and map via server-resolved `source` filenames. | 608 legacy chunks have been audited and map 1-to-1 unambiguously to active documents. If identical filenames are introduced under different logical document IDs in the *same* tenant in a future dataset, chunks would match both. Modern ingested documents are immune as they attach explicit `document_id`. |

---

## 2. In-Depth Subsystem Analysis

### A. Vector Storage: Embedded vs. Distributed
In the current prototype, ChromaDB runs embedded inside the FastAPI process. While this simplifies deployment (zero separate vector database services to manage), SQLite's write-locking behavior means document ingestion is strictly serialized.
- **Current Limit:** ~500,000 vectors with acceptable HNSW search latencies ($< 30\text{ ms}$).
- **Target Scale:** Distributed vector database clusters (Qdrant, Milvus, or OpenSearch k-NN) decoupled from application compute nodes.

### B. In-Memory Lexical Indexing (BM25)
The BM25 index is maintained as an in-memory tokenized array, serialized to disk alongside a SHA-256 manifest.
- **Benefits:** Sub-millisecond keyword retrieval, zero external search cluster dependency.
- **Current Limit:** Corpora exceeding 250,000 chunks begin consuming noticeable heap memory, and reconstructing the in-memory index takes 3-5 seconds upon cold start.
- **Target Scale:** Managed Elasticsearch or OpenSearch cluster using standard BM25 scoring with native cluster sharding.

### C. Synchronous vs. Asynchronous Ingestion
Currently, `POST /documents/upload` blocks until the file is parsed, scanned for text density, OCR'd via Tesseract, chunked, embedded, and indexed.
- **Current Limit:** Batch uploads containing dozens of files or single files exceeding 50 pages risk HTTP timeouts.
- **Target Scale:** Asynchronous job queues (Celery or Dramatiq backed by Redis) with immediate `202 Accepted` responses and real-time status updates over WebSockets.

### D. External Cloud LLM Dependency & Data Sovereignty
While document parsing, embedding, and BM25 search execute 100% locally, answer generation relies on Google Gemini over HTTPS.
- **Considerations:** Highly regulated industries (defense, healthcare, legal) may prohibit transmitting policy snippets to third-party cloud APIs.
- **Target Scale:** Pluggable local inference backend (vLLM, Ollama, or Triton Inference Server) hosting open-weights enterprise models (e.g. Llama 3 70B, Mistral Small, Gemma 2 27B) running on local GPU infrastructure.

### E. Legacy Vector Store Metadata Resolution
The 608 baseline chunks in ChromaDB were ingested prior to document-versioning schemas and lack `document_id`, `version_id`, and `tenant_id` metadata fields (storing only `source` and `page_number`).
- **Current Mitigation:** The query pipeline resolves permitted document IDs server-side, maps them to authorized filenames, and issues a compound `$or` filter (`document_id IN [...] OR source IN [...]`) with strict post-retrieval tenant defense fences.
- **Audit Findings:** A complete audit confirmed 0 active duplicate filenames across the tenant dataset and 0 ambiguous source mappings. Every legacy chunk maps 1-to-1 unambiguously to its active logical document.
- **Theoretical Limitation:** If a tenant were to introduce two distinct logical documents with identical original filenames in a future dataset, source-based matching would resolve both. All newly ingested files attach immutable `document_id` metadata, preventing this constraint from affecting future ingestions.
- **Target Scale:** Scheduled non-destructive metadata backfill during a future maintenance window.

---

## 3. Distributed Enterprise Roadmap

The following architectural transitions are planned for enterprise scale:

```mermaid
flowchart TD
    subgraph Current ["Current Architecture (Single Node)"]
        FastAPI_Current["FastAPI Monolith<br/>(Embedded Chroma + In-Memory BM25)"]
    end

    subgraph Distributed ["Future Enterprise Architecture"]
        API_Cluster["Stateless FastAPI Application Pods (Kubernetes)"]
        JobQueue["Distributed Worker Pool<br/>(Celery + Redis)"]
        OpenSearchCluster["Managed OpenSearch / Elasticsearch<br/>(BM25 Lexical + Vector Search)"]
        LocalInference["Private LLM Inference Cluster<br/>(vLLM / Triton on GPU)"]
        S3Storage["Object Storage (S3 / MinIO)"]
    end

    Current -.->|Evolution Phase 1| API_Cluster
    API_Cluster --> JobQueue
    API_Cluster --> OpenSearchCluster
    API_Cluster --> LocalInference
    JobQueue --> S3Storage
    JobQueue --> OpenSearchCluster
```

### Phase 1: Asynchronous Ingestion & Task Queuing
- Introduce **Celery** workers with **Redis** broker for background document ingestion.
- Implement WebSocket or Server-Sent Events (SSE) for granular ingestion progress indicators in the UI.

### Phase 2: Distributed Search Decoupling
- Replace embedded ChromaDB and in-memory BM25 with a unified **OpenSearch** cluster supporting hybrid search (neural sparse + dense k-NN) in a single engine.
- Eliminate local filesystem dependencies for vector storage, allowing stateless horizontal scaling of backend API pods.

### Phase 3: Air-Gapped Private LLM Inference
- Implement a unified LLM adapter interface supporting **vLLM** and **Ollama**.
- Enable zero-external-egress deployments for confidential defense and enterprise environments.

### Phase 4: Late-Interaction Reranking (ColBERT)
- Upgrade from Cross-Encoder reranking to **ColBERTv2 / PLAID** for near-instant token-level interaction reranking without cross-attention CPU bottlenecks.
