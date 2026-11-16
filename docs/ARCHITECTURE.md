# Enterprise Document Intelligence & RAG Platform: Architecture Specification

## 1. Executive Summary & Architectural Overview

The **Enterprise Document Intelligence & Agentic RAG Platform** is an enterprise-grade retrieval-augmented generation and knowledge automation system engineered to deliver grounded, verifiable answers from proprietary organizational documents (PDF, DOCX, XLSX, TXT) with mathematical citation provenance, multi-tenant isolation, role-based access control, agentic self-correcting workflows, and business process automation.

```mermaid
flowchart TB
    subgraph ClientLayer ["Client Layer"]
        Browser["React 19 SPA (Vite)<br/>• Multi-Doc Selection<br/>• Workflow Selector<br/>• Collapsible Trace Viewer"]
    end

    subgraph GatewayLayer ["Reverse Proxy & Edge Gateway"]
        Nginx["Nginx Reverse Proxy (Port 3000 / 8080)<br/>• TLS Termination (Prod)<br/>• Rate Limiting (/auth/login, /query)<br/>• Security Headers & CSP<br/>• Upstream Proxy Routing"]
    end

    subgraph ServiceLayer ["FastAPI Application Backend (Port 8000)"]
        AuthMid["JWT Auth & Tenant Scoping Middleware"]
        APIRouter["API Router<br/>/auth, /documents, /query, /metrics, /health"]

        subgraph IngestionEngine ["Ingestion & Parsing Subsystem"]
            IngestService["DocumentIngestionService"]
            Parsers["Multi-Format Parsers (PDF, DOCX, XLSX, TXT)"]
            OCRFallback["Tesseract Local OCR Fallback Engine"]
            DocRegistry["Document Registry & SHA-256 Deduplication"]
            Versioning["Version Manager (Active / Superseded / Soft-Deleted)"]
        end

        subgraph RAGEngine ["Retrieval & Agentic Reasoning Subsystem"]
            LangGraphWF["LangGraph Agentic State Machine (7 Nodes)"]
            StdRAG["Standard Hybrid RAG Pipeline"]
            Retriever["Persistent Hybrid Retriever (RRF k=60)"]
            Reranker["Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)"]
            PromptBuilder["Grounded Prompt Builder & Boundary Sanitizer"]
            GeminiLLM["Google Gemini Client (gemini-3.1-flash-lite)"]
        end

        Metrics["Prometheus Exposition Metrics (/metrics)"]
    end

    subgraph AutomationLayer ["Enterprise Workflow Automation"]
        N8N["n8n Automation Engine (Port 5678)<br/>• Document Lifecycle Webhook<br/>• Scheduled Health Monitoring"]
    end

    subgraph PersistenceLayer ["Persistent Storage Layer (Named Volume: enterprise_rag_data)"]
        ChromaDB[("ChromaDB Vector Store<br/>(HNSW + SQLite3)")]
        BM25Disk[("BM25 Pickled Index & SHA-256 Manifest")]
        RawDocs[("Raw Document Files (data/documents)")]
        UserStore[("Atomic User Store (users.json)")]
        N8NDB[("n8n SQLite DB (enterprise_rag_n8n_data)")]
    end

    Browser -->|HTTP:3000| Nginx
    Nginx -->|Reverse Proxy| AuthMid
    AuthMid --> APIRouter
    APIRouter --> IngestService
    APIRouter --> LangGraphWF
    APIRouter --> StdRAG
    APIRouter --> Metrics
    APIRouter --> UserStore

    IngestService --> Parsers
    Parsers -->|Low Text Density <20 chars| OCRFallback
    IngestService --> DocRegistry
    IngestService --> Versioning
    IngestService -->|Persist Embeddings| ChromaDB
    IngestService -->|Trigger Reindex| BM25Disk
    IngestService -->|Save File| RawDocs
    IngestService -->|Dispatch Webhook| N8N

    LangGraphWF --> Retriever
    StdRAG --> Retriever
    Retriever -->|Dense Vector Query| ChromaDB
    Retriever -->|Sparse Lexical Query| BM25Disk
    Retriever --> Reranker
    Reranker --> PromptBuilder
    PromptBuilder --> GeminiLLM

    N8N -->|SQLite State| N8NDB
    N8N -->|Health Polling /health| Nginx
```

---

## 2. Multi-Format Ingestion & OCR Fallback Pipeline

The ingestion subsystem processes heterogeneous corporate file formats, enforces binary validation, detects duplicate files, extracts text with automated OCR fallback, chunks content with page provenance, and indexes chunks across both dense and sparse storage.

```mermaid
flowchart TD
    Upload([Client Upload: POST /documents/upload]) --> AuthCheck{JWT Auth & RBAC Check\nAdmin or Contributor}
    AuthCheck -->|Unauthorized| Err401[HTTP 401 / 403 Forbidden]
    AuthCheck -->|Authorized| HeaderCheck[Sanitize Filename via Path.name\nInspect File Size <= 10MB]

    HeaderCheck -->|Size Exceeded| Err413[HTTP 413 Payload Too Large]
    HeaderCheck --> MagicBytes{Binary Magic Bytes Check}

    MagicBytes -->|PDF: %PDF-| PDFParse[PyMuPDF fitz Stream Loader]
    MagicBytes -->|ZIP/Office: PK\x03\x04| OfficeCheck{Extension Check}
    OfficeCheck -->|.docx| DocxParse[python-docx / defusedxml Extractor]
    OfficeCheck -->|.xlsx| XlsxParse[openpyxl Tabular Linearizer]
    MagicBytes -->|Text: UTF-8 / ASCII| TxtParse[Native Plain Text Loader]
    MagicBytes -->|Invalid Signature| Err400[HTTP 400 Bad Request]

    PDFParse --> DensityCheck{Page Text Density\nLength >= 20 chars?}
    DensityCheck -->|Native Text Present| Normalize[Text Normalization & Whitespace Collapse]
    DensityCheck -->|Scanned / Image PDF| OCRStage[Render Page @ 300 DPI\nLocal Tesseract OCR Fallback]
    OCRStage --> Normalize

    DocxParse --> Normalize
    XlsxParse --> Normalize
    TxtParse --> Normalize

    Normalize --> HashCalc[Compute SHA-256 Checksum]
    HashCalc --> DedupCheck{Check document_registry.json}

    DedupCheck -->|Existing Hash & Same Name| Err409[HTTP 409 Conflict: Exact Duplicate]
    DedupCheck -->|New Document or Revision| Chunker[Recursive Token Chunker\n500 tokens, 50 overlap]

    Chunker --> Embedder[Dense Embeddings: all-MiniLM-L6-v2]
    Embedder --> ChromaWrite[(ChromaDB: enterprise_documents)]
    ChromaWrite --> VersionUpdate[Update Version Registry & Supersede Old Chunks]
    VersionUpdate --> BM25Sync[Trigger Atomic BM25 Index Rebuild & Save]
    BM25Sync --> WebhookDispatch[Dispatch Async Webhook to n8n]
    WebhookDispatch --> Return200([HTTP 200 Ingestion Success])
```

### Technical Ingestion Specifications
- **Supported File Types:** `.pdf`, `.docx`, `.xlsx`, `.txt`.
- **Magic Bytes Enforced:** `%PDF-` (PDF), `PK\x03\x04` (DOCX / XLSX zip container), UTF-8 / ASCII text stream.
- **Scanned PDF Guard:** When native character count on a PDF page is $< 20$, the backend invokes `pytesseract` via `pdf2image` at 300 DPI to recover textual content without requiring third-party cloud OCR services.
- **Tabular Linearization:** Excel spreadsheets are parsed row-by-row, retaining column headers as contextual prefixes for each cell to preserve tabular semantic relationships.
- **Chunking Strategy:** `RecursiveCharacterTextSplitter` configured for 500 token approximations with 50-token overlap, retaining metadata (`filename`, `page_number`, `tenant_id`, `version`, `chunk_id`).

---

## 3. Persistent Hybrid Retrieval & Reranker Subsystem

The retrieval pipeline executes two independent retrieval passes (dense semantic and sparse lexical) and fuses their results using Reciprocal Rank Fusion before applying an optional cross-encoder reranking pass.

```mermaid
flowchart TD
    Query([Incoming Query + Tenant Context + Document Filters]) --> FilterPrep[Construct Metadata Filter: tenant_id, active status, doc_ids]

    FilterPrep --> ParallelFork{Parallel Retrieval Paths}

    subgraph DensePath ["Dense Semantic Path"]
        ParallelFork --> DenseEmbed[Embed Query via all-MiniLM-L6-v2]
        DenseEmbed --> ChromaQuery[ChromaDB HNSW Query\nwhere={tenant_id, status: active, ...}\ntop_k * 2 candidates]
        ChromaQuery --> DenseRanks[Rank Dense Candidates by Cosine Distance]
    end

    subgraph SparsePath ["Sparse Lexical Path (BM25)"]
        ParallelFork --> BM25Filter[Filter BM25 Corpus In-Memory\nMatch tenant_id & document_ids]
        BM25Filter --> BM25Score[Compute BM25Okapi Scores\ntokenize query]
        BM25Score --> SparseRanks[Rank Sparse Candidates]
    end

    DenseRanks --> RRF[Reciprocal Rank Fusion RRF\nScore = sum 1 / 60 + rank]
    SparseRanks --> RRF

    RRF --> TopPool[Candidate Pool: Top N Chunks]
    TopPool --> RerankCheck{Reranker Enabled?}

    RerankCheck -->|Yes| CrossEncoder[Cross-Encoder ms-marco-MiniLM-L-6-v2\nScore (query, chunk_text) pairs]
    RerankCheck -->|No| FusedOutput[Top-k Ranked Chunks]
    CrossEncoder --> FusedOutput

    FusedOutput --> DefenseFence[Post-Retrieval Defense-in-Depth Security Fence\nVerify tenant_id & active status on each chunk]
    DefenseFence --> FinalEvidence[Authorized Evidence Chunks]
```

### Reciprocal Rank Fusion (RRF) Formulation
$$\text{RRF\_Score}(d) = \sum_{m \in \{\text{dense}, \text{sparse}\}} \frac{1}{60 + \text{rank}_m(d)}$$
- Densities and lexical scores are normalized independently.
- Documents matching both specific exact keywords (e.g. policy codes `SEC-2026-04`) and broad conceptual themes are elevated to the top of the candidate pool.
- **BM25 Persistence:** The BM25 corpus and inverted index are serialized to `data/bm25_index.pkl` alongside a companion `data/bm25_index.manifest.json` recording document counts, chunk IDs, and a SHA-256 integrity hash. On application startup or after restore, the manifest is verified; if mismatched or missing, the index is rebuilt atomically from ChromaDB.

---

## 4. LangGraph Agentic RAG Workflow State Machine

The agentic RAG workflow is implemented as a 7-node cyclical state machine using LangGraph `StateGraph`.

```mermaid
stateDiagram-v2
    [*] --> QueryClassification: Entry Point

    QueryClassification --> DirectResponse: Greeting / Out of Scope
    QueryClassification --> AuthorizedRetrieval: Document QA / Policy Inquiry

    DirectResponse --> [*]: Return Conversational Response

    AuthorizedRetrieval --> RelevanceGrading: Retrieve Hybrid Candidates

    RelevanceGrading --> GroundedGeneration: Relevant Evidence Found
    RelevanceGrading --> QueryRewriting: Evidence Ambiguous / Insufficient (Retries < 2)
    RelevanceGrading --> FallbackResponse: Evidence Insufficient (Retries >= 2)

    QueryRewriting --> AuthorizedRetrieval: Re-query with Expanded Terms

    GroundedGeneration --> CitationVerification: Generate Answer with [C#] Citations

    CitationVerification --> VerifiedAnswer: All Citations Validated & Grounded
    CitationVerification --> FallbackResponse: Hallucinated Citations / Ungrounded

    VerifiedAnswer --> [*]: Return Answer + Citations + Full Trace
    FallbackResponse --> [*]: Return Refusal + Diagnostics + Full Trace
```

### State Machine Node Specifications

| Node Name | Input State | Transformation & Responsibility | Next State Condition |
| :--- | :--- | :--- | :--- |
| **`QueryClassification`** | Raw query | Evaluates query semantics. Categorizes into `document_qa`, `direct_greeting`, or `out_of_scope`. | `direct_greeting` $\rightarrow$ Direct Response<br/>`document_qa` $\rightarrow$ AuthorizedRetrieval |
| **`AuthorizedRetrieval`** | Query, `tenant_id`, doc filters | Performs hybrid RRF search strictly scoped to authorized documents. Records duration. | $\rightarrow$ `RelevanceGrading` |
| **`RelevanceGrading`** | Chunks, Query | LLM evaluates whether retrieved chunks contain sufficient factual evidence to resolve the inquiry. | Sufficient $\rightarrow$ `GroundedGeneration`<br/>Insufficient ($N < 2$) $\rightarrow$ `QueryRewriting`<br/>Insufficient ($N \ge 2$) $\rightarrow$ `FallbackResponse` |
| **`QueryRewriting`** | Query, rewrite count | Rewrites query by expanding acronyms, resolving coreferences, and optimizing lexical search terms. | $\rightarrow$ `AuthorizedRetrieval` |
| **`GroundedGeneration`** | Evidence chunks, Query | Enforces strict citation formatting (`[C1]`, `[C2]`) and zero external knowledge extrapolation. | $\rightarrow$ `CitationVerification` |
| **`CitationVerification`** | Generated text, Chunk metadata | Parses citation IDs, confirms presence in retrieved pool, verifies claim-level grounding, and maps to `[filename, Page X]`. | Verified $\rightarrow$ Complete<br/>Failed $\rightarrow$ `FallbackResponse` |
| **`FallbackResponse`** | Failure reason | Emits a deterministic refusal: *"I could not find sufficient verified information in the provided documents."* | $\rightarrow$ Complete |

---

## 5. Authentication, RBAC & Multi-Tenancy Subsystem

The platform provides multi-tenant logical partitioning and a three-tier role hierarchy.

```mermaid
flowchart TD
    Req([Client Request + Bearer Token + X-Tenant-ID]) --> TokenCheck{JWT Validation\nHS256 & Secret}

    TokenCheck -->|Invalid Signature / Expired| AuthErr[HTTP 401 Unauthorized]
    TokenCheck -->|Valid JWT| VersionCheck{Token Version Check\nMatches user.token_version?}

    VersionCheck -->|Mismatched: Revoked Session| RevokedErr[HTTP 401 Unauthorized: Session Revoked]
    VersionCheck -->|Matches| TenantCheck{Tenant Authorization Check\nuser.tenant_id == X-Tenant-ID?}

    TenantCheck -->|Tenant Mismatch| Deny404[HTTP 404 Not Found: Tenant Isolation]
    TenantCheck -->|Matches| RoleCheck{RBAC Role Check\nrequire_role decorator}

    RoleCheck -->|Insufficient Role| Deny403[HTTP 403 Forbidden: Insufficient Permissions]
    RoleCheck -->|Permitted| Handler[Execute Route Handler]

    subgraph DefenseInDepth ["Four-Layer Tenant Defense Fence"]
        L1["Layer 1: FastAPI Request Middleware (Tenant ID Validation)"]
        L2["Layer 2: ChromaDB Metadata Query Filter (where={'tenant_id': tid})"]
        L3["Layer 3: Post-Retrieval Security Fence (Assert tid on every chunk)"]
        L4["Layer 4: LLM Evidence Formatting Fence (Drop cross-tenant chunks)"]
    end

    Handler --> DefenseInDepth
```

### RBAC Permissions Matrix

| Operation | `admin` | `contributor` | `viewer` |
| :--- | :---: | :---: | :---: |
| Query Documents (RAG / Agentic) | Yes | Yes | Yes |
| Inspect Citation Sources | Yes | Yes | Yes |
| Upload Documents (`.pdf`, `.docx`, etc.) | Yes | Yes | No |
| Upload New Document Revision (`v2`) | Yes | Yes | No |
| Soft-Delete Document | Yes | Yes | No |
| Restore Soft-Deleted Document | Yes | Yes | No |
| Provision New User Accounts | Yes | No | No |
| Reset User Passwords / Update Roles | Yes | No | No |
| View Prometheus Metrics (`/metrics`) | Yes | No | No |

---

## 6. n8n Enterprise Workflow Automation Architecture

The n8n automation engine operates as an independent containerized service within the Docker Compose network, communicating with the FastAPI backend via authenticated webhooks and health endpoints.

```mermaid
sequenceDiagram
    autonumber
    participant Backend as FastAPI Backend
    participant N8N as n8n Container (Port 5678)
    participant Admin as External Systems / Admin Notifications

    rect rgb(240, 248, 255)
    Note over Backend,N8N: Document Lifecycle Webhook
    Backend->>Backend: Ingestion / Revision / Deletion Event
    Backend->>N8N: POST /webhook/document-lifecycle (Header: X-Webhook-Secret)
    N8N->>N8N: Authenticate Secret via Header Auth Credential
    N8N->>N8N: Switch on event_type (ingested, superseded, soft_deleted, restored)
    N8N->>Admin: Dispatch Event Notification / Audit Record
    N8N-->>Backend: 200 OK {status: "processed"}
    end

    rect rgb(255, 250, 240)
    Note over N8N,Backend: Scheduled Health Monitoring Workflow
    N8N->>N8N: Cron Schedule Trigger (Every 5 Minutes)
    N8N->>Backend: GET http://backend:8000/health
    alt Backend Healthy (200 OK)
        N8N->>N8N: Log Status Healthy & Record Metrics
    else Backend Degraded / Unreachable
        N8N->>Admin: Trigger Critical Service Alert (Email / Webhook)
    end
    end
```

### Automation Security Constraints
- **Dedicated Volume:** n8n stores workflows, execution history, and internal SQLite tables on a dedicated volume `enterprise_rag_n8n_data`, isolated from `enterprise_rag_data`.
- **Secret Encryption:** The database is encrypted using `N8N_ENCRYPTION_KEY`.
- **Webhook Authentication:** Webhook endpoints validate incoming requests against `N8N_WEBHOOK_SECRET` sent in the `X-Webhook-Secret` HTTP header.

---

## 7. Future Scope: Cloud Production Architecture (Planned)

The current platform is verified and validated in local multi-container Docker Compose environments. The architecture specification below represents the planned production target for future cloud deployment (refer to [docs/FUTURE_SCOPE.md](FUTURE_SCOPE.md)).

```mermaid
flowchart TD
    Internet([Public Internet / Enterprise Users]) --> Route53[Amazon Route 53 / DNS]
    Route53 --> EIP[Elastic IP: 54.x.x.x]

    subgraph VPC ["AWS Virtual Private Cloud (VPC: 10.0.0.0/16)"]
        subgraph PublicSubnet ["Public Subnet (10.0.1.0/24)"]
            subgraph SecurityGroup ["Security Group: enterprise-rag-sg"]
                direction TB
                SG_Rules["Inbound Rules:<br/>• Port 80 (HTTP -> HTTPS Redirect)<br/>• Port 443 (HTTPS TLS 1.2/1.3)<br/>• Port 22 (SSH restricted to Admin CIDR)<br/>Outbound: HTTPS 443 (Gemini / S3 / SSM)"]

                subgraph EC2Instance ["EC2 Instance: t4g.xlarge (ARM64)"]
                    NginxProd["Hardened Nginx Reverse Proxy<br/>Let's Encrypt TLS & Strict CSP"]
                    BackendProd["FastAPI Backend Container<br/>Non-Root raguser"]
                    N8NProd["n8n Automation Container"]
                    CW_Agent["CloudWatch Unified Agent<br/>System Metrics & Container Logs"]
                end
            end
        end

        subgraph StorageServices ["Attached AWS Storage & Recovery"]
            EBS[("Encrypted EBS Volume (gp3 50GB)<br/>/opt/enterprise-rag/data")]
            S3Backup[("Amazon S3 Bucket (Private, KMS Encrypted)<br/>s3://enterprise-rag-backups-ACCOUNT/")]
        end

        subgraph ManagementServices ["AWS Management & Security Services"]
            SSM["AWS SSM Parameter Store<br/>API Keys, JWT Secrets, Encryption Keys"]
            IAM["IAM Instance Profile<br/>Least Privilege S3 & CloudWatch Access"]
            CloudWatch["Amazon CloudWatch Dashboards & Alarms"]
        end
    end

    EIP --> SecurityGroup
    NginxProd --> BackendProd
    NginxProd --> N8NProd
    BackendProd --> EBS
    N8NProd --> EBS

    EC2Instance -.->|Assume Role| IAM
    EC2Instance -->|Fetch Secrets on Boot| SSM
    CW_Agent -->|Push Logs & Metrics| CloudWatch
    EC2Instance -->|Nightly Automated Backups| S3Backup
```

### Planned Production Hardening Specifications
1. **Host Hardening:** Ubuntu 24.04 LTS on AWS Graviton (`t4g.xlarge`), unattended security upgrades enabled, SSH password authentication disabled.
2. **Reverse Proxy:** Production Nginx terminates TLS 1.2/1.3 with Mozilla Modern cipher suites, HSTS (`max-age=63072000`), Content-Security-Policy, and IP-scoped rate limiting on `/auth/login` (5 req/min) and `/query` (30 req/min).
3. **Backup Lifecycle:** Nightly cron executes `deploy/aws/backup_to_s3.sh`, creating a quiescent snapshot of the data volume and syncing an encrypted tarball to S3 with a 30-day lifecycle rule.
4. **Disaster Recovery:** `deploy/aws/restore_from_s3.sh` supports point-in-time restoration with automated pre-restoration rollback safety snapshots.
