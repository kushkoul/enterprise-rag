# Enterprise Document Intelligence & RAG Platform: Interactive Demonstration Guide

This guide provides a reproducible, step-by-step demonstration script covering **10 distinct platform capabilities** using clean synthetic demonstration documents.

---

## 1. Demo Preparation & Environment Setup

### Step 1: Ensure Containers are Running & Healthy
```bash
docker compose --profile automation up -d
docker compose ps
```
Ensure `enterprise_rag_backend`, `enterprise_rag_frontend`, and `enterprise_rag_n8n` report `Up (healthy)`.

### Step 2: Open Application Interfaces
- **Web Application:** [http://localhost:3000](http://localhost:3000)
- **n8n Automation Engine:** [http://localhost:5678](http://localhost:5678)
- **Prometheus Metrics:** [http://localhost:3000/metrics](http://localhost:3000/metrics)

### Step 3: Standard Organizational Accounts
The platform initializes with pre-configured accounts in the user store:

| Role | Email | Permissions Scope |
| :--- | :--- | :--- |
| **Administrator** | `admin@enterprise.local` | User management, document upload, delete, restore, querying |
| **Contributor** | `contributor@enterprise.local` | Document upload, new version indexing, soft delete, restore, querying |
| **Viewer** | `viewer@enterprise.local` | Read-only querying, authorized citation inspection |

> [!TIP]
> **Setting / Resetting Account Passwords:**
> Set or reset account passwords securely without exposing them in logs or shell history:
> ```bash
> docker exec -it enterprise_rag_backend python scripts/reset_password.py --email admin@enterprise.local
> ```

---

## 2. Demonstration Scenarios

---

### Scenario 1: Admin Login & System Overview
- **Goal:** Demonstrate authentication, session creation, and system topology.
- **Steps:**
  1. Open [http://localhost:3000](http://localhost:3000) in your browser.
  2. Enter your administrator email (`admin@enterprise.local`) and your provisioned administrator password.
  3. Click **Sign In**.
- **Expected Outcome:**
  - Login succeeds with HTTP 200 and establishes an authenticated session.
  - The UI displays the platform header showing `Role: admin`, `Tenant: default`, and an active green system health badge.
  - The document registry table renders existing documents with status tags (`active`, `v1`).

---

### Scenario 2: Multi-Format Document Ingestion (PDF, DOCX, XLSX, TXT)
- **Goal:** Ingest documents across 4 distinct corporate formats with binary validation.
- **Steps:**
  1. In the **Upload Document** section, upload a sample `.docx` (e.g. `Security_Runbook.docx`).
  2. Upload a sample `.xlsx` (e.g. `Q3_Budget_Summary.xlsx`).
  3. Upload a sample `.txt` (e.g. `Engineering_Onboarding.txt`).
- **Expected Outcome:**
  - Each file passes binary magic-byte inspection and SHA-256 fingerprinting.
  - Chunks are extracted, tokenized, and embedded into ChromaDB with metadata.
  - BM25 in-memory index refreshes atomically under lock.
  - The document list updates showing file badges: `DOCX`, `XLSX`, `TXT`.

---

### Scenario 3: Scanned PDF & Local Tesseract OCR Fallback
- **Goal:** Demonstrate automatic local OCR extraction when a scanned PDF has low text density.
- **Steps:**
  1. Upload a scanned image-only PDF containing $< 20$ native text characters (e.g. `Scanned_Invoice_Receipt.pdf`).
  2. Observe backend processing logs:
     ```text
     Page 0 text density below threshold (0 chars). Triggering local Tesseract OCR fallback...
     Tesseract OCR extraction succeeded: 142 characters recovered.
     ```
- **Expected Outcome:**
  - The system detects the scanned document and renders pages at 300 DPI for local Tesseract OCR.
  - Chunks are successfully extracted and indexed into ChromaDB.
  - The document appears in the registry with valid page counts.

---

### Scenario 4: Strict Multi-Tenant Isolation
- **Goal:** Prove complete data segregation across tenants (Tenant A vs Tenant B).
- **Steps:**
  1. Upload a confidential document `Engineering_Roadmap.pdf` under tenant `engineering`.
  2. Log in as an administrator or contributor belonging to tenant `finance` (`contributor@enterprise.local` with `X-Tenant-ID: finance`).
  3. In the query box, ask: `"What are the Q4 goals in the engineering roadmap?"`
- **Expected Outcome:**
  - The 4-layer tenant defense fence filters out all `engineering` chunks at the ChromaDB metadata layer.
  - Post-retrieval security fence verifies zero cross-tenant contamination.
  - The system returns a deterministic refusal: *"I could not find this information in the provided documents."*
  - Cross-tenant document lookups return `HTTP 404 Not Found`.

---

### Scenario 5: Role-Based Access Control (RBAC)
- **Goal:** Validate permission boundaries between `admin`, `contributor`, and `viewer`.
- **Steps:**
  1. Log out and sign in with the viewer account (`viewer@enterprise.local`).
  2. Notice that the **Upload Document** and **Delete** actions are disabled or hidden in the UI.
  3. Attempt to upload via API directly using the viewer token:
     ```bash
     curl -X POST http://localhost:8000/documents/upload -H "Authorization: Bearer <viewer_token>" -F "file=@test.pdf"
     ```
- **Expected Outcome:**
  - The API responds with `HTTP 403 Forbidden: Insufficient permissions`.
  - The viewer can successfully issue queries and inspect citation sources.

---

### Scenario 6: Multi-Document Selection & Scoped Querying
- **Goal:** Query across a specific user-selected subset of documents.
- **Steps:**
  1. Log in as `admin@enterprise.local`.
  2. In the document selector bar, select **Leave Policy** and deselect all other documents.
  3. Submit query: `"How many days of medical leave are employees entitled to?"`
  4. Next, select both **Leave Policy** and **Travel Policy**. Submit query: `"What are the travel per diem rates and sick leave rules?"`
- **Expected Outcome:**
  - Query 1 searches strictly within the selected Leave Policy; citations reference only that document.
  - Query 2 aggregates evidence across both selected documents.
  - Backend logs confirm: `Enforcing document filter: ['doc_id_leave', 'doc_id_travel']`.

---

### Scenario 7: LangGraph Agentic RAG vs Standard Hybrid RAG
- **Goal:** Inspect agentic reasoning cycles and trace execution in real time.
- **Steps:**
  1. In the UI, set the workflow selector toggle to **LangGraph Agentic RAG**.
  2. Ask a policy query: `"What is the policy regarding remote work stipends?"`
  3. Expand the **Agentic Execution Trace** accordion below the response.
- **Expected Outcome:**
  - The trace visualizer renders step cards with execution durations:
    - `QueryClassification`: Categorized as `document_qa` (completed in ~12ms).
    - `AuthorizedRetrieval`: Retrieved 4 chunks via RRF (completed in ~45ms).
    - `RelevanceGrading`: Evaluated evidence sufficiency (completed in ~320ms).
    - `GroundedGeneration`: Generated answer with citations (completed in ~650ms).
    - `CitationVerification`: Confirmed claim grounding and resolved `[filename, Page X]` (completed in ~8ms).
  - Toggling to **Standard Hybrid RAG** bypasses state-machine cycles and runs linear single-pass retrieval.

---

### Scenario 8: Document Versioning & Content Deduplication
- **Goal:** Demonstrate revision tracking (`v1` $\rightarrow$ `v2`) and duplicate rejection.
- **Steps:**
  1. Upload `Employee_Handbook_v1.pdf`. System assigns version `v1`.
  2. Attempt to upload the exact identical file again.
     - **Result:** System rejects upload with `HTTP 409 Conflict: Document with identical content already exists`.
  3. Upload an updated revision `Employee_Handbook_v2.pdf` under the same logical document ID.
- **Expected Outcome:**
  - System increments version to `v2`.
  - Chunks belonging to `v1` are marked `status: superseded` in ChromaDB.
  - Subsequent queries retrieve only active `v2` chunks.

---

### Scenario 9: Soft Deletion & One-Click Document Restoration
- **Goal:** Verify reversible document deletion and index exclusion.
- **Steps:**
  1. In the document registry table, click **Delete** next to `Q3_Budget_Summary.xlsx`.
  2. Submit query: `"What was the Q3 marketing budget?"`
     - **Result:** System returns refusal; soft-deleted chunks are excluded from retrieval.
  3. Click **Restore** on the soft-deleted document.
  4. Re-submit the same query.
- **Expected Outcome:**
  - Document status updates from `soft_deleted` back to `active`.
  - In-memory BM25 index and ChromaDB vector queries immediately include restored chunks.
  - The answer is generated with full citation provenance.

---

### Scenario 10: n8n Enterprise Workflow Automation
- **Goal:** Demonstrate automated event dispatch and scheduled health monitoring in n8n.
- **Steps:**
  1. Open the n8n UI at [http://localhost:5678](http://localhost:5678).
  2. Open the **Document Lifecycle Automation** workflow.
  3. Upload or delete a document in the Enterprise RAG web UI.
  4. In n8n, click **Executions** tab.
- **Expected Outcome:**
  - A new execution appears with status `Success`.
  - The execution detail shows the received webhook payload (`document.ingested` or `document.soft_deleted`), metadata, and automated audit branch.
  - The **Health Monitoring** workflow displays periodic green execution runs every 5 minutes recording backend `/health` 200 OK statuses.
