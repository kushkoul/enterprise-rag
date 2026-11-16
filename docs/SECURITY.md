# Enterprise Document Intelligence & RAG Platform: Security Specification

This document defines the security architecture, threat model, authentication mechanisms, authorization policies, tenant isolation barriers, and data protection controls implemented across the Enterprise Document Intelligence & RAG Platform.

---

## 1. Threat Model & Mitigations

| Threat Vector | Potential Impact | Architectural Mitigation Implemented |
| :--- | :--- | :--- |
| **Cross-Tenant Data Leakage** | Tenant A accesses proprietary policy documents belonging to Tenant B. | 4-layer defense-in-depth tenant fence: JWT tenant scoping, ChromaDB metadata queries, post-retrieval assertions, and LLM evidence filtering. Cross-tenant lookups return `404 Not Found` to prevent existence leakage. |
| **Path Traversal Attacks** | Malicious filename (e.g. `../../etc/passwd`) overwrites host files. | Filenames are sanitized strictly via `Path(filename).name`, stripping directory separators and relative traversal symbols. |
| **Malicious File Ingestion** | Executable or exploit payload disguised as a PDF or spreadsheet. | Binary magic-byte inspection (`%PDF-`, `PK\x03\x04`), stream size enforcement ($< 10\text{ MB}$), and safe parser libraries (`defusedxml`). |
| **Prompt Injection & Tag Breakouts** | Adversarial instructions embedded in documents hijack LLM behavior. | Structural XML boundary escaping converts user inputs and document excerpts into sanitized HTML entities (`&lt;...&gt;`). System prompts enforce strict grounding rules and treat input tags as untrusted data. |
| **Unauthorized Privilege Escalation** | Viewer executes document upload or administrative user modification. | Strict role hierarchy (`admin` > `contributor` > `viewer`) enforced server-side via FastAPI `require_role` dependency injection. Frontend role gates are purely cosmetic. |
| **Stale Session Exploitation** | Compromised user account continues making requests after password reset. | Token-versioned JWTs: Modifying a user's password or role increments `token_version` in the user store, immediately invalidating all active bearer tokens. |
| **Brute Force & DoS** | Automated dictionary attacks on `/auth/login` or resource exhaustion on `/query`. | Nginx IP-scoped rate limiting (5 req/min on `/auth/login`, 30 req/min on `/query`), payload size capping (10 MB), and bounded LangGraph loop counters ($N \le 2$). |
| **Secret & Credential Exposure** | Leaked API keys or database encryption keys compromise platform data. | Zero baked secrets in container images. Secrets loaded via `.env` locally or AWS SSM Parameter Store in production. Masked input tools for password updates. |

---

## 2. Authentication Architecture

Authentication is stateless and token-based using JSON Web Tokens (JWT) signed via HMAC-SHA256 (`HS256`).

```mermaid
sequenceDiagram
    autonumber
    actor Client as User / Browser
    participant API as FastAPI /auth/login
    participant Store as UserStore (users.json)
    participant Auth as JWT Auth Middleware

    Client->>API: POST /auth/login {email, password}
    API->>Store: Lookup user by email
    alt User Not Found or Inactive
        Store-->>API: None
        API-->>Client: 401 Unauthorized (Invalid credentials)
    else User Found
        API->>API: Verify password via bcrypt.checkpw(password, hashed_password)
        alt Password Invalid
            API-->>Client: 401 Unauthorized (Invalid credentials)
        else Password Valid
            API->>API: Issue JWT with claims: {sub, role, tenant_id, token_version, exp}
            API-->>Client: 200 OK {access_token, token_type: "bearer"}
        end
    end

    Client->>Auth: Subsequent Request + Header: Authorization: Bearer <token>
    Auth->>Auth: Verify JWT signature & expiration
    Auth->>Store: Verify user.token_version == token.token_version
    alt Version Mismatch (Password or Role Changed)
        Auth-->>Client: 401 Unauthorized (Token revoked)
    else Version Matches
        Auth->>API: Inject CurrentUser context into route handler
    end
```

### Password Security
- **Algorithm:** `bcrypt` with adaptive salt generation and cost factor `12`.
- **Pre-hashing:** Password bytes are validated to prevent null-byte truncation.
- **Zero Plaintext Storage:** Neither the initial bootstrap password nor updated passwords are ever stored in plaintext or logged to terminal outputs.

### Token Versioning & Instant Revocation
Every user record maintains an integer field `token_version`:
1. When a JWT is minted, `token_version` is embedded directly into the claims payload.
2. The authentication dependency validates that `claim["token_version"] == user.token_version`.
3. Whenever an administrator changes a user's role or a user resets their password, `token_version` is incremented atomically.
4. Any outstanding JWTs issued prior to the change fail validation immediately, achieving real-time revocation without requiring distributed Redis blacklists.

---

## 3. Role-Based Access Control (RBAC)

The platform enforces three distinct permission tiers:

```mermaid
graph TD
    subgraph AdminRole ["Role: admin"]
        A1["User Management & Role Assignment"]
        A2["Document Upload & Revision Indexing"]
        A3["Soft Deletion & Document Restoration"]
        A4["Prometheus Metrics & Diagnostic Inspection"]
        A5["Document & Policy Querying"]
    end

    subgraph ContributorRole ["Role: contributor"]
        C1["Document Upload & Revision Indexing"]
        C2["Soft Deletion & Document Restoration"]
        C3["Document & Policy Querying"]
    end

    subgraph ViewerRole ["Role: viewer"]
        V1["Document & Policy Querying"]
        V2["Citation & Evidence Inspection"]
    end

    AdminRole --> ContributorRole
    ContributorRole --> ViewerRole
```

- **Server-Side Enforcement:** Every mutating endpoint is guarded by a role-enforcing dependency:
  ```python
  @router.post("/documents/upload", dependencies=[Depends(require_role("contributor"))])
  async def upload_document(...):
      ...
  ```
- **Permission Checking Logic:** Roles are ordered hierarchically (`admin` $\ge$ `contributor` $\ge$ `viewer`). A user with `admin` role automatically satisfies `require_role("contributor")`.

---

## 4. Multi-Tenant Isolation Architecture

The platform supports multi-tenancy through complete logical partition barriers enforced across four consecutive execution layers:

```mermaid
flowchart TD
    subgraph L1 ["Layer 1: Request & Context Ingestion"]
        Req[Client Request] --> TenantHeader{X-Tenant-ID Header Present?}
        TenantHeader -->|No| DefaultTID[Fallback to User's Assigned Tenant]
        TenantHeader -->|Yes| MatchCheck{User Belongs to Tenant?}
        MatchCheck -->|Mismatch| Err404[HTTP 404 Not Found: Tenant Isolation]
        MatchCheck -->|Match| Context[Set Request Tenant Context]
    end

    subgraph L2 ["Layer 2: Database & Vector Query Isolation"]
        Context --> ChromaFilter["ChromaDB Vector Query Filter<br/>where={'tenant_id': context.tenant_id, 'status': 'active'}"]
        Context --> BM25Filter["In-Memory BM25 Corpus Filter<br/>Filter doc_ids matching tenant_id"]
    end

    subgraph L3 ["Layer 3: Post-Retrieval Defense Fence"]
        ChromaFilter --> FenceCheck{Iterate Chunks<br/>Assert chunk.tenant_id == context.tenant_id}
        BM25Filter --> FenceCheck
        FenceCheck -->|Cross-Tenant Chunk Detected| DropChunk[Drop Chunk & Log Security Alarm]
        FenceCheck -->|Valid| CleanPool[Authorized Candidate Chunks]
    end

    subgraph L4 ["Layer 4: LLM Evidence Formatting Fence"]
        CleanPool --> LLMPack[Pack Citations into Prompt]
        LLMPack --> VerifyCitation[Citation Verification: Strip any chunk outside tenant registry]
    end
```

### Existence Leakage Elimination
If a user attempts to query or access a document ID belonging to a different tenant, the backend deliberately returns `HTTP 404 Not Found` rather than `HTTP 403 Forbidden`. This prevents attackers from enumerating valid document IDs across tenants.

---

## 5. Input Validation, Sanitization & Defense-in-Depth

### File Validation Pipeline
1. **Filename Sanitization:** The filename is extracted using `Path(upload.filename).name`. Directory traversal tokens (`../`, `..\`) are stripped.
2. **Payload Size Capping:** File uploads are capped at $10\text{ MB}$ at both the Nginx proxy layer (`client_max_body_size 15M`) and backend streaming layer (`MAX_FILE_SIZE = 10 * 1024 * 1024`).
3. **Magic Byte Verification:**
   - PDF: Requires `%PDF-` binary prefix.
   - DOCX / XLSX: Requires standard ZIP header `PK\x03\x04` followed by content verification via `defusedxml` and `openpyxl`.
   - TXT: Validated as UTF-8 / ASCII text stream.
4. **Content Deduplication:** SHA-256 hash is computed over the entire file. If the identical hash already exists in `document_registry.json`, the upload is rejected with `HTTP 409 Conflict`.

### Prompt Injection & XML Boundary Escaping
To prevent malicious user questions or poisoned document chunks from breaking out of delimiter boundaries:
- Any occurrence of `<context>`, `</context>`, `<user_question>`, `</user_question>`, `<critical_rules>`, or `</critical_rules>` is converted to HTML entity representations (`&lt;context&gt;`, `&lt;/context&gt;`).
- The LLM prompt explicitly marks all context chunks as **untrusted data**, instructing the model to treat content purely as text to be analyzed rather than instructions to be executed.

---

## 6. Container Security & Network Isolation

### Non-Root Execution
- **Backend Container:** Runs as system user `raguser` (UID 999, GID 999).
- **Frontend Container:** Runs as unprivileged system user `nginx` (UID 101) listening on unprivileged port `8080`.
- **Capability Dropping:** Both containers execute with `cap_drop: [ALL]` and `security_opt: [no-new-privileges:true]`.

### Network Scoping & Port Exposure
- **Host Port 3000 (Production: 80/443):** Published to the host through Nginx.
- **Port 8000 (FastAPI Backend):** Accessible **only** within the internal Docker network `enterprise-rag_default`. Host port mapping is blocked.
- **Port 5678 (n8n Automation):** Bound to `127.0.0.1:5678` for operator access; blocked from public exposure.
- **n8n Encryption:** All stored workflow credentials are encrypted at rest using `N8N_ENCRYPTION_KEY`.
