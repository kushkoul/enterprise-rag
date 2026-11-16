# Enterprise n8n Workflow Automation Architecture

This directory contains version-controlled workflow exports, security specifications, and operational documentation for n8n workflow automation integrated with the Enterprise Document Intelligence & RAG Platform.

---

## 1. Architecture Overview

n8n is integrated as an optional, isolated container service deployed alongside FastAPI, ChromaDB, and React.

```
┌─────────────────────────────────┐                 ┌─────────────────────────────────┐
│     FastAPI Backend Service     │                 │        n8n Container            │
│  (app/api/routes.py, port 8000) │                 │   (image: n8nio/n8n:2.47.5)     │
└────────────────┬────────────────┘                 └────────────────┬────────────────┘
                 │                                                   │
                 │ 1. POST /webhook/document-lifecycle               │
                 │    (authenticated via X-N8N-Webhook-Secret)       │
                 ├──────────────────────────────────────────────────►│
                 │                                                   │
                 │ 2. GET /health (Scheduled every 15m)              │
                 │◄──────────────────────────────────────────────────┤
                 │                                                   │
                 ▼                                                   ▼
┌─────────────────────────────────┐                 ┌─────────────────────────────────┐
│ Named Volume: enterprise_rag_   │                 │ Named Volume: enterprise_rag_   │
│ data (/app/data)                │                 │ n8n_data (/home/node/.n8n)      │
│ [Isolated: Never mounted in n8n]│                 │ [Isolated: SQLite + Creds]      │
└─────────────────────────────────┘                 └─────────────────────────────────┘
```

### Security Boundaries
1. **Network Isolation**: n8n editor port is bound to `127.0.0.1:5678` (localhost only). It is never exposed on `0.0.0.0` or public interfaces.
2. **Volume Isolation**: n8n mounts only `enterprise_rag_n8n_data`. It does **not** mount ChromaDB vector files, document storage, the Docker socket, or host filesystem paths.
3. **Data Sanitization**: Webhook payloads contain strictly sanitized lifecycle metadata (`event_id`, `event_type`, `tenant_id`, `document_id`, `version_id`, `filename`, `status`, `timestamp`). Raw text, embeddings, document contents, passwords, and JWTs are strictly excluded.
4. **Header Authentication**: FastAPI authenticates to n8n webhooks using a shared secret transmitted via the `X-N8N-Webhook-Secret` header.
5. **Non-Blocking Resilience**: Webhook dispatch errors or n8n container downtime never disrupt, fail, or roll back document ingestion in FastAPI.
6. **Delivery & Idempotency Semantics**:
   - **Dispatcher**: Operates on **at-least-once** delivery semantics with bounded retries (2 attempts, 2.0s timeout).
   - **Sliding-Window Deduplication**: The `Validate Event Schema` Code node tracks recent `event_id` records in n8n static storage (`$getWorkflowStaticData('global')`) across up to 500 entries, preventing duplicate executions upon transient webhook replays.
   - Note: This provides single-node durable idempotency; distributed multi-master clusters would require external shared deduplication state.


---

## 2. Workflows Included

### Workflow A: Document Lifecycle Automation
- **File**: `workflows/document_lifecycle_workflow.json`
- **Trigger**: Authenticated Webhook (`POST /webhook/document-lifecycle`).
- **Processing**:
  1. Validates payload schema and required fields (`event_id`, `event_type`, `tenant_id`, `filename`, `status`, `timestamp`).
  2. Defense-in-depth sanitization: strips any prohibited content fields.
  3. Branches conditionally:
     - `document.ingested`: Records audit trail, formats completion summary (`document_id`, `version_id`, `chunks_created`), and triggers success notification.
     - `document.ingestion_failed`: Formats high-priority security alert with error type and tenant ID, and triggers on-call alert.

### Workflow B: System Health Monitoring
- **File**: `workflows/health_monitoring_workflow.json`
- **Trigger**: Schedule Trigger (every 15 minutes).
- **Processing**:
  1. Calls `GET http://backend:8000/health`.
  2. Evaluates response status (`status == "healthy"`).
  3. Success Branch: Records operational status and logs uptime audit.
  4. Failure Branch: Flags critical system outage and triggers notification.

---

## 3. Local Deployment & Operational Commands

### 3.1 Startup with Docker Compose
n8n is assigned to the `automation` profile to keep it off the default application startup path.

To start n8n along with the core application:
```bash
docker compose --profile automation up -d
```

To start only n8n while backend is running:
```bash
docker compose --profile automation up -d n8n
```

To shut down n8n:
```bash
docker compose --profile automation stop n8n
```

### 3.2 Accessing the n8n Editor
Once started, access the n8n UI at:
```
http://127.0.0.1:5678/
```

---

## 4. Initial Credential & Workflow Import Setup

### Step 1: Set Up Header Auth Credential in n8n
1. Open n8n UI (`http://127.0.0.1:5678`).
2. Navigate to **Credentials** -> **New Credential** -> Select **Header Auth**.
3. Configure:
   - **Name**: `Header Auth account`
   - **Header Name**: `X-N8N-Webhook-Secret`
   - **Header Value**: Value of `N8N_WEBHOOK_SECRET` from your `.env` file.
4. Save the credential.

### Step 2: Import Workflows
1. In n8n, navigate to **Workflows** -> **Import from File**.
2. Select `automation/n8n/workflows/document_lifecycle_workflow.json`.
3. In the "Document Lifecycle Webhook" node, link the created Header Auth credential.
4. Toggle the workflow to **Active**.
5. Repeat for `automation/n8n/workflows/health_monitoring_workflow.json` and toggle to **Active**.

---

## 5. Backup & Recovery

### 5.1 Backing Up n8n Data Volume
n8n stores its SQLite database, workflow definitions, and encrypted credentials in `/home/node/.n8n` inside the `enterprise_rag_n8n_data` named volume.

To back up the volume:
```powershell
docker run --rm -v enterprise_rag_n8n_data:/data -v ${PWD}/backups:/backup alpine tar czf /backup/n8n_backup_$(Get-Date -Format 'yyyyMMdd_HHmmss').tar.gz -C /data .
```

### 5.2 Preserving the Encryption Key
All credentials in the SQLite database are encrypted using `N8N_ENCRYPTION_KEY`.
- The encryption key is stored in `.env` (gitignored).
- **IMPORTANT**: If the encryption key is lost, stored credentials cannot be decrypted even if the database is restored. Securely store `N8N_ENCRYPTION_KEY` in your password manager or key vault.

### 5.3 Restoring n8n Volume
```powershell
# 1. Stop container
docker compose --profile automation stop n8n

# 2. Restore data into volume
docker run --rm -v enterprise_rag_n8n_data:/data -v ${PWD}/backups:/backup alpine sh -c "rm -rf /data/* && tar xzf /backup/<backup_file>.tar.gz -C /data"

# 3. Ensure identical N8N_ENCRYPTION_KEY is in .env, then restart
docker compose --profile automation up -d n8n
```

---

## 6. Security Audit & Production Hardening

### Running n8n Security Audit
When the n8n container is running, execute the built-in security audit:
```bash
docker compose --profile automation exec n8n n8n audit
```
This inspects workflows for:
- Unauthenticated or exposed public webhooks.
- Risky nodes (e.g., Execute Command).
- Credential security and missing environment flags.

### Production HTTPS Requirements
For production deployments:
1. Terminate TLS at a reverse proxy (e.g. Nginx, Traefik, or AWS ALB) using valid SSL/TLS certificates.
2. Update n8n environment variables in production:
   - `N8N_PROTOCOL=https`
   - `N8N_HOST=n8n.yourcompany.com`
   - `WEBHOOK_URL=https://n8n.yourcompany.com/`
   - `N8N_SECURE_COOKIE=true`
3. Generate high-entropy 256-bit secrets for `N8N_ENCRYPTION_KEY` and `N8N_WEBHOOK_SECRET` via `openssl rand -hex 32`.
