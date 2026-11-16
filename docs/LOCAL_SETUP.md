# Enterprise Document Intelligence & RAG Platform: Local Setup & Operator Guide

This guide details the complete developer and operator workflow for building, configuring, executing, testing, and troubleshooting the Enterprise Document Intelligence & RAG Platform locally.

---

## 1. System Prerequisites

Before launching the platform, ensure your host machine satisfies the following hardware and software requirements:

| Component | Minimum Requirement | Recommended |
| :--- | :--- | :--- |
| **Operating System** | Windows 10/11 (with WSL2), macOS, or Linux | Ubuntu 22.04+ or Windows 11 WSL2 |
| **CPU** | 4 Cores (x86_64 or ARM64) | 8 Cores (for parallel embedding & OCR) |
| **RAM** | 8 GB available | 16 GB available |
| **Disk Space** | 10 GB free space | 20 GB SSD |
| **Docker Desktop** | Docker Engine 25.0+, Docker Compose v2 | Latest Docker Desktop release |
| **Python** | Python 3.14.x (if developing locally without Docker) | Python 3.14.10 |
| **Node.js** | Node.js 20+ (if running Vite frontend locally) | Node.js 22 LTS with npm |

---

## 2. Environment Configuration

The application loads runtime settings from a root `.env` file. A comprehensive template is provided in `.env.example`.

### Step 1: Initialize `.env`
```bash
# In the repository root
cp .env.example .env
```

### Step 2: Configure Environment Variables
Open `.env` in your editor and provide valid values:

```ini
# ==============================================================================
# Enterprise RAG Platform Environment Configuration
# ==============================================================================

# LLM Provider Configuration
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite

# Authentication & Security
# Generate via: python -c "import secrets; print(secrets.token_hex(32))"
JWT_SECRET_KEY=9f83a4c5e6b7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=60

# Initial Admin Password (used only on first user store initialization)
INITIAL_ADMIN_PASSWORD=your_strong_admin_password_min_8_chars

# Persistence & Storage
DATA_DIR=data

# Retrieval & Hybrid Search Tuning
TOP_K=4
DISTANCE_THRESHOLD=0.95
RRF_K=60
USE_RERANKER=false

# n8n Enterprise Workflow Automation
# Generate via: python -c "import secrets; print(secrets.token_hex(16))"
N8N_ENCRYPTION_KEY=0123456789abcdef0123456789abcdef
N8N_WEBHOOK_SECRET=fedcba9876543210fedcba9876543210
N8N_WEBHOOK_URL=http://enterprise_rag_n8n:5678/webhook/document-lifecycle
```

> [!CAUTION]
> Never commit `.env` or any production credentials into Git version control. The repository `.gitignore` strictly excludes `.env` and `*.env`.

---

## 3. Launching via Docker Compose (Recommended)

Docker Compose provides container isolation, pre-baked HuggingFace model caches, and non-root security profiles.

### Mode A: Standard Platform (Backend + Frontend)
```bash
# Build and start Backend and Frontend in detached mode
docker compose up -d --build
```

### Mode B: Full Enterprise Platform (Backend + Frontend + n8n Automation)
```bash
# Launch with the automation profile to start n8n
docker compose --profile automation up -d --build
```

### Checking Container Status
```bash
docker compose ps
```
Expected output:
```text
NAME                      IMAGE                            COMMAND                  SERVICE    STATUS
enterprise_rag_backend    enterprise-rag-backend:latest    "uvicorn app.main:ap…"   backend    Up (healthy)
enterprise_rag_frontend   enterprise-rag-frontend:latest   "/docker-entrypoint.…"   frontend   Up (healthy)
enterprise_rag_n8n        n8nio/n8n:2.47.5                 "tini -- /docker-ent…"   n8n        Up (healthy)
```

### Stopping Services
```bash
# Stop containers while preserving data volumes
docker compose down

# Stop containers and remove networks (volumes remain intact)
docker compose --profile automation down
```

> [!WARNING]
> Never run `docker compose down -v`. The `-v` flag permanently destroys the named Docker volumes containing ChromaDB, raw documents, and n8n database state.

---

## 4. Local Development Without Docker

If modifying backend or frontend code directly on the host machine:

### Backend Setup (FastAPI)
```bash
# Create and activate Python virtual environment
python -m venv .venv

# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# On macOS / Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start backend via Uvicorn with auto-reload
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Frontend Setup (React 19 + Vite)
```bash
# Navigate to frontend directory
cd frontend

# Install npm dependencies
npm install

# Start Vite development server
npm run dev
```
The Vite development server will open at `http://localhost:5173`. When developing locally, ensure `CORS_ORIGINS` in `.env` includes `http://localhost:5173`.

---

## 5. User Accounts & Role-Based Access Control

The application initializes three role-tiered accounts:

| User Email | Role | Primary Scope |
| :--- | :--- | :--- |
| `admin@enterprise.local` | `admin` | User management, document ingestion, soft deletion, restoration, metrics |
| `contributor@enterprise.local` | `contributor` | Document ingestion, revision indexing, soft deletion, restoration |
| `viewer@enterprise.local` | `viewer` | Read-only querying, citation inspection |

### Resetting Administrator Password
To safely reset the admin password without printing credentials to terminal logs:
```bash
# Inside Docker container
docker exec -it enterprise_rag_backend python scripts/reset_password.py --email admin@enterprise.local

# Or directly in local virtual environment:
python scripts/reset_password.py --email admin@enterprise.local
```
The script prompts for a new password with masked input (`getpass`) and recalculates a bcrypt hash with work factor 12, incrementing the user's `token_version` to invalidate any active sessions.

---

## 6. Verification & Automated Testing

### Health Endpoints
- **Application Health:** `http://localhost:3000/health` (or `http://localhost:8000/health`)
- **Prometheus Metrics:** `http://localhost:3000/metrics`
- **Swagger API Docs:** `http://localhost:3000/docs`
- **Frontend UI:** `http://localhost:3000`
- **n8n Automation UI:** `http://localhost:5678`

### Running the Test Suite
The repository includes an extensive automated test suite covering unit, integration, and security regressions.

```bash
# Set offline mode for sentence-transformers during local tests
$env:HF_HUB_OFFLINE="1"  # PowerShell
export HF_HUB_OFFLINE=1   # Bash

# Run the complete test suite
python -m unittest discover tests -v
```
**Current Status:** `202 passed, 1 skipped, 0 failures, 0 errors`.

### Running the End-to-End Verification Script
```bash
python scripts/e2e_verification.py
```
This automated script tests the live application across 9 checkpoints:
1. Container Health Check
2. Health Monitoring n8n Workflow Execution Check
3. Document Lifecycle n8n Webhook Listener Check
4. RBAC & Multi-Tenant Authentication Check
5. Multi-Format Document Ingestion Check (PDF, DOCX, XLSX, TXT)
6. Scanned PDF & OCR Fallback Verification
7. Multi-Document Selection & Scoped Querying Check
8. LangGraph Agentic RAG vs Standard RAG Execution Check
9. Document Versioning, Soft Deletion, & Restoration Check

---

## 7. Backup and Recovery Procedures

### Creating a Quiescent Volume Backup
The backup script pauses the backend container to ensure database consistency, mounts the volume read-only, and creates an archive in `backups/`:

```powershell
# PowerShell (Windows)
.\scripts\backup_volume.ps1
```
Resulting archive: `backups/enterprise_rag_data_YYYYMMDD_HHMMSS.tar.gz`.

### Restoring from an Archive
```powershell
# PowerShell (Windows)
.\scripts\restore_volume.ps1 -BackupFile backups\enterprise_rag_data_20261116_033000.tar.gz
```
The restoration script:
1. Verifies archive integrity and inspects paths to prevent directory traversal (`..`).
2. Creates an automatic pre-restore safety snapshot of current data.
3. Stops the backend container.
4. Restores volume contents cleanly.
5. Restarts the backend service and verifies health.

---

## 8. Troubleshooting Common Issues

### Issue 1: Port Conflict on 3000 or 5678
- **Symptom:** `Bind for 0.0.0.0:3000 failed: port is already allocated`.
- **Resolution:** Check running processes using the port:
  ```powershell
  Get-Process -Id (Get-NetTCPConnection -LocalPort 3000).OwningProcess
  ```
  Change host port mapping in `docker-compose.yml` (e.g. `3001:8080`).

### Issue 2: Hugging Face Model Download Timeout
- **Symptom:** `ReadTimeoutError` or socket failure downloading `all-MiniLM-L6-v2` during local runs.
- **Resolution:** The Docker backend container has the models pre-baked into `/app/.cache/huggingface`. In local Python virtual environments, models are downloaded once to `~/.cache/huggingface`. If testing without internet, set `HF_HUB_OFFLINE=1`.

### Issue 3: OCR Engine Missing in Local Environment
- **Symptom:** `TesseractNotFoundError: tesseract is not installed or it's not in your PATH`.
- **Resolution:** When running in Docker, Tesseract is pre-installed in the container. For local non-Docker development:
  - Windows: Install Tesseract via `winget install UB-Mannheim.TesseractOCR` and add to PATH.
  - Linux: `sudo apt-get install tesseract-ocr`.
  - macOS: `brew install tesseract`.

### Issue 4: EPERM or Execution Policy on Windows PowerShell
- **Symptom:** `File npm.ps1 cannot be loaded because running scripts is disabled on this system`.
- **Resolution:** Use `npm.cmd` explicitly or execute in PowerShell with `-ExecutionPolicy Bypass`:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  ```
