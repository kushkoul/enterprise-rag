import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional, List

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from pydantic import BaseModel, Field

from app.auth.dependencies import (
    get_current_user,
    get_user_store,
    require_admin,
    require_contributor,
    require_viewer,
)
from app.auth.models import (
    LoginRequest,
    LoginResponse,
    Role,
    User,
    UserCreateRequest,
    UserResponse,
    UserRoleUpdateRequest,
)
from app.auth.dependencies import (
    get_current_user,
    get_current_user_optional,
    get_user_store,
    require_admin,
    require_contributor,
    require_viewer,
)
from app.auth.rate_limiter import get_login_rate_limiter
from app.automation.webhook_dispatcher import create_lifecycle_event, dispatch_webhook_event
from app.auth.security import (
    create_access_token,
    get_access_token_expire_minutes,
    is_cookie_secure,
    verify_password,
)
from app.config import get_document_registry_path, get_documents_dir
from app.ingestion.ingestion_service import DocumentIngestionService
from app.ingestion.registry import (
    DocumentRegistry,
    DocumentVersion,
    LifecycleStatus,
    LogicalDocument,
)
from app.rag_service import RAGService
from app.vectorstore.chroma_store import ChromaVectorStore
from app.observability.metrics import (
    get_metrics_exposition,
    record_document_ingestion,
    record_rag_query,
    record_verification_status,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# --------------------------------------------------
# Configuration & Services
# --------------------------------------------------

UPLOAD_DIR = get_documents_dir()
DOCUMENT_REGISTRY = get_document_registry_path()

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

vector_store = ChromaVectorStore()
rag_service = RAGService(vector_store=vector_store)
ingestion_service = DocumentIngestionService(vector_store=vector_store)


def _resolve_effective_user(user: Optional[User]) -> User:
    """Helper ensuring direct unit-test function calls without FastAPI dependency fallback to default system user."""
    if isinstance(user, User):
        return user
    return User(
        id="system",
        email="system@enterprise.local",
        hashed_password="",
        role=Role.ADMIN.value,
        tenant_id="default",
        is_active=True,
    )


# --------------------------------------------------
# Document Registry Helpers (Backward Compatibility)
# --------------------------------------------------

def get_registry() -> DocumentRegistry:
    """Instantiate a registry pointing to the configured registry path."""
    return DocumentRegistry(get_document_registry_path())


def load_document_registry() -> dict:
    """
    Backward-compatible loader returning legacy document_hash -> metadata dict.
    """
    reg = get_registry()
    return reg.export_legacy_view()


def save_document_registry(registry: dict) -> None:
    """
    Backward-compatible saver.
    """
    reg_path = get_document_registry_path()
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    with reg_path.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)


def calculate_file_hash(file_path: Path) -> str:
    """Calculate SHA-256 hash of a file in 1 MB chunks."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()


# --------------------------------------------------
# Request Models
# --------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Question to ask about the uploaded documents.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of document chunks to retrieve.",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional document ID to restrict retrieval scope to.",
    )
    version_id: Optional[str] = Field(
        default=None,
        description="Optional version ID to retrieve from a historical version.",
    )
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval scope to.",
    )
    workflow: Optional[str] = Field(
        default="standard",
        description="RAG workflow mode: 'standard' or 'agentic'.",
    )


# --------------------------------------------------
# Authentication Endpoints
# --------------------------------------------------

@router.post("/auth/login", response_model=LoginResponse)
def login(login_req: LoginRequest, response: Response, request: Request = None):
    """
    Authenticate user via email and password.
    Enforces brute-force rate limiting.
    Returns JWT bearer token and sets secure HttpOnly cookie.
    """
    rate_limiter = get_login_rate_limiter()
    client_ip = request.client.host if (request and request.client) else "127.0.0.1"
    rate_key = f"{client_ip}:{login_req.email.lower().strip()}"

    is_blocked, retry_after = rate_limiter.is_blocked(rate_key)
    if is_blocked:
        logger.warning("Throttled login attempt from ip=%s for email=%s", client_ip, login_req.email)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many failed login attempts. Please try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    store = get_user_store()
    user = store.get_user_by_email(login_req.email)
    if not user or not verify_password(login_req.password, user.hashed_password):
        rate_limiter.record_failure(rate_key)
        logger.warning("Failed login attempt for email=%s", login_req.email)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        logger.warning("Login rejected for deactivated account: %s", login_req.email)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated.",
        )

    # Successful login: reset rate limiter for this key
    rate_limiter.record_success(rate_key)

    token = create_access_token({
        "sub": user.id,
        "email": user.email,
        "role": user.role,
        "tenant_id": user.tenant_id,
        "ver": getattr(user, "token_version", 1),
    })

    # Set secure HttpOnly cookie with SameSite=Lax
    # Secure flag is enabled in production/staging and configurable via COOKIE_SECURE
    cookie_secure = is_cookie_secure()
    cookie_max_age = get_access_token_expire_minutes() * 60

    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        samesite="lax",
        secure=cookie_secure,
        max_age=cookie_max_age,
    )

    logger.info("User authenticated successfully | id=%s | email=%s | role=%s | tenant=%s | secure_cookie=%s", user.id, user.email, user.role, user.tenant_id, cookie_secure)

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "email": user.email,
            "role": user.role,
            "tenant_id": user.tenant_id,
            "is_active": user.is_active,
            "created_at": user.created_at,
        },
    }


@router.post("/auth/logout")
def logout(
    response: Response,
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """
    Logs out user by clearing the authentication cookie and revoking active token sessions.
    """
    if current_user:
        store = get_user_store()
        store.revoke_user_sessions(current_user.id)
    response.delete_cookie(
        key="access_token",
        httponly=True,
        samesite="lax",
        secure=is_cookie_secure(),
    )
    return {"message": "Logged out successfully."}


@router.get("/auth/me", response_model=UserResponse)
def get_current_user_profile(current_user: User = Depends(get_current_user)):
    """Returns the authenticated user's profile and active role."""
    return {
        "id": current_user.id,
        "email": current_user.email,
        "role": current_user.role,
        "tenant_id": current_user.tenant_id,
        "is_active": current_user.is_active,
        "created_at": current_user.created_at,
    }


# --------------------------------------------------
# User Management Endpoints (Admin Only)
# --------------------------------------------------

@router.get("/users")
def list_tenant_users(current_user: User = Depends(require_admin)):
    """List users belonging to the current administrator's tenant."""
    store = get_user_store()
    users = store.list_users(tenant_id=current_user.tenant_id)
    return {
        "users": [
            {
                "id": u.id,
                "email": u.email,
                "role": u.role,
                "tenant_id": u.tenant_id,
                "is_active": u.is_active,
                "created_at": u.created_at,
            }
            for u in users
        ],
        "total": len(users),
    }


@router.post("/users", status_code=status.HTTP_201_CREATED)
def create_tenant_user(req: UserCreateRequest, current_user: User = Depends(require_admin)):
    """Create a new user within the administrator's tenant."""
    store = get_user_store()
    tenant_id = current_user.tenant_id
    try:
        new_user = store.create_user(
            email=req.email,
            password=req.password,
            role=req.role,
            tenant_id=tenant_id,
        )
        logger.info("Administrator %s created user %s (%s) in tenant %s", current_user.id, new_user.id, new_user.email, tenant_id)
        return {
            "id": new_user.id,
            "email": new_user.email,
            "role": new_user.role,
            "tenant_id": new_user.tenant_id,
            "is_active": new_user.is_active,
            "created_at": new_user.created_at,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.patch("/users/{user_id}/role")
def update_tenant_user_role(
    user_id: str,
    req: UserRoleUpdateRequest,
    current_user: User = Depends(require_admin),
):
    """Update role or status of a user within the administrator's tenant."""
    store = get_user_store()
    target = store.get_user_by_id(user_id)
    if not target or target.tenant_id != current_user.tenant_id:
        raise HTTPException(status_code=404, detail="User not found.")

    if target.id == current_user.id and req.role and req.role != Role.ADMIN.value:
        tenant_admins = [
            u for u in store.list_users(tenant_id=current_user.tenant_id)
            if u.role == Role.ADMIN.value and u.is_active and u.id != current_user.id
        ]
        if not tenant_admins:
            raise HTTPException(status_code=400, detail="Cannot demote the sole active administrator of a tenant.")

    try:
        updated = store.update_user(user_id, role=req.role, is_active=req.is_active)
        return {
            "id": updated.id,
            "email": updated.email,
            "role": updated.role,
            "tenant_id": updated.tenant_id,
            "is_active": updated.is_active,
            "created_at": updated.created_at,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# --------------------------------------------------
# Health Endpoint
# --------------------------------------------------

@router.get("/health")
def health_check():
    """
    Lightweight health and readiness probe.
    Verifies API availability and core storage accessibility.
    """
    try:
        if vector_store is None or vector_store.client is None:
            raise HTTPException(
                status_code=503,
                detail="Vector store client is not initialized",
            )
        if not get_documents_dir().exists():
            raise HTTPException(
                status_code=503,
                detail="Upload storage directory is unavailable",
            )
        return {
            "status": "healthy",
            "service": "enterprise-rag-backend",
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Health probe failure: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=f"Service unhealthy: {exc}",
        )


@router.get("/metrics")
def prometheus_metrics():
    """
    Expose Prometheus-compatible operational metrics.
    Scraped by Prometheus server, AWS CloudWatch agent, or diagnostic probes.
    """
    content = get_metrics_exposition()
    return Response(
        content=content,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# --------------------------------------------------
# Query Endpoint
# --------------------------------------------------

@router.post("/query")
def query_documents(
    request: QueryRequest,
    current_user: Optional[User] = Depends(get_current_user),
):
    user = _resolve_effective_user(current_user)

    logger.info(
        "Received query request | user=%s | tenant=%s | question_len=%d | top_k=%d | doc_id=%s | ver_id=%s",
        user.id,
        user.tenant_id,
        len(request.question),
        request.top_k,
        request.document_id,
        request.version_id,
    )

    reg = get_registry()

    # Pre-check explicit document_id if provided
    if request.document_id:
        doc = reg.get_document(request.document_id)
        if not doc or doc.tenant_id != user.tenant_id:
            # Cross-tenant document query: return 404 to avoid leaking existence
            raise HTTPException(status_code=404, detail="Document not found.")
        if not doc.can_read(user):
            raise HTTPException(status_code=403, detail="Access denied: user is not authorized to query this document.")

    # Pre-check explicit document_ids if provided
    validated_doc_ids: Optional[List[str]] = None
    if request.document_ids is not None:
        cleaned_ids = [d.strip() for d in request.document_ids if isinstance(d, str) and d.strip()]
        validated_doc_ids = []
        for did in cleaned_ids:
            doc = reg.get_document(did)
            if not doc or doc.tenant_id != user.tenant_id:
                # Cross-tenant document query: return 404 to avoid leaking existence
                raise HTTPException(status_code=404, detail=f"Document '{did}' not found.")
            if not doc.can_read(user):
                raise HTTPException(status_code=403, detail=f"Access denied: user is not authorized to query document '{did}'.")
            if doc.status != LifecycleStatus.SOFT_DELETED.value:
                validated_doc_ids.append(did)

    if request.version_id:
        target_doc = None
        for d in reg.documents.values():
            for v in d.versions:
                if v.version_id == request.version_id:
                    target_doc = d
                    break
            if target_doc:
                break
        if not target_doc or target_doc.tenant_id != user.tenant_id:
            raise HTTPException(status_code=404, detail="Document version not found.")
        if not target_doc.can_read(user):
            raise HTTPException(status_code=403, detail="Access denied: user is not authorized to query this document version.")

    query_start_time = time.time()
    try:
        result = rag_service.query(
            question=request.question,
            top_k=request.top_k,
            document_id=request.document_id,
            version_id=request.version_id,
            user=user,
            workflow=request.workflow or "standard",
            document_ids=validated_doc_ids,
        )

        query_duration = time.time() - query_start_time
        record_rag_query(
            workflow=request.workflow or "standard",
            status="success",
            duration_seconds=query_duration,
        )
        if isinstance(result, dict) and "verification_status" in result:
            record_verification_status(result["verification_status"])

        logger.info("Query completed successfully for user %s | duration=%.3fs", user.id, query_duration)
        return result

    except ValueError as error:
        record_rag_query(workflow=request.workflow or "standard", status="bad_request", duration_seconds=time.time() - query_start_time)
        logger.warning("Query rejected: %s", error)
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )
    except RuntimeError as error:
        record_rag_query(workflow=request.workflow or "standard", status="runtime_error", duration_seconds=time.time() - query_start_time)
        logger.error("RAG service error: %s", error)
        raise HTTPException(
            status_code=503,
            detail=str(error),
        )
    except Exception:
        record_rag_query(workflow=request.workflow or "standard", status="internal_error", duration_seconds=time.time() - query_start_time)
        logger.exception("Unexpected error while processing query")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the request.",
        )


# --------------------------------------------------
# Document Management Endpoints
# --------------------------------------------------

@router.get("/documents")
def list_documents(
    include_deleted: bool = False,
    current_user: Optional[User] = Depends(get_current_user),
):
    """
    List logical documents scoped to current user's tenant and read permissions.
    """
    user = _resolve_effective_user(current_user)
    reg = get_registry()
    docs = reg.list_documents_for_user(user, include_deleted=include_deleted)

    documents = []
    for doc in docs:
        curr = doc.current_version
        fname = curr.original_filename if curr else doc.name
        size = curr.file_size if curr else 0
        doc_hash = curr.document_hash if curr else ""
        doc_type = curr.doc_type if curr else "pdf"
        version_num = curr.version_number if curr else 1

        documents.append(
            {
                "document_id": doc.document_id,
                "name": doc.name,
                "filename": fname,
                "size": size,
                "document_hash": doc_hash,
                "doc_type": doc_type,
                "status": doc.status,
                "version": version_num,
                "current_version_id": doc.current_version_id,
                "total_versions": len(doc.versions),
                "created_at": doc.created_at,
                "updated_at": doc.updated_at,
                "tenant_id": doc.tenant_id,
                "owner_id": doc.owner_id,
                "is_tenant_wide": doc.is_tenant_wide,
            }
        )

    return {
        "documents": documents,
        "total": len(documents),
    }


@router.get("/documents/{document_id}")
def get_document(
    document_id: str,
    current_user: Optional[User] = Depends(get_current_user),
):
    """Get logical document details including its version history."""
    user = _resolve_effective_user(current_user)
    reg = get_registry()
    doc = reg.get_document(document_id) or reg.get_document_by_filename(document_id)
    if not doc or doc.tenant_id != user.tenant_id:
        raise HTTPException(status_code=404, detail="Document not found.")
    if not doc.can_read(user):
        raise HTTPException(status_code=403, detail="Access denied: user is not authorized to view this document.")
    return doc.to_dict()


@router.get("/documents/{document_id}/versions")
def list_document_versions(
    document_id: str,
    current_user: Optional[User] = Depends(get_current_user),
):
    """List all versions of a logical document."""
    user = _resolve_effective_user(current_user)
    reg = get_registry()
    doc = reg.get_document(document_id) or reg.get_document_by_filename(document_id)
    if not doc or doc.tenant_id != user.tenant_id:
        raise HTTPException(status_code=404, detail="Document not found.")
    if not doc.can_read(user):
        raise HTTPException(status_code=403, detail="Access denied: user is not authorized to view this document.")
    return {
        "document_id": doc.document_id,
        "versions": [v.to_dict() for v in doc.versions],
        "total": len(doc.versions),
    }


@router.get("/documents/{document_id}/versions/{version_id}")
def get_document_version(
    document_id: str,
    version_id: str,
    current_user: Optional[User] = Depends(get_current_user),
):
    """Get specific version metadata for a logical document."""
    user = _resolve_effective_user(current_user)
    reg = get_registry()
    doc = reg.get_document(document_id) or reg.get_document_by_filename(document_id)
    if not doc or doc.tenant_id != user.tenant_id:
        raise HTTPException(status_code=404, detail="Document not found.")
    if not doc.can_read(user):
        raise HTTPException(status_code=403, detail="Access denied: user is not authorized to view this document.")
    ver = reg.get_version(doc.document_id, version_id)
    if not ver:
        raise HTTPException(status_code=404, detail="Version not found.")
    return ver.to_dict()


# --------------------------------------------------
# Delete & Restore Endpoints
# --------------------------------------------------

@router.delete("/documents/{filename}")
def delete_document(
    filename: str,
    current_user: Optional[User] = Depends(get_current_user),
):
    """
    Soft-delete a document by document_id or filename.
    Marks document and its chunks as soft-deleted without physically purging historical files.
    """
    user = _resolve_effective_user(current_user)
    safe_name = Path(filename).name
    reg = get_registry()

    doc = reg.get_document(filename) or reg.get_document_by_filename(safe_name)
    if not doc or doc.tenant_id != user.tenant_id:
        raise HTTPException(status_code=404, detail="Document not found.")

    if not doc.can_delete_or_restore(user):
        raise HTTPException(status_code=403, detail="Access denied: user lacks permission to delete this document.")

    doc_id = doc.document_id
    doc_name = doc.name

    try:
        # Soft delete in registry
        reg.soft_delete_document(doc_id)

        # Mark only active chunks in ChromaDB as soft_deleted; superseded historical versions remain superseded
        vector_store.update_where_metadata(
            where={"$and": [{"document_id": doc_id}, {"status": LifecycleStatus.ACTIVE.value}]},
            updates={"status": LifecycleStatus.SOFT_DELETED.value, "is_current": False},
        )
        # Also update any legacy chunks stored with source = doc_name lacking version status
        vector_store.update_where_metadata(
            where={"$and": [{"source": doc_name}, {"status": {"$ne": LifecycleStatus.SUPERSEDED.value}}]},
            updates={"status": LifecycleStatus.SOFT_DELETED.value, "is_current": False},
        )

        # Refresh BM25 index
        rag_service.refresh_retriever()

        logger.info("Document soft-deleted successfully | doc_id=%s | filename=%s | user=%s", doc_id, doc_name, user.id)

        # Dispatch n8n document.deleted event (non-blocking)
        try:
            event = create_lifecycle_event(
                event_type="document.deleted",
                tenant_id=user.tenant_id,
                filename=doc_name,
                status="success",
                document_id=doc_id,
            )
            dispatch_webhook_event(event)
        except Exception as webhook_err:
            logger.warning("n8n delete webhook dispatch error: %s", webhook_err)

        return {
            "message": "Document deleted successfully.",
            "filename": doc_name,
            "document_id": doc_id,
            "status": "soft_deleted",
        }
    except Exception:
        logger.exception("Failed to soft-delete document | doc_id=%s", doc_id)
        raise HTTPException(status_code=500, detail="Failed to delete document.")


@router.post("/documents/{document_id}/restore")
def restore_document(
    document_id: str,
    current_user: Optional[User] = Depends(get_current_user),
):
    """
    Restore a soft-deleted document back to active.
    Restores its latest version's chunks in ChromaDB and refreshes retrieval index.
    """
    user = _resolve_effective_user(current_user)
    reg = get_registry()
    doc = reg.get_document(document_id) or reg.get_document_by_filename(document_id)
    if not doc or doc.tenant_id != user.tenant_id:
        raise HTTPException(status_code=404, detail="Document not found.")

    if not doc.can_delete_or_restore(user):
        raise HTTPException(status_code=403, detail="Access denied: user lacks permission to restore this document.")

    try:
        reg.restore_document(doc.document_id)

        current_ver = doc.current_version
        if current_ver and current_ver.chunk_ids:
            vector_store.update_chunk_metadata(
                current_ver.chunk_ids,
                {"status": LifecycleStatus.ACTIVE.value, "is_current": True},
            )
        else:
            vector_store.update_where_metadata(
                where={"$and": [{"document_id": doc.document_id}, {"version_id": doc.current_version_id}]},
                updates={"status": LifecycleStatus.ACTIVE.value, "is_current": True},
            )

        rag_service.refresh_retriever()

        logger.info("Document restored successfully | doc_id=%s | user=%s", doc.document_id, user.id)

        # Dispatch n8n document.restored event (non-blocking)
        try:
            event = create_lifecycle_event(
                event_type="document.restored",
                tenant_id=user.tenant_id,
                filename=doc.name,
                status="success",
                document_id=doc.document_id,
                version_id=doc.current_version_id,
            )
            dispatch_webhook_event(event)
        except Exception as webhook_err:
            logger.warning("n8n restore webhook dispatch error: %s", webhook_err)

        return {
            "message": "Document restored successfully.",
            "document_id": doc.document_id,
            "status": "active",
        }
    except Exception:
        logger.exception("Failed to restore document | doc_id=%s", doc.document_id)
        raise HTTPException(status_code=500, detail="Failed to restore document.")


# --------------------------------------------------
# Document Upload Endpoint
# --------------------------------------------------

@router.post("/documents/upload")
def upload_document(
    file: UploadFile = File(...),
    document_id: Optional[str] = Form(None),
    name: Optional[str] = Form(None),
    current_user: Optional[User] = Depends(require_contributor),
):
    user = _resolve_effective_user(current_user)
    if user.role == Role.VIEWER.value:
        raise HTTPException(status_code=403, detail="Permission denied: viewers cannot upload documents.")

    target_doc_id = document_id if isinstance(document_id, str) and document_id.strip() else None
    target_name = name if isinstance(name, str) and name.strip() else None

    logger.info(
        "Document upload request received | filename=%s | doc_id=%s | user=%s | tenant=%s",
        file.filename,
        target_doc_id,
        user.id,
        user.tenant_id,
    )

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    file_ext = Path(file.filename).suffix.lower()
    allowed_extensions = {".pdf", ".docx", ".txt"}

    if file_ext not in allowed_extensions:
        logger.warning("Upload rejected: unsupported file type | filename=%s", file.filename)
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Supported formats: PDF, DOCX, TXT.",
        )

    safe_filename = Path(file.filename).name
    docs_dir = get_documents_dir()

    # Save to a temporary file first for validation and hashing
    tmp_fd, tmp_file_path_str = tempfile.mkstemp(
        prefix="upload_",
        suffix=file_ext,
        dir=str(docs_dir),
    )
    tmp_file_path = Path(tmp_file_path_str)

    try:
        total_size = 0
        first_chunk = True

        with os.fdopen(tmp_fd, "wb") as buffer:
            while chunk := file.file.read(1024 * 1024):
                if first_chunk:
                    if file_ext == ".pdf":
                        if not (chunk.startswith(b"%PDF-") or chunk.startswith(b"\xef\xbb\xbf%PDF-")):
                            raise HTTPException(
                                status_code=400,
                                detail="Invalid PDF content: file header missing %PDF- signature.",
                            )
                    elif file_ext == ".docx":
                        if not chunk.startswith(b"PK\x03\x04"):
                            raise HTTPException(
                                status_code=400,
                                detail="Invalid DOCX content: file header missing PK\\x03\\x04 signature.",
                            )
                    elif file_ext == ".txt":
                        if b"\x00" in chunk:
                            raise HTTPException(
                                status_code=400,
                                detail="Invalid TXT content: file contains binary NUL bytes.",
                            )
                    first_chunk = False

                if file_ext == ".txt" and b"\x00" in chunk:
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid TXT content: file contains binary NUL bytes.",
                    )

                total_size += len(chunk)
                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File size exceeds the 10 MB limit.",
                    )

                buffer.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        # Calculate document hash
        document_hash = calculate_file_hash(tmp_file_path)
        logger.info("Document hash calculated | filename=%s | hash=%s", safe_filename, document_hash)

        reg = get_registry()

        # --------------------------------------------------
        # Duplicate & Version Routing Logic
        # --------------------------------------------------
        target_doc: Optional[LogicalDocument] = None

        if target_doc_id:
            # Explicit target document specified
            target_doc = reg.get_document(target_doc_id)
            if not target_doc or target_doc.tenant_id != user.tenant_id:
                raise HTTPException(status_code=404, detail="Target document not found.")

            if not target_doc.can_write(user):
                raise HTTPException(status_code=403, detail="Access denied: user lacks write permission on this document.")

            # Idempotent check: if content hash matches an existing version of this document
            existing_ver = reg.find_version_in_document(target_doc.document_id, document_hash)
            if existing_ver:
                logger.info(
                    "Exact duplicate version uploaded idempotently | doc_id=%s | ver_id=%s",
                    target_doc.document_id,
                    existing_ver.version_id,
                )
                tmp_file_path.unlink(missing_ok=True)
                return {
                    "filename": existing_ver.original_filename,
                    "doc_type": existing_ver.doc_type,
                    "document_id": target_doc.document_id,
                    "version_id": existing_ver.version_id,
                    "version": existing_ver.version_number,
                    "chunks_created": existing_ver.chunks_count,
                    "pages_processed": existing_ver.pages_count,
                    "status": "success",
                    "is_duplicate": True,
                }
        else:
            # Standalone upload: check if exact hash already exists in current tenant
            match = reg.find_by_hash(document_hash)
            if match:
                existing_doc, existing_ver = match
                if existing_doc.tenant_id == user.tenant_id and existing_doc.status == LifecycleStatus.ACTIVE.value:
                    logger.warning(
                        "Duplicate document rejected | filename=%s | original=%s",
                        safe_filename,
                        existing_ver.original_filename,
                    )
                    tmp_file_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "message": "Document already exists.",
                            "existing_filename": existing_ver.original_filename,
                            "document_id": existing_doc.document_id,
                        },
                    )

            # Create new logical document scoped to current user and tenant
            doc_id = f"doc_{uuid.uuid4().hex[:12]}"
            doc_name = target_name or safe_filename
            target_doc = reg.create_document(
                name=doc_name,
                document_id=doc_id,
                tenant_id=user.tenant_id,
                owner_id=user.id,
                is_tenant_wide=True,
            )

        # --------------------------------------------------
        # Ingestion & Version Persistence
        # --------------------------------------------------
        next_version_num = len(target_doc.versions) + 1
        stored_filename = (
            safe_filename
            if next_version_num == 1 and not (docs_dir / safe_filename).exists()
            else f"{target_doc.document_id}_v{next_version_num}_{safe_filename}"
        )
        final_stored_path = docs_dir / stored_filename
        shutil.move(str(tmp_file_path), str(final_stored_path))

        # Transition previous active version's chunks to superseded
        prev_active_ver = target_doc.current_version
        if prev_active_ver and prev_active_ver.chunk_ids:
            vector_store.update_chunk_metadata(
                prev_active_ver.chunk_ids,
                {"status": LifecycleStatus.SUPERSEDED.value, "is_current": False},
            )

        # Ingest document with tenant and owner propagation
        created_chunk_ids = []
        try:
            res = ingestion_service.ingest_document(
                file_path=str(final_stored_path),
                document_id=target_doc.document_id,
                version_id="ver_pending",
                version_number=next_version_num,
                is_current=True,
                status=LifecycleStatus.ACTIVE.value,
                original_filename=safe_filename,
                tenant_id=user.tenant_id,
                owner_id=target_doc.owner_id,
                is_tenant_wide=target_doc.is_tenant_wide,
            )
            created_chunk_ids = res.get("chunk_ids", [])

            # Register new version
            new_version = reg.add_version(
                document_id=target_doc.document_id,
                original_filename=safe_filename,
                stored_filename=stored_filename,
                document_hash=document_hash,
                file_size=total_size,
                doc_type=res.get("doc_type", file_ext.lstrip(".")),
                chunk_ids=created_chunk_ids,
                pages_count=res.get("pages_processed"),
                units_count=res.get("units_processed", 1),
            )

            # Finalize version_id on newly inserted chunks
            if created_chunk_ids:
                vector_store.update_chunk_metadata(
                    created_chunk_ids,
                    {"version_id": new_version.version_id},
                )

            # Refresh retriever
            rag_service.refresh_retriever()

            logger.info(
                "Document version indexed successfully | doc_id=%s | ver=%d | chunks=%d | tenant=%s",
                target_doc.document_id,
                next_version_num,
                len(created_chunk_ids),
                user.tenant_id,
            )

            # Dispatch n8n document.ingested / document.version_created event (non-blocking)
            try:
                lifecycle_event_type = "document.version_created" if next_version_num > 1 else "document.ingested"
                event = create_lifecycle_event(
                    event_type=lifecycle_event_type,
                    tenant_id=user.tenant_id,
                    filename=safe_filename,
                    status="success",
                    document_id=target_doc.document_id,
                    version_id=new_version.version_id,
                    pages_processed=res.get("pages_processed"),
                    chunks_created=res.get("chunks_created"),
                )
                dispatch_webhook_event(event)
            except Exception as webhook_err:
                logger.warning("n8n webhook dispatch error: %s", webhook_err)

            # Record ingestion metrics
            record_document_ingestion(doc_type=res.get("doc_type", file_ext.lstrip(".")), status="success")

            return {
                "filename": safe_filename,
                "doc_type": res.get("doc_type", file_ext.lstrip(".")),
                "pages_processed": res.get("pages_processed"),
                "units_processed": res.get("units_processed"),
                "chunks_created": res.get("chunks_created"),
                "document_id": target_doc.document_id,
                "version_id": new_version.version_id,
                "version": next_version_num,
                "status": "success",
            }

        except Exception as ingest_error:
            # Clean up chunks and restore previous active version if ingestion failed
            record_document_ingestion(doc_type=file_ext.lstrip("."), status="failed")
            logger.error("Ingestion failed, rolling back | error=%s", ingest_error)
            # Dispatch n8n document.ingestion_failed event (non-blocking)
            try:
                event = create_lifecycle_event(
                    event_type="document.ingestion_failed",
                    tenant_id=user.tenant_id if user else "default",
                    filename=safe_filename,
                    status="failed",
                    document_id=target_doc.document_id if target_doc else None,
                    error=ingest_error,
                )
                dispatch_webhook_event(event)
            except Exception as webhook_err:
                logger.warning("n8n failure webhook dispatch error: %s", webhook_err)

            if created_chunk_ids:
                try:
                    vector_store.collection.delete(ids=created_chunk_ids)
                except Exception as del_err:
                    logger.warning("Error cleaning up created chunks: %s", del_err)

            if prev_active_ver and prev_active_ver.chunk_ids:
                try:
                    vector_store.update_chunk_metadata(
                        prev_active_ver.chunk_ids,
                        {"status": LifecycleStatus.ACTIVE.value, "is_current": True},
                    )
                except Exception as restore_err:
                    logger.warning("Error restoring previous chunks: %s", restore_err)

            final_stored_path.unlink(missing_ok=True)
            rag_service.refresh_retriever()
            raise ingest_error

    except HTTPException:
        if tmp_file_path.exists():
            tmp_file_path.unlink(missing_ok=True)
        raise

    except ValueError as error:
        logger.warning("Document ingestion rejected | filename=%s | error=%s", safe_filename, error)
        if tmp_file_path.exists():
            tmp_file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:
        logger.exception("Unexpected document ingestion error | filename=%s", safe_filename)
        if tmp_file_path.exists():
            tmp_file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Document processing failed.",
        )

    finally:
        file.file.close()


@router.post("/documents/{document_id}/upload_version")
def upload_document_version(
    document_id: str,
    file: UploadFile = File(...),
    current_user: Optional[User] = Depends(require_contributor),
):
    """Explicit endpoint to upload a new version for a specific document ID."""
    return upload_document(file=file, document_id=document_id, current_user=current_user)
