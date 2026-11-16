import json
import logging
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


class LifecycleStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    SOFT_DELETED = "soft_deleted"


@dataclass
class DocumentVersion:
    """Represents a specific version of a logical document."""
    version_id: str
    version_number: int
    document_id: str
    original_filename: str
    stored_filename: str
    document_hash: str
    file_size: int
    doc_type: str
    created_at: str
    lifecycle_status: str = LifecycleStatus.ACTIVE.value
    pages_count: Optional[int] = None
    units_count: int = 1
    chunks_count: int = 0
    chunk_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentVersion":
        return cls(
            version_id=str(data.get("version_id", "")),
            version_number=int(data.get("version_number", 1)),
            document_id=str(data.get("document_id", "")),
            original_filename=str(data.get("original_filename", data.get("filename", ""))),
            stored_filename=str(data.get("stored_filename", data.get("filename", ""))),
            document_hash=str(data.get("document_hash", "")),
            file_size=int(data.get("file_size", data.get("size", 0))),
            doc_type=str(data.get("doc_type", "pdf")),
            created_at=str(data.get("created_at", datetime.now(timezone.utc).isoformat())),
            lifecycle_status=str(data.get("lifecycle_status", LifecycleStatus.ACTIVE.value)),
            pages_count=data.get("pages_count"),
            units_count=int(data.get("units_count", 1)),
            chunks_count=int(data.get("chunks_count", 0)),
            chunk_ids=list(data.get("chunk_ids", [])),
        )


@dataclass
class LogicalDocument:
    """Represents a persistent logical document independent of specific versions or physical files."""
    document_id: str
    name: str
    created_at: str
    updated_at: str
    status: str = LifecycleStatus.ACTIVE.value
    current_version_id: str = ""
    versions: List[DocumentVersion] = field(default_factory=list)
    tenant_id: str = "default"
    owner_id: str = "system"
    is_tenant_wide: bool = True
    allowed_user_ids: List[str] = field(default_factory=list)
    allowed_writers: List[str] = field(default_factory=list)

    @property
    def current_version(self) -> Optional[DocumentVersion]:
        for v in reversed(self.versions):
            if v.version_id == self.current_version_id:
                return v
        return self.versions[-1] if self.versions else None

    @property
    def latest_version(self) -> Optional[DocumentVersion]:
        return self.versions[-1] if self.versions else None

    def can_read(self, user: Any) -> bool:
        """Determines whether a user has read access under tenant and document-level ACLs."""
        if user is None:
            return True
        user_tenant = getattr(user, "tenant_id", "default")
        if user_tenant != self.tenant_id:
            return False
        user_role = getattr(user, "role", "")
        if user_role == "admin":
            return True
        if self.is_tenant_wide:
            return True
        user_id = getattr(user, "id", "")
        if user_id and user_id == self.owner_id:
            return True
        if user_id and user_id in self.allowed_user_ids:
            return True
        return False

    def can_write(self, user: Any) -> bool:
        """Determines whether a user has write/version-upload access under tenant and document ACLs."""
        if user is None:
            return True
        user_tenant = getattr(user, "tenant_id", "default")
        if user_tenant != self.tenant_id:
            return False
        user_role = getattr(user, "role", "")
        if user_role == "viewer":
            return False
        if user_role == "admin":
            return True
        if user_role == "contributor":
            user_id = getattr(user, "id", "")
            if user_id and user_id == self.owner_id:
                return True
            if user_id and user_id in self.allowed_writers:
                return True
            if self.is_tenant_wide and not self.allowed_writers:
                return True
        return False

    def can_delete_or_restore(self, user: Any) -> bool:
        """Determines whether a user has delete or restore permissions."""
        if user is None:
            return True
        user_tenant = getattr(user, "tenant_id", "default")
        if user_tenant != self.tenant_id:
            return False
        user_role = getattr(user, "role", "")
        if user_role == "admin":
            return True
        if user_role == "contributor":
            user_id = getattr(user, "id", "")
            if user_id and user_id == self.owner_id:
                return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "name": self.name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "status": self.status,
            "current_version_id": self.current_version_id,
            "versions": [v.to_dict() for v in self.versions],
            "tenant_id": self.tenant_id,
            "owner_id": self.owner_id,
            "is_tenant_wide": self.is_tenant_wide,
            "allowed_user_ids": self.allowed_user_ids,
            "allowed_writers": self.allowed_writers,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LogicalDocument":
        versions = [DocumentVersion.from_dict(v) for v in data.get("versions", [])]
        current_v_id = str(data.get("current_version_id", ""))
        if not current_v_id and versions:
            current_v_id = versions[-1].version_id

        return cls(
            document_id=str(data.get("document_id", "")),
            name=str(data.get("name", "Untitled Document")),
            created_at=str(data.get("created_at", datetime.now(timezone.utc).isoformat())),
            updated_at=str(data.get("updated_at", datetime.now(timezone.utc).isoformat())),
            status=str(data.get("status", LifecycleStatus.ACTIVE.value)),
            current_version_id=current_v_id,
            versions=versions,
            tenant_id=str(data.get("tenant_id", "default")),
            owner_id=str(data.get("owner_id", "system")),
            is_tenant_wide=bool(data.get("is_tenant_wide", True)),
            allowed_user_ids=list(data.get("allowed_user_ids", [])),
            allowed_writers=list(data.get("allowed_writers", [])),
        )


class DocumentRegistry:
    """
    Manages document identity, version lifecycle, and persistence.
    Provides backward-compatible read/write access for legacy document_registry.json schemas
    and modern multi-version schemas.
    """

    def __init__(self, registry_path: Path):
        self.registry_path = Path(registry_path)
        self.documents: Dict[str, LogicalDocument] = {}
        self.hash_to_version_map: Dict[str, Tuple[str, str]] = {}  # hash -> (document_id, version_id)
        self.load()

    def load(self) -> None:
        """Load registry from disk. Automatically converts legacy schemas if encountered."""
        self.documents = {}
        self.hash_to_version_map = {}

        if not self.registry_path.exists():
            return

        try:
            with self.registry_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read document registry (%s). Initializing empty registry.", exc)
            return

        if not isinstance(data, dict):
            logger.warning("Registry format unrecognized. Initializing empty registry.")
            return

        # Check if modern schema
        if data.get("schema_version") == 2 and "documents" in data:
            for doc_id, doc_dict in data.get("documents", {}).items():
                doc = LogicalDocument.from_dict(doc_dict)
                self.documents[doc.document_id] = doc
                for v in doc.versions:
                    if v.document_hash:
                        self.hash_to_version_map[v.document_hash] = (doc.document_id, v.version_id)
        else:
            # Legacy schema: dict mapping sha256_hash -> {filename, size, [doc_type]}
            logger.info("Migrating legacy document registry in memory...")
            for doc_hash, meta in data.items():
                if not isinstance(meta, dict):
                    continue
                filename = meta.get("filename", f"doc_{doc_hash[:8]}")
                size = int(meta.get("size", 0))
                ext = Path(filename).suffix.lower().lstrip(".")
                doc_type = meta.get("doc_type", ext if ext in ("pdf", "docx", "txt") else "pdf")

                doc_id = f"doc_{doc_hash[:12]}"
                ver_id = f"ver_{doc_hash[:12]}_1"
                now_iso = datetime.now(timezone.utc).isoformat()

                version = DocumentVersion(
                    version_id=ver_id,
                    version_number=1,
                    document_id=doc_id,
                    original_filename=filename,
                    stored_filename=filename,
                    document_hash=doc_hash,
                    file_size=size,
                    doc_type=doc_type,
                    created_at=now_iso,
                    lifecycle_status=LifecycleStatus.ACTIVE.value,
                    pages_count=None,
                    units_count=1,
                    chunks_count=0,
                    chunk_ids=[],
                )

                logical_doc = LogicalDocument(
                    document_id=doc_id,
                    name=filename,
                    created_at=now_iso,
                    updated_at=now_iso,
                    status=LifecycleStatus.ACTIVE.value,
                    current_version_id=ver_id,
                    versions=[version],
                )

                self.documents[doc_id] = logical_doc
                self.hash_to_version_map[doc_hash] = (doc_id, ver_id)

    def save(self) -> None:
        """Atomically persist the registry using modern schema v2 with a backward-compatible legacy view."""
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

        payload: Dict[str, Any] = {
            "schema_version": 2,
            "documents": {
                doc_id: doc.to_dict()
                for doc_id, doc in self.documents.items()
            },
            "legacy_hashes": self.export_legacy_view(),
        }

        # Atomic write via temporary file
        tmp_fd, tmp_path_str = tempfile.mkstemp(
            prefix="doc_reg_",
            suffix=".tmp",
            dir=str(self.registry_path.parent)
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=4)
            shutil.move(tmp_path_str, str(self.registry_path))
        except Exception:
            if Path(tmp_path_str).exists():
                Path(tmp_path_str).unlink(missing_ok=True)
            raise

    def export_legacy_view(self) -> Dict[str, Dict[str, Any]]:
        """
        Export a legacy-compatible dict mapping document_hash -> metadata.
        Allows legacy tools or inspection scripts to read file hashes directly.
        """
        legacy: Dict[str, Dict[str, Any]] = {}
        for doc in self.documents.values():
            if doc.status == LifecycleStatus.SOFT_DELETED.value:
                continue
            curr = doc.current_version
            if curr and curr.document_hash:
                legacy[curr.document_hash] = {
                    "filename": curr.original_filename,
                    "size": curr.file_size,
                    "doc_type": curr.doc_type,
                    "document_id": doc.document_id,
                    "version_id": curr.version_id,
                }
        return legacy

    # --------------------------------------------------
    # Query & Lookup Helpers
    # --------------------------------------------------

    def get_document(self, document_id: str) -> Optional[LogicalDocument]:
        return self.documents.get(document_id)

    def get_document_by_filename(self, filename: str) -> Optional[LogicalDocument]:
        """Find a logical document by original filename (case-insensitive fallback)."""
        safe_name = Path(filename).name
        for doc in self.documents.values():
            curr = doc.current_version
            if curr and curr.original_filename == safe_name:
                return doc
        for doc in self.documents.values():
            curr = doc.current_version
            if curr and curr.original_filename.lower() == safe_name.lower():
                return doc
        return None

    def find_by_hash(self, document_hash: str) -> Optional[Tuple[LogicalDocument, DocumentVersion]]:
        """Find the document and version corresponding to a given SHA-256 hash."""
        if document_hash in self.hash_to_version_map:
            doc_id, ver_id = self.hash_to_version_map[document_hash]
            doc = self.documents.get(doc_id)
            if doc:
                for v in doc.versions:
                    if v.version_id == ver_id:
                        return doc, v
        # Full scan fallback
        for doc in self.documents.values():
            for v in doc.versions:
                if v.document_hash == document_hash:
                    self.hash_to_version_map[document_hash] = (doc.document_id, v.version_id)
                    return doc, v
        return None

    def find_version_in_document(self, document_id: str, document_hash: str) -> Optional[DocumentVersion]:
        """Check if an exact content hash already exists as a version under this logical document."""
        doc = self.documents.get(document_id)
        if not doc:
            return None
        for v in doc.versions:
            if v.document_hash == document_hash:
                return v
        return None

    def list_documents(self, include_deleted: bool = False) -> List[LogicalDocument]:
        docs = list(self.documents.values())
        if not include_deleted:
            docs = [d for d in docs if d.status != LifecycleStatus.SOFT_DELETED.value]
        return sorted(docs, key=lambda d: d.created_at, reverse=True)

    def list_documents_for_user(
        self,
        user: Any,
        include_deleted: bool = False,
        include_soft_deleted: bool = False,
    ) -> List[LogicalDocument]:
        """Returns documents belonging to user's tenant that user has permission to read."""
        if user is None:
            return self.list_documents(include_deleted=(include_deleted or include_soft_deleted))

        user_tenant = getattr(user, "tenant_id", "default")
        docs = [
            d for d in self.documents.values()
            if d.tenant_id == user_tenant and d.can_read(user)
        ]
        if not (include_deleted or include_soft_deleted):
            docs = [d for d in docs if d.status != LifecycleStatus.SOFT_DELETED.value]
        return sorted(docs, key=lambda d: d.created_at, reverse=True)

    def get_document_for_user(
        self,
        document_id: str,
        user: Any,
    ) -> Optional[LogicalDocument]:
        """
        Retrieves a document for user with tenant isolation.
        Returns None if document does not exist or belongs to another tenant (404 behavior).
        Raises PermissionError if document exists in same tenant but user lacks read permission (403 behavior).
        """
        doc = self.documents.get(document_id)
        if not doc:
            return None

        if user is None:
            return doc

        user_tenant = getattr(user, "tenant_id", "default")
        if doc.tenant_id != user_tenant:
            # Cross-tenant boundary: do not reveal existence
            return None

        if not doc.can_read(user):
            raise PermissionError("Access denied: user is not authorized to view this document.")

        return doc

    def list_versions(self, document_id: str) -> List[DocumentVersion]:
        doc = self.documents.get(document_id)
        if not doc:
            return []
        return sorted(doc.versions, key=lambda v: v.version_number)

    def get_version(self, document_id: str, version_id: str) -> Optional[DocumentVersion]:
        doc = self.documents.get(document_id)
        if not doc:
            return None
        for v in doc.versions:
            if v.version_id == version_id:
                return v
        return None

    # --------------------------------------------------
    # Mutation Operations
    # --------------------------------------------------

    def create_document(
        self,
        name: str,
        document_id: Optional[str] = None,
        tenant_id: str = "default",
        owner_id: str = "system",
        is_tenant_wide: bool = True,
        allowed_user_ids: Optional[List[str]] = None,
        allowed_writers: Optional[List[str]] = None,
    ) -> LogicalDocument:
        """Create a new logical document with stable document_id and access metadata."""
        doc_id = document_id or f"doc_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()

        doc = LogicalDocument(
            document_id=doc_id,
            name=name,
            created_at=now_iso,
            updated_at=now_iso,
            status=LifecycleStatus.ACTIVE.value,
            current_version_id="",
            versions=[],
            tenant_id=tenant_id,
            owner_id=owner_id,
            is_tenant_wide=is_tenant_wide,
            allowed_user_ids=list(allowed_user_ids or []),
            allowed_writers=list(allowed_writers or []),
        )
        self.documents[doc_id] = doc
        self.save()
        return doc

    def add_version(
        self,
        document_id: str,
        original_filename: str,
        stored_filename: str,
        document_hash: str,
        file_size: int,
        doc_type: str,
        chunk_ids: List[str],
        pages_count: Optional[int] = None,
        units_count: int = 1,
    ) -> DocumentVersion:
        """
        Add a new version to an existing logical document.
        Supersedes any previous active version.
        """
        doc = self.documents.get(document_id)
        if not doc:
            raise KeyError(f"Logical document {document_id} not found.")

        # Mark previous versions as superseded
        for v in doc.versions:
            if v.lifecycle_status == LifecycleStatus.ACTIVE.value:
                v.lifecycle_status = LifecycleStatus.SUPERSEDED.value

        next_version_num = len(doc.versions) + 1
        ver_id = f"ver_{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now(timezone.utc).isoformat()

        new_version = DocumentVersion(
            version_id=ver_id,
            version_number=next_version_num,
            document_id=document_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            document_hash=document_hash,
            file_size=file_size,
            doc_type=doc_type,
            created_at=now_iso,
            lifecycle_status=LifecycleStatus.ACTIVE.value,
            pages_count=pages_count,
            units_count=units_count,
            chunks_count=len(chunk_ids),
            chunk_ids=chunk_ids,
        )

        doc.versions.append(new_version)
        doc.current_version_id = ver_id
        doc.updated_at = now_iso
        doc.status = LifecycleStatus.ACTIVE.value

        self.hash_to_version_map[document_hash] = (document_id, ver_id)
        self.save()
        return new_version

    def soft_delete_document(self, document_id: str) -> Optional[LogicalDocument]:
        """Mark a logical document and its current versions as soft-deleted."""
        doc = self.documents.get(document_id)
        if not doc:
            return None

        doc.status = LifecycleStatus.SOFT_DELETED.value
        doc.updated_at = datetime.now(timezone.utc).isoformat()

        for v in doc.versions:
            if v.lifecycle_status == LifecycleStatus.ACTIVE.value:
                v.lifecycle_status = LifecycleStatus.SOFT_DELETED.value

        self.save()
        return doc

    def restore_document(self, document_id: str) -> Optional[LogicalDocument]:
        """Restore a soft-deleted document back to active."""
        doc = self.documents.get(document_id)
        if not doc:
            return None

        doc.status = LifecycleStatus.ACTIVE.value
        doc.updated_at = datetime.now(timezone.utc).isoformat()

        # Restore latest version to active
        if doc.versions:
            latest = doc.versions[-1]
            latest.lifecycle_status = LifecycleStatus.ACTIVE.value
            doc.current_version_id = latest.version_id

        self.save()
        return doc
