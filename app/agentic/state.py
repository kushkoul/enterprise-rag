from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict


@dataclass(frozen=True)
class SecurityContext:
    """
    Immutable server-side security context.
    Constructed exclusively from verified user credentials and server-side document registry.
    Never accepts client-supplied roles, tenant identifiers, or permission whitelists.
    """
    user_id: str
    tenant_id: str
    role: str
    permitted_doc_ids: frozenset[str]
    permitted_sources: frozenset[str]

    def __post_init__(self):
        # Guarantee permission collections are strictly immutable frozensets even if initialized with lists or sets
        object.__setattr__(self, "permitted_doc_ids", frozenset(self.permitted_doc_ids or ()))
        object.__setattr__(self, "permitted_sources", frozenset(self.permitted_sources or ()))

    def is_chunk_authorized(self, chunk_metadata: Dict[str, Any]) -> bool:
        """
        Enforces tenant isolation and document-level ACLs on any retrieved chunk.
        Guarantees that unauthorized chunks cannot bypass boundaries even across query rewrites.
        """
        chunk_tenant = chunk_metadata.get("tenant_id")
        chunk_doc_id = chunk_metadata.get("document_id")
        chunk_source = chunk_metadata.get("source")

        # 1. Tenant boundary enforcement
        if chunk_tenant is not None and chunk_tenant != self.tenant_id:
            return False
        if chunk_tenant is None and self.tenant_id != "default":
            return False

        # 2. Document-level ACL enforcement
        if chunk_doc_id is not None and chunk_doc_id not in self.permitted_doc_ids:
            return False
        if chunk_doc_id is None and chunk_source not in self.permitted_sources:
            return False

        return True


class AgenticRAGState(TypedDict):
    """
    Typed state container passed across LangGraph nodes.
    Security context is frozen on initialization and referenced by all nodes.
    """
    question: str
    original_question: str
    security_context: SecurityContext
    document_id: Optional[str]
    document_ids: Optional[List[str]]
    version_id: Optional[str]
    top_k: int
    query_category: str
    retrieved_documents: List[str]
    retrieved_metadata: List[Dict[str, Any]]
    retrieved_distances: List[float]
    graded_documents: List[str]
    graded_metadata: List[Dict[str, Any]]
    graded_distances: List[float]
    relevance_grades: List[str]
    iteration_count: int
    max_iterations: int
    rewrite_history: List[str]
    raw_answer: str
    resolved_answer: str
    sources: List[Dict[str, Any]]
    verification_status: str
    is_fallback: bool
    trace: List[str]
    trace_events: List[Dict[str, Any]]
