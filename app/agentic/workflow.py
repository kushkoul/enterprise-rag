import logging
from functools import partial
from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from app.agentic.nodes import (
    FALLBACK_ANSWER,
    authorized_retrieve_node,
    classify_query_node,
    deterministic_fallback_node,
    generate_grounded_answer_node,
    grade_relevance_node,
    rewrite_query_node,
    verify_citations_node,
)
from app.agentic.state import AgenticRAGState, SecurityContext

logger = logging.getLogger(__name__)


def route_classification(state: AgenticRAGState) -> str:
    cat = state.get("query_category")
    if cat == "document_qa":
        return "authorized_retrieve"
    elif cat == "direct_greeting":
        return END
    return "deterministic_fallback"


def route_grading(state: AgenticRAGState) -> str:
    graded_docs = state.get("graded_documents", [])
    if graded_docs:
        return "generate_grounded_answer"
    if state.get("iteration_count", 0) < state.get("max_iterations", 2):
        return "rewrite_query"
    return "deterministic_fallback"


def route_verification(state: AgenticRAGState) -> str:
    status = state.get("verification_status")
    if status == "verified":
        return END
    return "deterministic_fallback"


class AgenticRAGWorkflow:
    """
    Orchestrates the LangGraph Agentic RAG workflow with conditional cycles:
      START -> classify_query -> authorized_retrieve -> grade_relevance
             -> (if relevant) generate_grounded_answer -> verify_citations -> END
             -> (if insufficient & iter < max) rewrite_query -> authorized_retrieve (bounded cycle)
             -> (if exhausted / invalid) deterministic_fallback -> END
    """

    def __init__(self, rag_service: Any):
        self.rag_service = rag_service
        self.graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(AgenticRAGState)

        # Bind nodes with rag_service instance
        builder.add_node("classify_query", partial(classify_query_node, rag_service=self.rag_service))
        builder.add_node("authorized_retrieve", partial(authorized_retrieve_node, rag_service=self.rag_service))
        builder.add_node("grade_relevance", partial(grade_relevance_node, rag_service=self.rag_service))
        builder.add_node("rewrite_query", partial(rewrite_query_node, rag_service=self.rag_service))
        builder.add_node("generate_grounded_answer", partial(generate_grounded_answer_node, rag_service=self.rag_service))
        builder.add_node("verify_citations", partial(verify_citations_node, rag_service=self.rag_service))
        builder.add_node("deterministic_fallback", partial(deterministic_fallback_node, rag_service=self.rag_service))

        # 1. Entry edge
        builder.add_edge(START, "classify_query")

        # 2. Classification branching
        builder.add_conditional_edges(
            "classify_query",
            route_classification,
            {
                "authorized_retrieve": "authorized_retrieve",
                END: END,
                "deterministic_fallback": "deterministic_fallback",
            },
        )

        # 3. Retrieval to Grading
        builder.add_edge("authorized_retrieve", "grade_relevance")

        # 4. Grading branching (evidence sufficient vs rewrite vs fallback)
        builder.add_conditional_edges(
            "grade_relevance",
            route_grading,
            {
                "generate_grounded_answer": "generate_grounded_answer",
                "rewrite_query": "rewrite_query",
                "deterministic_fallback": "deterministic_fallback",
            },
        )

        # 5. Bounded cycle: rewrite routes back to authorized_retrieve
        builder.add_edge("rewrite_query", "authorized_retrieve")

        # 6. Generation to Citation Verification
        builder.add_edge("generate_grounded_answer", "verify_citations")

        # 7. Verification branching (verified vs fallback)
        builder.add_conditional_edges(
            "verify_citations",
            route_verification,
            {
                END: END,
                "deterministic_fallback": "deterministic_fallback",
            },
        )

        # 8. Fallback to END
        builder.add_edge("deterministic_fallback", END)

        return builder.compile()

    def run(
        self,
        question: str,
        top_k: int = 3,
        document_id: Optional[str] = None,
        version_id: Optional[str] = None,
        user: Any = None,
        document_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Executes the agentic workflow under server-constructed SecurityContext.
        Preserves backward compatibility with standard RAG response structure while
        attaching diagnostic audit metadata (trace, rewrites, iterations, trace_events).
        """
        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        user_id = getattr(user, "id", "anonymous")
        tenant_id = getattr(user, "tenant_id", "default")
        role = getattr(user, "role", "viewer")

        # Server-side security context resolution
        permitted_doc_ids: frozenset[str] = frozenset()
        permitted_sources: frozenset[str] = frozenset()
        permitted_docs = []

        if user is not None and getattr(self.rag_service, "registry", None):
            permitted_docs = self.rag_service.registry.list_documents_for_user(user, include_deleted=False)
            permitted_doc_ids = frozenset(d.document_id for d in permitted_docs)
            permitted_sources = frozenset(
                src
                for d in permitted_docs
                for src in ([getattr(d, "name", None)] + [v.original_filename for v in d.versions] + [getattr(v, "stored_filename", None) for v in d.versions])
                if src
            )

            # Explicit single document_id validation
            if document_id:
                if document_id not in permitted_doc_ids:
                    logger.warning("Unauthorized document_id attempt in agentic workflow | doc_id=%s | user=%s", document_id, user_id)
                    return {
                        "answer": FALLBACK_ANSWER,
                        "sources": [],
                        "workflow": "agentic",
                        "iterations": 0,
                        "rewrites": [],
                        "query_category": "document_qa",
                        "trace": ["security: unauthorized document_id rejected"],
                        "trace_events": [
                            {
                                "step": "SecurityContext",
                                "title": "Access Control Rejection",
                                "status": "error",
                                "duration_ms": 0.0,
                                "details": {"error": f"Unauthorized document_id: {document_id}"},
                            }
                        ],
                        "verification_status": "fallback",
                    }
                permitted_doc_ids = frozenset([document_id])
                permitted_sources = frozenset(
                    src
                    for d in permitted_docs
                    if d.document_id == document_id
                    for src in ([getattr(d, "name", None)] + [v.original_filename for v in d.versions] + [getattr(v, "stored_filename", None) for v in d.versions])
                    if src
                )

            # Explicit version_id validation
            if version_id:
                ver_authorized = any(
                    v.version_id == version_id for d in permitted_docs for v in d.versions
                )
                if not ver_authorized:
                    logger.warning("Unauthorized version_id attempt in agentic workflow | ver_id=%s | user=%s", version_id, user_id)
                    return {
                        "answer": FALLBACK_ANSWER,
                        "sources": [],
                        "workflow": "agentic",
                        "iterations": 0,
                        "rewrites": [],
                        "query_category": "document_qa",
                        "trace": ["security: unauthorized version_id rejected"],
                        "trace_events": [
                            {
                                "step": "SecurityContext",
                                "title": "Access Control Rejection",
                                "status": "error",
                                "duration_ms": 0.0,
                                "details": {"error": f"Unauthorized version_id: {version_id}"},
                            }
                        ],
                        "verification_status": "fallback",
                    }

        # Multi-document filtering & ACL scoping
        effective_doc_ids = permitted_doc_ids
        if document_ids is not None:
            requested_set = frozenset(d for d in document_ids if isinstance(d, str) and d.strip())
            if requested_set:
                if user is not None:
                    effective_doc_ids = permitted_doc_ids.intersection(requested_set)
                    if not effective_doc_ids:
                        logger.warning(
                            "Unauthorized or empty document_ids filter in agentic workflow | requested=%s | user=%s",
                            list(requested_set),
                            user_id,
                        )
                        return {
                            "answer": FALLBACK_ANSWER,
                            "sources": [],
                            "workflow": "agentic",
                            "iterations": 0,
                            "rewrites": [],
                            "query_category": "document_qa",
                            "trace": ["security: requested document_ids contain no authorized documents"],
                            "trace_events": [
                                {
                                    "step": "SecurityContext",
                                    "title": "Access Control Enforcement",
                                    "status": "error",
                                    "duration_ms": 0.0,
                                    "details": {
                                        "error": "None of the requested documents are accessible for the current user.",
                                        "requested_count": len(requested_set),
                                    },
                                }
                            ],
                            "verification_status": "fallback",
                        }
                    permitted_doc_ids = effective_doc_ids
                    if permitted_docs:
                        permitted_sources = frozenset(
                            src
                            for d in permitted_docs
                            if d.document_id in permitted_doc_ids
                            for src in ([getattr(d, "name", None)] + [v.original_filename for v in d.versions] + [getattr(v, "stored_filename", None) for v in d.versions])
                            if src
                        )
                else:
                    effective_doc_ids = requested_set

        sec_context = SecurityContext(
            user_id=user_id,
            tenant_id=tenant_id,
            role=role,
            permitted_doc_ids=permitted_doc_ids,
            permitted_sources=permitted_sources,
        )

        initial_state: AgenticRAGState = {
            "question": clean_question,
            "original_question": clean_question,
            "security_context": sec_context,
            "document_id": document_id,
            "document_ids": list(effective_doc_ids) if document_ids is not None else None,
            "version_id": version_id,
            "top_k": top_k,
            "query_category": "unknown",
            "retrieved_documents": [],
            "retrieved_metadata": [],
            "retrieved_distances": [],
            "graded_documents": [],
            "graded_metadata": [],
            "graded_distances": [],
            "relevance_grades": [],
            "iteration_count": 0,
            "max_iterations": 2,
            "rewrite_history": [],
            "raw_answer": "",
            "resolved_answer": "",
            "sources": [],
            "verification_status": "pending",
            "is_fallback": False,
            "trace": [],
            "trace_events": [],
        }

        logger.info(
            "Invoking LangGraph Agentic RAG workflow | user=%s | tenant=%s | question=%s",
            user_id,
            tenant_id,
            clean_question,
        )

        final_state = self.graph.invoke(initial_state)

        answer = (
            final_state.get("resolved_answer")
            or final_state.get("raw_answer")
            or FALLBACK_ANSWER
        )

        return {
            "answer": answer,
            "sources": final_state.get("sources", []),
            "workflow": "agentic",
            "query_category": final_state.get("query_category"),
            "iterations": final_state.get("iteration_count", 0),
            "rewrites": final_state.get("rewrite_history", []),
            "trace": final_state.get("trace", []),
            "trace_events": final_state.get("trace_events", []),
            "verification_status": final_state.get("verification_status", "unknown"),
        }
