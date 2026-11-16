import logging
import re
import time
from typing import Any, Dict, List, Optional

from app.agentic.state import AgenticRAGState, SecurityContext
from app.generation.prompt import build_rag_prompt

logger = logging.getLogger(__name__)

FALLBACK_ANSWER = "I could not find this information in the provided documents."

CITATION_PATTERN = re.compile(r"\[C(\d+)\]")


# ---------------------------------------------------------------------------
# Node 1: Query Classification
# ---------------------------------------------------------------------------

def classify_query_node(state: AgenticRAGState, rag_service: Any) -> Dict[str, Any]:
    """
    Classifies incoming user query into:
      - 'direct_greeting': conversational greetings answerable directly
      - 'out_of_scope': empty or unanswerable queries
      - 'document_qa': factual/enterprise questions requiring document retrieval
    """
    t0 = time.perf_counter()
    q_raw = state["question"].strip()
    q_lower = q_raw.lower().rstrip("?!.")

    trace = list(state.get("trace", []))
    trace_events = list(state.get("trace_events", []))
    greetings = {"hi", "hello", "hey", "greetings", "good morning", "good afternoon", "good evening"}

    if not q_raw:
        trace.append("classified: out_of_scope (empty)")
        trace_events.append({
            "step": "classify_query",
            "title": "Query Classification",
            "status": "completed",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "details": {
                "category": "out_of_scope",
                "description": "Empty or whitespace-only query.",
            },
        })
        return {
            "query_category": "out_of_scope",
            "trace": trace,
            "trace_events": trace_events,
        }

    if q_lower in greetings:
        trace.append("classified: direct_greeting")
        trace_events.append({
            "step": "classify_query",
            "title": "Query Classification",
            "status": "completed",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "details": {
                "category": "direct_greeting",
                "description": "Conversational greeting handled directly without retrieval.",
            },
        })
        return {
            "query_category": "direct_greeting",
            "raw_answer": "Hello! I am your enterprise document intelligence assistant. How can I assist you with your documents today?",
            "resolved_answer": "Hello! I am your enterprise document intelligence assistant. How can I assist you with your documents today?",
            "sources": [],
            "verification_status": "verified",
            "is_fallback": False,
            "trace": trace,
            "trace_events": trace_events,
        }

    trace.append("classified: document_qa")
    trace_events.append({
        "step": "classify_query",
        "title": "Query Classification",
        "status": "completed",
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": {
            "category": "document_qa",
            "description": "Classified as document-grounded enterprise question.",
        },
    })
    return {
        "query_category": "document_qa",
        "trace": trace,
        "trace_events": trace_events,
    }


# ---------------------------------------------------------------------------
# Node 2: Authorized Document Retrieval
# ---------------------------------------------------------------------------

def authorized_retrieve_node(state: AgenticRAGState, rag_service: Any) -> Dict[str, Any]:
    """
    Executes hybrid retrieval bounded strictly by the immutable server-side SecurityContext.
    Enforces post-retrieval defense-in-depth authorization pruning before passing state.
    Supports single document_id and multi-document document_ids filters.
    """
    t0 = time.perf_counter()
    trace = list(state.get("trace", []))
    trace_events = list(state.get("trace_events", []))
    ctx: SecurityContext = state["security_context"]
    query = state["question"]
    doc_id = state.get("document_id")
    doc_ids = state.get("document_ids")
    ver_id = state.get("version_id")
    top_k = state.get("top_k", 3)

    # 1. Build where filter scoped to tenant boundary and selected documents
    where_filter: Optional[dict] = None
    target_sources = list(ctx.permitted_sources)
    if ver_id:
        where_filter = {"version_id": ver_id}
    elif doc_id:
        base_conditions = [
            {"status": {"$ne": "superseded"}},
            {"status": {"$ne": "soft_deleted"}},
        ]
        if ctx.tenant_id != "default":
            base_conditions.append({"tenant_id": ctx.tenant_id})
        if target_sources:
            src_clause = {"source": target_sources[0]} if len(target_sources) == 1 else {"source": {"$in": target_sources}}
            base_conditions.append({
                "$or": [
                    {"document_id": doc_id},
                    src_clause,
                ]
            })
        else:
            base_conditions.append({"document_id": doc_id})
        where_filter = {"$and": base_conditions}
    elif doc_ids:
        # Multi-document selection filter
        base_conditions = [
            {"status": {"$ne": "superseded"}},
            {"status": {"$ne": "soft_deleted"}},
        ]
        if ctx.tenant_id != "default":
            base_conditions.append({"tenant_id": ctx.tenant_id})
        target_doc_ids = list(doc_ids)
        if target_sources:
            id_clause = {"document_id": target_doc_ids[0]} if len(target_doc_ids) == 1 else {"document_id": {"$in": target_doc_ids}}
            src_clause = {"source": target_sources[0]} if len(target_sources) == 1 else {"source": {"$in": target_sources}}
            base_conditions.append({
                "$or": [id_clause, src_clause]
            })
        else:
            if len(target_doc_ids) == 1:
                base_conditions.append({"document_id": target_doc_ids[0]})
            else:
                base_conditions.append({"document_id": {"$in": target_doc_ids}})
        where_filter = {"$and": base_conditions}
    else:
        # If user is in a tenant but has zero permitted documents, retrieval cannot match any documents
        if ctx.tenant_id != "default" and not ctx.permitted_doc_ids:
            trace.append("authorized_retrieve: user has 0 permitted documents in tenant; returning 0 chunks")
            trace_events.append({
                "step": "authorized_retrieve",
                "title": "Authorized Retrieval",
                "status": "warning",
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "details": {
                    "chunks_retrieved": 0,
                    "reason": "User has zero permitted documents in tenant.",
                },
            })
            return {
                "retrieved_documents": [],
                "retrieved_metadata": [],
                "retrieved_distances": [],
                "trace": trace,
                "trace_events": trace_events,
            }

        base_conditions = [
            {"status": {"$ne": "superseded"}},
            {"status": {"$ne": "soft_deleted"}},
        ]
        if ctx.tenant_id != "default":
            base_conditions.append({"tenant_id": ctx.tenant_id})
            base_conditions.append({"document_id": {"$in": list(ctx.permitted_doc_ids)}})
        where_filter = {"$and": base_conditions}

    hybrid_top_k = top_k * 5 if getattr(rag_service, "use_reranker", False) else top_k

    results = rag_service.hybrid_retriever.search(
        question=query,
        top_k=hybrid_top_k,
        where=where_filter,
    )

    documents = results.get("documents", [[]])[0]
    metadata = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    # 2. Strict Post-Retrieval Defense-in-Depth Authorization Fence
    # Revalidates every candidate chunk against tenant_id and permitted_doc_ids
    auth_indices = []
    for i, m in enumerate(metadata):
        if ctx.is_chunk_authorized(m):
            auth_indices.append(i)
        else:
            logger.warning(
                "Security fence intercepted unauthorized chunk | tenant=%s | doc_id=%s | user=%s",
                m.get("tenant_id"),
                m.get("document_id"),
                ctx.user_id,
            )

    documents = [documents[i] for i in auth_indices]
    metadata = [metadata[i] for i in auth_indices]
    distances = [distances[i] for i in auth_indices if i < len(distances)]

    # 3. CrossEncoder Reranking
    if getattr(rag_service, "use_reranker", False) and getattr(rag_service, "reranker", None) and documents:
        rerank_results = rag_service.reranker.rerank(
            query=query,
            documents=documents,
            metadatas=metadata,
            distances=distances,
            top_k=top_k,
        )
        documents = rerank_results.get("documents", [[]])[0]
        metadata = rerank_results.get("metadatas", [[]])[0]
        distances = rerank_results.get("distances", [[]])[0]
    else:
        documents = documents[:top_k]
        metadata = metadata[:top_k]
        distances = distances[:top_k]

    trace.append(f"authorized_retrieve: {len(documents)} chunks retrieved for query '{query}'")

    candidate_sources = sorted(list({m.get("source", "Unknown") for m in metadata}))
    trace_events.append({
        "step": "authorized_retrieve",
        "title": "Authorized Retrieval",
        "status": "completed" if documents else "warning",
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": {
            "query": query,
            "chunks_retrieved": len(documents),
            "sources": candidate_sources,
            "selected_documents_count": len(doc_ids) if doc_ids else None,
        },
    })

    return {
        "retrieved_documents": documents,
        "retrieved_metadata": metadata,
        "retrieved_distances": distances,
        "trace": trace,
        "trace_events": trace_events,
    }


# ---------------------------------------------------------------------------
# Node 3: Retrieval Relevance Grading
# ---------------------------------------------------------------------------

def grade_relevance_node(state: AgenticRAGState, rag_service: Any) -> Dict[str, Any]:
    """
    Grades retrieved chunks for relevance to the current query.
    Filters out irrelevant chunks and determines whether evidence is sufficient to answer.
    """
    t0 = time.perf_counter()
    trace = list(state.get("trace", []))
    trace_events = list(state.get("trace_events", []))
    documents = state.get("retrieved_documents", [])
    metadata = state.get("retrieved_metadata", [])
    distances = state.get("retrieved_distances", [])
    threshold = getattr(rag_service, "similarity_threshold", 0.95)

    graded_docs = []
    graded_metas = []
    graded_dists = []
    relevance_grades = []

    q_tokens = set(re.findall(r"\w+", state["question"].lower()))

    for i, doc in enumerate(documents):
        dist = distances[i] if i < len(distances) else 0.5
        doc_tokens = set(re.findall(r"\w+", doc.lower()))
        token_overlap = bool(q_tokens.intersection(doc_tokens))

        # A chunk is graded relevant if within similarity threshold AND has topical alignment
        is_relevant = (dist <= threshold) and (dist < threshold * 0.9 or token_overlap or len(q_tokens) == 0)

        if is_relevant:
            graded_docs.append(doc)
            graded_metas.append(metadata[i])
            graded_dists.append(dist)
            relevance_grades.append("relevant")
        else:
            relevance_grades.append("irrelevant")

    trace.append(f"grade_relevance: {len(graded_docs)}/{len(documents)} chunks graded relevant")

    trace_events.append({
        "step": "grade_relevance",
        "title": "Relevance Grading",
        "status": "completed" if graded_docs else "retry",
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": {
            "total_candidates": len(documents),
            "relevant_chunks": len(graded_docs),
            "threshold": threshold,
        },
    })

    return {
        "graded_documents": graded_docs,
        "graded_metadata": graded_metas,
        "graded_distances": graded_dists,
        "relevance_grades": relevance_grades,
        "trace": trace,
        "trace_events": trace_events,
    }


# ---------------------------------------------------------------------------
# Node 4: Query Rewriting
# ---------------------------------------------------------------------------

def rewrite_query_node(state: AgenticRAGState, rag_service: Any) -> Dict[str, Any]:
    """
    Reformulates the query when retrieved evidence is insufficient.
    Increments iteration count and retains the user's original security scope.
    """
    t0 = time.perf_counter()
    trace = list(state.get("trace", []))
    trace_events = list(state.get("trace_events", []))
    current_iter = state.get("iteration_count", 0) + 1
    old_query = state["question"]
    rewrite_history = list(state.get("rewrite_history", []))

    # Strip conversational noise to isolate core entity terms
    filler_phrases = [
        "what is the", "tell me about", "can you explain", "please provide",
        "i need to know", "what are the", "how does", "could you find",
        "information regarding", "details on", "what is", "where is",
    ]
    cleaned = old_query.lower()
    for filler in filler_phrases:
        cleaned = cleaned.replace(filler, "")
    cleaned = cleaned.strip(" ?!,.:")

    keywords = [w for w in re.findall(r"\w+", cleaned) if len(w) > 2]
    if keywords:
        rewritten_query = " ".join(keywords)
    else:
        rewritten_query = f"{old_query} overview specification"

    # Avoid generating identical query in loop
    if rewritten_query == old_query:
        rewritten_query = f"{old_query} details"

    rewrite_history.append(f"Iter {current_iter}: '{old_query}' -> '{rewritten_query}'")
    trace.append(f"rewrite_query (iter {current_iter}): '{old_query}' -> '{rewritten_query}'")

    trace_events.append({
        "step": "rewrite_query",
        "title": f"Query Rewriting (Iteration {current_iter})",
        "status": "rewritten",
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": {
            "iteration": current_iter,
            "original_query": old_query,
            "rewritten_query": rewritten_query,
        },
    })

    return {
        "question": rewritten_query,
        "iteration_count": current_iter,
        "rewrite_history": rewrite_history,
        "trace": trace,
        "trace_events": trace_events,
    }


# ---------------------------------------------------------------------------
# Node 5: Grounded Answer Generation
# ---------------------------------------------------------------------------

def generate_grounded_answer_node(state: AgenticRAGState, rag_service: Any) -> Dict[str, Any]:
    """
    Generates answer conditioned strictly on authorized, relevant evidence.
    Re-verifies security boundaries before passing context to the LLM.
    """
    t0 = time.perf_counter()
    trace = list(state.get("trace", []))
    trace_events = list(state.get("trace_events", []))
    ctx: SecurityContext = state["security_context"]
    graded_docs = state.get("graded_documents", [])
    graded_metas = state.get("graded_metadata", [])

    # Defense-in-depth: Revalidate that no unauthorized chunks bypassed earlier nodes
    sanitized_docs = []
    sanitized_metas = []
    for doc, meta in zip(graded_docs, graded_metas):
        if ctx.is_chunk_authorized(meta):
            sanitized_docs.append(doc)
            sanitized_metas.append(meta)
        else:
            logger.error("CRITICAL: Unauthorized chunk leaked into generation node | user=%s", ctx.user_id)

    if not sanitized_docs:
        trace.append("generate_grounded_answer: zero authorized chunks available; bypassing to fallback")
        trace_events.append({
            "step": "generate_grounded_answer",
            "title": "Grounded Answer Generation",
            "status": "fallback",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "details": {
                "evidence_chunks_count": 0,
                "reason": "Zero authorized chunks available.",
            },
        })
        return {
            "raw_answer": FALLBACK_ANSWER,
            "resolved_answer": FALLBACK_ANSWER,
            "sources": [],
            "is_fallback": True,
            "verification_status": "fallback",
            "trace": trace,
            "trace_events": trace_events,
        }

    prompt = build_rag_prompt(
        question=state["original_question"],
        retrieved_documents=sanitized_docs,
        retrieved_metadata=sanitized_metas,
    )

    answer = rag_service.llm.generate(prompt)
    trace.append("generate_grounded_answer: LLM generated answer")

    trace_events.append({
        "step": "generate_grounded_answer",
        "title": "Grounded Answer Generation",
        "status": "completed",
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": {
            "evidence_chunks_count": len(sanitized_docs),
            "model": getattr(rag_service.llm, "model", "gemini-3.1-flash-lite"),
        },
    })

    return {
        "raw_answer": answer,
        "trace": trace,
        "trace_events": trace_events,
    }


# ---------------------------------------------------------------------------
# Node 6: Answer and Citation Verification
# ---------------------------------------------------------------------------

def verify_citations_node(state: AgenticRAGState, rag_service: Any) -> Dict[str, Any]:
    """
    Verifies that generated citations map to actual retrieved chunks and builds clean sources.
    Fails verification if citations reference nonexistent chunks or evidence is unsupported.
    """
    t0 = time.perf_counter()
    trace = list(state.get("trace", []))
    trace_events = list(state.get("trace_events", []))
    raw_answer = state.get("raw_answer", "").strip()
    graded_metas = state.get("graded_metadata", [])

    if not raw_answer or raw_answer == FALLBACK_ANSWER:
        trace.append("verify_citations: fallback response detected")
        trace_events.append({
            "step": "verify_citations",
            "title": "Citation Verification",
            "status": "fallback",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "details": {
                "status": "fallback",
                "citations_count": 0,
            },
        })
        return {
            "resolved_answer": FALLBACK_ANSWER,
            "sources": [],
            "verification_status": "fallback",
            "is_fallback": True,
            "trace": trace,
            "trace_events": trace_events,
        }

    found_cids = [int(m) for m in CITATION_PATTERN.findall(raw_answer)]
    valid_cids = [cid for cid in found_cids if 1 <= cid <= len(graded_metas)]

    # If answer claims facts with citations but every citation ID is hallucinated / out of range
    if found_cids and not valid_cids:
        trace.append(f"verify_citations: hallucinated citations detected {found_cids}; routing to fallback")
        trace_events.append({
            "step": "verify_citations",
            "title": "Citation Verification",
            "status": "failed",
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "details": {
                "status": "failed",
                "hallucinated_citations_count": len(found_cids),
            },
        })
        return {
            "resolved_answer": FALLBACK_ANSWER,
            "sources": [],
            "verification_status": "failed",
            "is_fallback": True,
            "trace": trace,
            "trace_events": trace_events,
        }

    # Resolve bracket citations to source documents and page locations
    def replace_citation(match):
        cid = int(match.group(1))
        if 1 <= cid <= len(graded_metas):
            m = graded_metas[cid - 1]
            source = m.get("source", "Unknown")
            location = m.get("location")
            if not location:
                page = m.get("page_number", "Unknown")
                location = f"Page {page}"
            return f"[{source}, {location}]"
        return ""

    resolved_answer = CITATION_PATTERN.sub(replace_citation, raw_answer)
    resolved_answer = re.sub(r" +", " ", resolved_answer).strip()

    # Build clean deduplicated source list
    sources = []
    seen_sources = set()
    distances = state.get("graded_distances", [])

    for idx, meta in enumerate(graded_metas):
        source = meta.get("source", "Unknown document")
        location = meta.get("location")
        page = meta.get("page_number")
        if not location and page is not None and page != "Unknown":
            location = f"Page {page}"

        source_key = (source, location or "Unknown")
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)

        sources.append({
            "source": source,
            "location": location or (f"Page {page}" if page is not None and page != "Unknown" else "Unknown"),
            "distance": distances[idx] if idx < len(distances) else None,
            "document_id": meta.get("document_id"),
            "version_id": meta.get("version_id"),
            "version": meta.get("version"),
            "doc_type": meta.get("doc_type"),
            "extraction_method": meta.get("extraction_method"),
            "is_ocr": meta.get("is_ocr", False),
        })

    trace.append(f"verify_citations: verified with {len(sources)} unique sources")

    trace_events.append({
        "step": "verify_citations",
        "title": "Citation Verification",
        "status": "verified",
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "details": {
            "status": "verified",
            "citations_count": len(valid_cids),
            "unique_sources_count": len(sources),
            "sources": [s.get("source") for s in sources],
        },
    })

    return {
        "resolved_answer": resolved_answer,
        "sources": sources,
        "verification_status": "verified",
        "is_fallback": False,
        "trace": trace,
        "trace_events": trace_events,
    }


# ---------------------------------------------------------------------------
# Node 7: Deterministic Fallback
# ---------------------------------------------------------------------------

def deterministic_fallback_node(state: AgenticRAGState, rag_service: Any) -> Dict[str, Any]:
    """
    Deterministic fallback when evidence is missing, query is out of scope,
    or maximum rewriting iterations have been exhausted.
    """
    trace = list(state.get("trace", []))
    trace_events = list(state.get("trace_events", []))
    trace.append("deterministic_fallback: returning safe zero-evidence response")

    trace_events.append({
        "step": "deterministic_fallback",
        "title": "Deterministic Fallback",
        "status": "fallback",
        "duration_ms": 0.0,
        "details": {
            "message": "Deterministic zero-evidence fallback triggered.",
        },
    })

    return {
        "raw_answer": FALLBACK_ANSWER,
        "resolved_answer": FALLBACK_ANSWER,
        "sources": [],
        "verification_status": "fallback",
        "is_fallback": True,
        "trace": trace,
        "trace_events": trace_events,
    }
