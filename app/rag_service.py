import logging
from typing import Any, Optional

from app.config import get_document_registry_path
from app.embeddings.embedder import Embedder
from app.generation.llm import GeminiLLM
from app.generation.prompt import build_rag_prompt
from app.ingestion.registry import DocumentRegistry
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.vectorstore.chroma_store import ChromaVectorStore


logger = logging.getLogger(__name__)


class RAGService:
    """
    Orchestrates the complete Retrieval-Augmented Generation pipeline.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.95,
        use_reranker: bool = False,
        vector_store: ChromaVectorStore | None = None,
        registry: DocumentRegistry | None = None,
    ):
        self.embedder = Embedder()
        self.vector_store = vector_store or ChromaVectorStore()
        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder
        )
        self.use_reranker = use_reranker
        self.reranker = CrossEncoderReranker() if use_reranker else None
        self._registry = registry

        self.llm = GeminiLLM()

        self.similarity_threshold = similarity_threshold
        self._agentic_workflow = None

    @property
    def agentic_workflow(self):
        if self._agentic_workflow is None:
            from app.agentic.workflow import AgenticRAGWorkflow
            self._agentic_workflow = AgenticRAGWorkflow(self)
        return self._agentic_workflow

    @property
    def registry(self) -> DocumentRegistry:
        if self._registry is None:
            self._registry = DocumentRegistry(get_document_registry_path())
        else:
            self._registry.load()
        return self._registry

    def refresh_retriever(self) -> None:
        """
        Refreshes the underlying hybrid retriever index from the vector store.
        """
        logger.info("Triggering refresh on HybridRetriever index...")
        self.hybrid_retriever.refresh_index()

    def evict_document(self, source: str) -> None:
        """
        Evicts a document from the underlying hybrid retriever's in-memory BM25 index.
        """
        logger.info("Triggering eviction of '%s' from HybridRetriever index...", source)
        self.hybrid_retriever.evict_document(source)

    def invalidate_retriever(self) -> None:
        """
        Invalidates the underlying hybrid retriever's BM25 index snapshot.
        """
        logger.warning("Invalidating HybridRetriever BM25 index...")
        self.hybrid_retriever.invalidate_index()

    def query(
        self,
        question: str,
        top_k: int = 3,
        document_id: str | None = None,
        version_id: str | None = None,
        user: Any = None,
        workflow: str = "standard",
        document_ids: list[str] | None = None,
    ) -> dict:

        # --------------------------------------------------
        # Validate question
        # --------------------------------------------------

        question = question.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1."
            )

        # --------------------------------------------------
        # Route to Agentic RAG workflow if requested
        # --------------------------------------------------
        if workflow == "agentic":
            return self.agentic_workflow.run(
                question=question,
                top_k=top_k,
                document_id=document_id,
                version_id=version_id,
                user=user,
                document_ids=document_ids,
            )
        elif workflow != "standard":
            raise ValueError(
                f"Unsupported workflow mode: '{workflow}'. Supported modes are 'standard' and 'agentic'."
            )

        user_id = getattr(user, "id", "anonymous")
        user_tenant = getattr(user, "tenant_id", "default")
        user_role = getattr(user, "role", "viewer")

        logger.info(
            "RAG query received | question=%s | top_k=%d | doc_id=%s | ver_id=%s | doc_ids=%s | user=%s | tenant=%s",
            question,
            top_k,
            document_id,
            version_id,
            document_ids,
            user_id,
            user_tenant,
        )

        # --------------------------------------------------
        # 1. Tenant & Document Authorization Pre-filtering
        # --------------------------------------------------
        permitted_doc_ids: set[str] = set()
        permitted_sources: set[str] = set()
        permitted_docs = []

        if user is not None:
            permitted_docs = self.registry.list_documents_for_user(user, include_deleted=False)
            if not permitted_docs:
                logger.info("User %s in tenant %s has no accessible documents. Returning zero-retrieval response.", user_id, user_tenant)
                return {
                    "answer": "I could not find this information in the provided documents.",
                    "sources": [],
                    "workflow": "standard",
                }
            permitted_doc_ids = {d.document_id for d in permitted_docs}
            permitted_sources = {
                src
                for d in permitted_docs
                for src in ([getattr(d, "name", None)] + [v.original_filename for v in d.versions] + [getattr(v, "stored_filename", None) for v in d.versions])
                if src
            }

            # Enforce explicit document_id authorization
            if document_id:
                if document_id not in permitted_doc_ids:
                    logger.warning("Unauthorized document_id query attempt | doc_id=%s | user=%s", document_id, user_id)
                    return {
                        "answer": "I could not find this information in the provided documents.",
                        "sources": [],
                        "workflow": "standard",
                    }
                permitted_doc_ids = {document_id}
                permitted_sources = {
                    src
                    for d in permitted_docs
                    if d.document_id == document_id
                    for src in ([getattr(d, "name", None)] + [v.original_filename for v in d.versions] + [getattr(v, "stored_filename", None) for v in d.versions])
                    if src
                }

            # Enforce explicit version_id authorization
            if version_id:
                ver_authorized = False
                for d in permitted_docs:
                    for v in d.versions:
                        if v.version_id == version_id:
                            ver_authorized = True
                            break
                    if ver_authorized:
                        break
                if not ver_authorized:
                    logger.warning("Unauthorized version_id query attempt | ver_id=%s | user=%s", version_id, user_id)
                    return {
                        "answer": "I could not find this information in the provided documents.",
                        "sources": [],
                        "workflow": "standard",
                    }

        # Multi-document filtering for standard workflow
        if document_ids is not None:
            cleaned_req_ids = {d.strip() for d in document_ids if isinstance(d, str) and d.strip()}
            if user is not None:
                permitted_doc_ids = permitted_doc_ids.intersection(cleaned_req_ids)
                if not permitted_doc_ids:
                    logger.info("None of the requested document_ids are permitted for user %s. Returning zero-retrieval.", user_id)
                    return {
                        "answer": "I could not find this information in the provided documents.",
                        "sources": [],
                        "workflow": "standard",
                    }
                permitted_sources = {
                    src
                    for d in permitted_docs
                    if d.document_id in permitted_doc_ids
                    for src in ([getattr(d, "name", None)] + [v.original_filename for v in d.versions] + [getattr(v, "stored_filename", None) for v in d.versions])
                    if src
                }
            else:
                permitted_doc_ids = cleaned_req_ids

        # --------------------------------------------------
        # 2. Retrieve relevant chunks (Hybrid Search)
        # --------------------------------------------------

        # Build where filter based on version / document scope and tenant isolation
        where_filter: dict | None = None
        if version_id:
            where_filter = {"version_id": version_id}
        elif document_id:
            base_conditions = [
                {"status": {"$ne": "superseded"}},
                {"status": {"$ne": "soft_deleted"}},
            ]
            if user is not None and user_tenant != "default":
                base_conditions.append({"tenant_id": user_tenant})
            target_sources = list(permitted_sources)
            if target_sources:
                src_clause = {"source": target_sources[0]} if len(target_sources) == 1 else {"source": {"$in": target_sources}}
                base_conditions.append({
                    "$or": [
                        {"document_id": document_id},
                        src_clause,
                    ]
                })
            else:
                base_conditions.append({"document_id": document_id})
            where_filter = {"$and": base_conditions}
        elif document_ids is not None:
            base_conditions = [
                {"status": {"$ne": "superseded"}},
                {"status": {"$ne": "soft_deleted"}},
            ]
            if user is not None and user_tenant != "default":
                base_conditions.append({"tenant_id": user_tenant})
            target_ids = list(permitted_doc_ids)
            target_sources = list(permitted_sources)
            if target_sources:
                id_clause = {"document_id": target_ids[0]} if len(target_ids) == 1 else {"document_id": {"$in": target_ids}}
                src_clause = {"source": target_sources[0]} if len(target_sources) == 1 else {"source": {"$in": target_sources}}
                base_conditions.append({"$or": [id_clause, src_clause]})
            else:
                base_conditions.append({"document_id": target_ids[0]} if len(target_ids) == 1 else {"document_id": {"$in": target_ids}})
            where_filter = {"$and": base_conditions}
        else:
            base_conditions = [
                {"status": {"$ne": "superseded"}},
                {"status": {"$ne": "soft_deleted"}},
            ]
            if user is not None:
                if user_tenant != "default":
                    base_conditions.append({"tenant_id": user_tenant})
                    base_conditions.append({"document_id": {"$in": list(permitted_doc_ids)}})
            where_filter = {"$and": base_conditions}

        # If using reranker, retrieve more candidates for the cross-encoder pool
        hybrid_top_k = top_k * 5 if self.use_reranker else top_k

        logger.info(
            "Searching via Hybrid Retriever | top_k=%d",
            hybrid_top_k,
        )

        results = self.hybrid_retriever.search(
            question=question,
            top_k=hybrid_top_k,
            where=where_filter,
        )

        documents = results.get("documents", [[]])[0]
        metadata = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        # --------------------------------------------------
        # 3. Post-Retrieval Authorization Fence (Defense-in-Depth)
        # Prunes any unauthorized chunk before reranking, prompt building, or citation
        # --------------------------------------------------
        if user is not None:
            auth_indices = []
            for i, m in enumerate(metadata):
                chunk_tenant = m.get("tenant_id")
                chunk_doc_id = m.get("document_id")
                chunk_source = m.get("source")

                # Tenant isolation boundary
                if chunk_tenant is not None and chunk_tenant != user_tenant:
                    continue
                if chunk_tenant is None and user_tenant != "default":
                    continue

                # Document ACL boundary
                if chunk_doc_id is not None and chunk_doc_id not in permitted_doc_ids:
                    continue
                if chunk_doc_id is None and chunk_source not in permitted_sources:
                    continue

                auth_indices.append(i)

            documents = [documents[i] for i in auth_indices]
            metadata = [metadata[i] for i in auth_indices]
            distances = [distances[i] for i in auth_indices if i < len(distances)]

        # --------------------------------------------------
        # 4. Rerank (Optional)
        # --------------------------------------------------
        if self.use_reranker and documents:
            logger.info("Reranking top %d candidates via CrossEncoder", len(documents))
            rerank_results = self.reranker.rerank(
                query=question,
                documents=documents,
                metadatas=metadata,
                distances=distances,
                top_k=top_k
            )
            documents = rerank_results.get("documents", [[]])[0]
            metadata = rerank_results.get("metadatas", [[]])[0]
            distances = rerank_results.get("distances", [[]])[0]

        # --------------------------------------------------
        # No retrieval results
        # --------------------------------------------------

        if not documents:
            logger.warning(
                "No documents retrieved | question=%s",
                question,
            )

            return {
                "answer": (
                    "I could not find this information "
                    "in the provided documents."
                ),
                "sources": [],
                "workflow": "standard",
            }

        # --------------------------------------------------
        # 3. Confidence / relevance check
        # --------------------------------------------------

        best_distance = min(distances)

        logger.info(
            "Best retrieval distance: %.4f",
            best_distance,
        )

        if best_distance > self.similarity_threshold:

            logger.warning(
                "Retrieval confidence too low | "
                "distance=%.4f | threshold=%.4f",
                best_distance,
                self.similarity_threshold,
            )

            return {
                "answer": (
                    "I could not find this information "
                    "in the provided documents."
                ),
                "sources": [],
                "workflow": "standard",
            }

        # --------------------------------------------------
        # 4. Build grounded prompt
        # --------------------------------------------------

        prompt = build_rag_prompt(
            question=question,
            retrieved_documents=documents,
            retrieved_metadata=metadata,
        )

        # --------------------------------------------------
        # 5. Generate answer
        # --------------------------------------------------

        logger.info(
            "Generating answer with Gemini"
        )

        answer = self.llm.generate(prompt)

        # --------------------------------------------------
        # 6. Resolve Citation IDs
        # --------------------------------------------------
        import re

        citation_pattern = re.compile(r'\[C(\d+)\]')

        def replace_citation(match):
            cid = int(match.group(1))
            if 1 <= cid <= len(metadata):
                m = metadata[cid - 1]
                source = m.get("source", "Unknown")
                location = m.get("location")
                if not location:
                    page = m.get("page_number", "Unknown")
                    location = f"Page {page}"
                return f"[{source}, {location}]"
            else:
                logger.warning("Invalid citation ID generated: C%d", cid)
                return ""  # Strip invalid citations

        resolved_answer = citation_pattern.sub(replace_citation, answer)
        resolved_answer = re.sub(r' +', ' ', resolved_answer).strip()

        # --------------------------------------------------
        # 7. Build clean source information
        # --------------------------------------------------

        sources = []

        seen_sources = set()

        for index, item in enumerate(metadata):

            source = item.get(
                "source",
                "Unknown document",
            )

            location = item.get("location")
            page = item.get("page_number")
            if not location and page is not None and page != "Unknown":
                location = f"Page {page}"

            distance = (
                distances[index]
                if index < len(distances)
                else None
            )

            source_key = (
                source,
                location if location else (f"Page {page}" if page is not None else "Unknown"),
            )

            if source_key in seen_sources:
                continue

            seen_sources.add(source_key)

            source_entry: dict[str, Any] = {
                "source": source,
                "location": location or (f"Page {page}" if page is not None and page != "Unknown" else "Unknown"),
                "distance": distance,
            }

            if page is not None and page != "Unknown":
                source_entry["page_number"] = page

            for extra_key in (
                "doc_type",
                "section",
                "element_type",
                "table_index",
                "row_index",
                "line_start",
                "line_end",
                "extraction_method",
                "is_ocr",
                "ocr_confidence",
            ):
                if extra_key in item and item[extra_key] is not None:
                    source_entry[extra_key] = item[extra_key]

            sources.append(source_entry)

        # --------------------------------------------------
        # 7. Log completion
        # --------------------------------------------------

        logger.info(
            "RAG query completed | "
            "sources=%d | best_distance=%.4f",
            len(sources),
            best_distance,
        )

        # --------------------------------------------------
        # 9. Return standardized API response
        # --------------------------------------------------

        return {
            "answer": resolved_answer,
            "sources": sources,
            "workflow": "standard",
        }
