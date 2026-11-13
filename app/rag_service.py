import logging

from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.generation.prompt import build_rag_prompt
from app.generation.llm import GeminiLLM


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
    ):
        self.embedder = Embedder()
        self.vector_store = vector_store or ChromaVectorStore()
        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder
        )
        self.use_reranker = use_reranker
        self.reranker = CrossEncoderReranker() if use_reranker else None

        self.llm = GeminiLLM()

        self.similarity_threshold = similarity_threshold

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

        logger.info(
            "RAG query received | question=%s | top_k=%d",
            question,
            top_k,
        )

        # --------------------------------------------------
        # 1. Retrieve relevant chunks (Hybrid Search)
        # --------------------------------------------------

        # If using reranker, retrieve more candidates for the cross-encoder pool
        hybrid_top_k = top_k * 5 if self.use_reranker else top_k

        logger.info(
            "Searching via Hybrid Retriever | top_k=%d",
            hybrid_top_k,
        )

        results = self.hybrid_retriever.search(
            question=question,
            top_k=hybrid_top_k,
        )

        documents = results.get("documents", [[]])[0]
        metadata = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        # --------------------------------------------------
        # 2. Rerank (Optional)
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
                page = m.get("page_number", "Unknown")
                return f"[{source}, Page {page}]"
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

            page = item.get(
                "page_number",
                "Unknown",
            )

            distance = (
                distances[index]
                if index < len(distances)
                else None
            )

            source_key = (
                source,
                page,
            )

            if source_key in seen_sources:
                continue

            seen_sources.add(source_key)

            sources.append(
                {
                    "source": source,
                    "page_number": page,
                    "distance": distance,
                }
            )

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
        }
