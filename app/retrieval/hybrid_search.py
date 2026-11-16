import logging
import threading
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


def _evaluate_meta_condition(meta: dict, condition: dict) -> bool:
    """
    Evaluates ChromaDB-style where conditions against in-memory chunk metadata dict.
    Supports $and, $or, $ne, $eq, $in, $nin, and direct key-value matching.
    """
    for key, value in condition.items():
        if key == "$and":
            if not isinstance(value, list) or not all(_evaluate_meta_condition(meta, sub) for sub in value):
                return False
        elif key == "$or":
            if not isinstance(value, list) or not any(_evaluate_meta_condition(meta, sub) for sub in value):
                return False
        elif isinstance(value, dict):
            # Operator dict, e.g. {"$ne": "superseded"}
            actual_val = meta.get(key)
            for op, target in value.items():
                if op == "$eq" and actual_val != target:
                    return False
                elif op == "$ne" and actual_val == target:
                    return False
                elif op == "$in" and (actual_val not in target):
                    return False
                elif op == "$nin" and (actual_val in target):
                    return False
        else:
            # Direct equality match
            if meta.get(key) != value:
                return False
    return True


@dataclass(frozen=True)
class BM25IndexSnapshot:
    """Immutable snapshot of the BM25 index and corpus metadata for thread-safe queries."""
    bm25: Optional[BM25Okapi]
    corpus_ids: List[str]
    corpus_docs: List[str]
    corpus_metadatas: List[Dict[str, Any]]


class HybridRetriever:
    """
    Combines dense vector search (Chroma) with sparse lexical search (BM25)
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, vector_store, embedder, rrf_k: int = 60):
        self.vector_store = vector_store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self._lock = threading.Lock()

        self._snapshot = BM25IndexSnapshot(
            bm25=None,
            corpus_ids=[],
            corpus_docs=[],
            corpus_metadatas=[],
        )

        self._initialize_bm25()

    @property
    def bm25(self) -> Optional[BM25Okapi]:
        return self._snapshot.bm25

    @property
    def corpus_ids(self) -> List[str]:
        return self._snapshot.corpus_ids

    @property
    def corpus_docs(self) -> List[str]:
        return self._snapshot.corpus_docs

    @property
    def corpus_metadatas(self) -> List[Dict[str, Any]]:
        return self._snapshot.corpus_metadatas

    def _tokenize(self, text: str) -> list[str]:
        # Simple whitespace tokenization.
        # In a more advanced version, we'd use NLTK or spacy.
        return text.lower().split()

    def refresh_index(self) -> None:
        """
        Refreshes the BM25 index from the vector store.
        Performs an atomic snapshot swap under lock to ensure concurrent query safety.
        """
        logger.info("Refreshing BM25 index from vector store...")
        with self._lock:
            try:
                data = self.vector_store.get_all()
            except Exception as error:
                logger.error("Failed to fetch documents from vector store: %s", error)
                raise

            if not data or not data.get("documents"):
                logger.warning("No documents found in VectorStore. BM25 index reset to empty.")
                self._snapshot = BM25IndexSnapshot(
                    bm25=None,
                    corpus_ids=[],
                    corpus_docs=[],
                    corpus_metadatas=[],
                )
                return

            corpus_ids = data.get("ids", [])
            corpus_docs = data.get("documents", [])
            corpus_metadatas = data.get("metadatas", [])

            tokenized_corpus = [self._tokenize(doc) for doc in corpus_docs]
            new_bm25 = BM25Okapi(tokenized_corpus)

            # Atomically update snapshot once built successfully
            self._snapshot = BM25IndexSnapshot(
                bm25=new_bm25,
                corpus_ids=corpus_ids,
                corpus_docs=corpus_docs,
                corpus_metadatas=corpus_metadatas,
            )
            logger.info("BM25 index built with %d documents.", len(corpus_docs))

    def evict_document(self, source: str) -> None:
        """
        Evicts all chunks belonging to `source` from the in-memory BM25 index.
        Used as a safety fallback when ChromaDB deletion succeeds but a full
        re-fetch from the vector store fails during index refresh.
        """
        logger.info("Evicting document '%s' from in-memory BM25 index...", source)
        with self._lock:
            current = self._snapshot
            remaining_indices = [
                i for i, meta in enumerate(current.corpus_metadatas)
                if meta.get("source") != source
            ]

            if not remaining_indices:
                logger.info("No documents remaining after evicting '%s'. Resetting BM25 index.", source)
                self._snapshot = BM25IndexSnapshot(
                    bm25=None,
                    corpus_ids=[],
                    corpus_docs=[],
                    corpus_metadatas=[],
                )
                return

            if len(remaining_indices) == len(current.corpus_ids):
                logger.info("Source '%s' was not present in BM25 index.", source)
                return

            corpus_ids = [current.corpus_ids[i] for i in remaining_indices]
            corpus_docs = [current.corpus_docs[i] for i in remaining_indices]
            corpus_metadatas = [current.corpus_metadatas[i] for i in remaining_indices]

            tokenized_corpus = [self._tokenize(doc) for doc in corpus_docs]
            new_bm25 = BM25Okapi(tokenized_corpus)

            self._snapshot = BM25IndexSnapshot(
                bm25=new_bm25,
                corpus_ids=corpus_ids,
                corpus_docs=corpus_docs,
                corpus_metadatas=corpus_metadatas,
            )
            logger.info(
                "BM25 index safely rebuilt after evicting '%s'; %d chunks remaining.",
                source,
                len(corpus_docs),
            )

    def invalidate_index(self) -> None:
        """
        Invalidates the current BM25 index snapshot, forcing retriever to fall back to
        semantic-only vector search until the next successful refresh.
        """
        logger.warning("Invalidating BM25 index snapshot.")
        with self._lock:
            self._snapshot = BM25IndexSnapshot(
                bm25=None,
                corpus_ids=[],
                corpus_docs=[],
                corpus_metadatas=[],
            )

    def _initialize_bm25(self) -> None:
        self.refresh_index()

    def search(self, question: str, top_k: int = 5, where: Optional[dict] = None) -> dict:
        """
        Search using both Semantic and BM25, then fuse with RRF.
        Supports where metadata filtering to isolate active, historical, or specific documents.
        If BM25 is unavailable (e.g. index reset or invalidated), falls back
        to semantic-only retrieval from the vector store.
        Returns the original semantic 'distances' for thresholding.
        """
        # Capture current snapshot reference atomically for consistent in-flight query execution
        snapshot = self._snapshot

        where_filter = where if where is not None else {
            "$and": [
                {"status": {"$ne": "superseded"}},
                {"status": {"$ne": "soft_deleted"}},
            ]
        }

        if not snapshot.bm25:
            logger.warning("BM25 index unavailable; performing semantic-only retrieval fallback.")
            query_embedding = self.embedder.embed_text(question)
            semantic_results = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                where=where_filter,
            )
            return {
                "documents": semantic_results.get("documents", [[]]),
                "metadatas": semantic_results.get("metadatas", [[]]),
                "distances": semantic_results.get("distances", [[]]),
            }

        # 1. Semantic Search
        query_embedding = self.embedder.embed_text(question)
        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k * 2,  # Fetch more for better overlap
            where=where_filter,
        )

        semantic_ids = semantic_results.get("ids", [[]])[0]
        semantic_distances = semantic_results.get("distances", [[]])[0]
        dist_map = dict(zip(semantic_ids, semantic_distances))

        # 2. BM25 Search with where_filter filtering
        tokenized_query = self._tokenize(question)
        bm25_scores = snapshot.bm25.get_scores(tokenized_query)

        valid_bm25_indices = [
            i for i in range(len(bm25_scores))
            if _evaluate_meta_condition(snapshot.corpus_metadatas[i], where_filter)
        ]

        top_bm25_indices = sorted(
            valid_bm25_indices,
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:top_k]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}

        # Add semantic rank scores
        for rank, doc_id in enumerate(semantic_ids):
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (self.rrf_k + rank + 1)

        # Add BM25 rank scores
        for rank, idx in enumerate(top_bm25_indices):
            doc_id = snapshot.corpus_ids[idx]
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (self.rrf_k + rank + 1)

        # Sort by best RRF score
        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        final_docs = []
        final_metas = []
        final_distances = []

        corpus_id_to_idx = {cid: idx for idx, cid in enumerate(snapshot.corpus_ids)}

        for doc_id, score in sorted_rrf:
            if doc_id not in corpus_id_to_idx:
                continue
            idx = corpus_id_to_idx[doc_id]
            final_docs.append(snapshot.corpus_docs[idx])
            final_metas.append(snapshot.corpus_metadatas[idx])
            # If the doc wasn't found in top semantic results, assign a high distance (e.g., 2.0)
            final_distances.append(dist_map.get(doc_id, 2.0))

        return {
            "documents": [final_docs[:top_k]],
            "metadatas": [final_metas[:top_k]],
            "distances": [final_distances[:top_k]]
        }
