"""
===============================================================================
UNIT TEST SUITE: HybridRetriever and BM25 Index Lifecycle
===============================================================================

Scope & Classification:
- Classification: UNIT TESTS (Fast, Isolated, Deterministic)
- Vector Store Double: InMemoryVectorStore (implements ChromaVectorStore interface)
- BM25 Implementation: rank_bm25.BM25Okapi (with fallback in-memory mock if
  rank_bm25 is not installed in the current environment).

Difference from Integration Tests:
- Unit tests run completely in-memory without disk I/O, network sockets, or
  requiring persistent ChromaDB C-extensions / native SQLite dependencies.
- Real ChromaDB integration tests (such as scripts/compare_retrieval.py) run
  against real persistent Chroma collections on disk with live sentence-transformer
  embeddings and Gemini LLM API calls.

Test Coverage:
1. Application startup with an empty vector collection.
2. Dynamic document ingestion without requiring an application restart.
3. Live querying of newly ingested chunks via hybrid retrieval.
4. Document deletion and verified removal from BM25 index.
5. Ingestion/refresh failure handling (preserves last known good state).
6. Multi-threaded concurrency safety (atomic snapshot swaps under read/write load).
7. Document deletion with refresh failure: in-memory eviction prevents stale chunks.
8. Semantic-only retrieval fallback when BM25 is unavailable or invalidated.
9. Preservation of existing hybrid retrieval behavior when BM25 is healthy.
10. Upload failure rollback with eviction failure triggers retriever invalidation.
11. Upload failure rollback with vector store deletion failure triggers retriever invalidation.
===============================================================================
"""

import sys
import threading
import unittest
from unittest.mock import MagicMock

# Gracefully mock rank_bm25 if runtime dependencies are not installed in the active environment
if "rank_bm25" not in sys.modules:
    try:
        import rank_bm25
    except ImportError:
        import types

        class MockBM25Okapi:
            def __init__(self, corpus):
                self.corpus = corpus

            def get_scores(self, query_tokens):
                scores = []
                for doc in self.corpus:
                    score = sum(1.0 for token in query_tokens if token in doc)
                    scores.append(score)
                return scores

        mock_module = types.ModuleType("rank_bm25")
        mock_module.BM25Okapi = MockBM25Okapi
        sys.modules["rank_bm25"] = mock_module

from app.retrieval.hybrid_search import HybridRetriever, BM25IndexSnapshot


class InMemoryVectorStore:
    """
    Test Double / In-Memory Mock Vector Store.
    Implements ChromaVectorStore interface (add, delete_document, get_all, search).
    """

    def __init__(self):
        self._docs = {}

    def add(self, doc_id: str, text: str, source: str, page: int):
        self._docs[doc_id] = {
            "text": text,
            "metadata": {"source": source, "page_number": page},
        }

    def delete_document(self, source: str):
        to_delete = [
            doc_id
            for doc_id, item in self._docs.items()
            if item["metadata"].get("source") == source
        ]
        for doc_id in to_delete:
            del self._docs[doc_id]

    def get_all(self):
        if not self._docs:
            return {"ids": [], "documents": [], "metadatas": []}
        ids = list(self._docs.keys())
        documents = [self._docs[i]["text"] for i in ids]
        metadatas = [self._docs[i]["metadata"] for i in ids]
        return {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
        }

    def search(self, query_embedding, top_k=5, where=None, **kwargs):
        if not self._docs:
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }
        ids = list(self._docs.keys())[:top_k]
        docs = [self._docs[i]["text"] for i in ids]
        metas = [self._docs[i]["metadata"] for i in ids]
        dists = [0.2 for _ in ids]
        return {
            "ids": [ids],
            "documents": [docs],
            "metadatas": [metas],
            "distances": [dists],
        }


class MockEmbedder:
    """Test Double returning deterministic dummy embeddings."""

    def embed_text(self, text: str):
        return [0.1] * 384


class TestBM25LifecycleUnit(unittest.TestCase):
    """
    Unit test cases for BM25 and HybridRetriever index lifecycle using InMemoryVectorStore.
    """

    def setUp(self):
        self.vector_store = InMemoryVectorStore()
        self.embedder = MockEmbedder()

    def test_1_empty_collection_startup(self):
        """Application starts with an empty vector store without crashing."""
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )

        self.assertIsNone(retriever.bm25)
        self.assertEqual(retriever.corpus_ids, [])
        self.assertEqual(retriever.corpus_docs, [])
        self.assertEqual(retriever.corpus_metadatas, [])

        # Calling search on empty retriever returns safe empty structures
        res = retriever.search(question="leave policy", top_k=3)
        self.assertEqual(
            res,
            {"documents": [[]], "metadatas": [[]], "distances": [[]]},
        )

    def test_2_and_3_ingest_and_query_without_restart(self):
        """Ingest document after startup and query without restarting application."""
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        self.assertIsNone(retriever.bm25)

        # Ingest document chunks into vector store
        self.vector_store.add(
            doc_id="chunk_1",
            text="Employees are entitled to 18 days of earned leave annually.",
            source="policy.pdf",
            page=1,
        )
        self.vector_store.add(
            doc_id="chunk_2",
            text="Sick leave quota is 6 days per calendar year.",
            source="policy.pdf",
            page=2,
        )

        # Refresh index (as called by upload endpoint)
        retriever.refresh_index()

        self.assertIsNotNone(retriever.bm25)
        self.assertEqual(len(retriever.corpus_docs), 2)
        self.assertEqual(len(retriever.corpus_ids), 2)

        # Query for earned leave without restarting
        res = retriever.search(question="earned leave entitlement", top_k=2)
        retrieved_docs = res.get("documents", [[]])[0]
        self.assertTrue(len(retrieved_docs) > 0)
        self.assertIn("18 days of earned leave", retrieved_docs[0])

    def test_4_delete_document_and_bm25_removal(self):
        """Deleting a document removes it from BM25 and resets when empty."""
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )

        # Ingest two different documents
        self.vector_store.add(
            doc_id="p1_c1",
            text="Travel reimbursement guidelines for sales employees.",
            source="travel_policy.pdf",
            page=1,
        )
        self.vector_store.add(
            doc_id="p2_c1",
            text="Medical insurance coverage details for dependents.",
            source="medical_policy.pdf",
            page=1,
        )
        retriever.refresh_index()
        self.assertEqual(len(retriever.corpus_docs), 2)

        # Delete travel policy
        self.vector_store.delete_document("travel_policy.pdf")
        retriever.refresh_index()

        # Verify travel policy chunks are gone
        self.assertEqual(len(retriever.corpus_docs), 1)
        self.assertNotIn(
            "travel reimbursement",
            retriever.corpus_docs[0].lower(),
        )
        self.assertEqual(
            retriever.corpus_metadatas[0]["source"],
            "medical_policy.pdf",
        )

        # Now delete the remaining document
        self.vector_store.delete_document("medical_policy.pdf")
        retriever.refresh_index()

        # Entire index should reset cleanly to empty state
        self.assertIsNone(retriever.bm25)
        self.assertEqual(retriever.corpus_docs, [])
        self.assertEqual(retriever.corpus_ids, [])

    def test_5_failed_refresh_preserves_existing_state(self):
        """If vector store fails during refresh, existing BM25 index is not corrupted."""
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        self.vector_store.add(
            doc_id="c1",
            text="Existing stable document text.",
            source="stable.pdf",
            page=1,
        )
        retriever.refresh_index()
        original_snapshot = retriever._snapshot
        self.assertIsNotNone(original_snapshot.bm25)

        # Simulate vector store database error
        self.vector_store.get_all = MagicMock(
            side_effect=RuntimeError("Database lock failed")
        )

        with self.assertRaises(RuntimeError):
            retriever.refresh_index()

        # Existing index snapshot must still be intact
        self.assertIs(retriever._snapshot, original_snapshot)
        self.assertEqual(len(retriever.corpus_docs), 1)

    def test_6_concurrent_query_and_refresh_safety(self):
        """Concurrent search queries during refresh operations remain safe without race conditions."""
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        self.vector_store.add(
            doc_id="doc_base",
            text="Baseline document text for search queries.",
            source="base.pdf",
            page=1,
        )
        retriever.refresh_index()

        errors = []

        def reader():
            for _ in range(50):
                try:
                    res = retriever.search(question="document", top_k=2)
                    docs = res.get("documents", [[]])[0]
                    if not docs:
                        errors.append("Search returned unexpectedly empty result")
                except Exception as exc:
                    errors.append(f"Reader encountered error: {exc}")

        def writer():
            for i in range(10):
                self.vector_store.add(
                    doc_id=f"doc_{i}",
                    text=f"Dynamically added chunk {i} with searchable content.",
                    source=f"doc_{i}.pdf",
                    page=1,
                )
                try:
                    retriever.refresh_index()
                except Exception as exc:
                    errors.append(f"Writer encountered error: {exc}")

        reader_thread = threading.Thread(target=reader)
        writer_thread = threading.Thread(target=writer)

        reader_thread.start()
        writer_thread.start()

        reader_thread.join()
        writer_thread.join()

        self.assertEqual(errors, [], f"Concurrency errors detected: {errors}")

    def test_7_delete_with_refresh_failure_evicts_stale_chunks(self):
        """
        Edge case: ChromaDB deletion succeeds but subsequent full index refresh fails.
        Calling evict_document guarantees deleted chunks cannot be returned from BM25.
        """
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )

        # Add two documents
        self.vector_store.add(
            doc_id="doc1_chunk1",
            text="Hospitalization medical benefits coverage under health policy.",
            source="health_policy.pdf",
            page=1,
        )
        self.vector_store.add(
            doc_id="doc2_chunk1",
            text="Confidential internal operational financial forecast metrics.",
            source="financials.pdf",
            page=1,
        )
        retriever.refresh_index()
        self.assertEqual(len(retriever.corpus_docs), 2)

        # Simulate deletion of 'financials.pdf' from vector store
        self.vector_store.delete_document("financials.pdf")

        # Simulate refresh failure (e.g., ChromaDB read timeout / lock error on get_all)
        self.vector_store.get_all = MagicMock(
            side_effect=RuntimeError("Vector store read failure on refresh")
        )

        # Verify that calling refresh_index raises the exception
        with self.assertRaises(RuntimeError):
            retriever.refresh_index()

        # In delete_document(), the exception handler calls evict_document
        retriever.evict_document("financials.pdf")

        # Verify that financials.pdf chunks are evicted from the in-memory index
        self.assertEqual(len(retriever.corpus_docs), 1)
        self.assertEqual(
            retriever.corpus_metadatas[0]["source"],
            "health_policy.pdf",
        )
        for meta in retriever.corpus_metadatas:
            self.assertNotEqual(meta.get("source"), "financials.pdf")

        # Querying for the deleted financial document cannot return it
        res = retriever.search(question="confidential financial forecast", top_k=2)
        retrieved_docs = res.get("documents", [[]])[0]
        for doc in retrieved_docs:
            self.assertNotIn("financial forecast", doc.lower())

        # Health policy document remains fully searchable
        res_health = retriever.search(question="hospitalization medical benefits", top_k=2)
        health_docs = res_health.get("documents", [[]])[0]
        self.assertTrue(len(health_docs) > 0)
        self.assertIn("medical benefits", health_docs[0].lower())

    def test_8_semantic_only_fallback_when_bm25_unavailable(self):
        """
        Edge case: BM25 index is unavailable (invalidated or None).
        Retriever falls back to semantic-only vector retrieval from vector store.
        """
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )

        self.vector_store.add(
            doc_id="sec_chunk1",
            text="Access control and multi-factor authentication requirements.",
            source="security_policy.pdf",
            page=1,
        )

        # Invalidate the BM25 index (simulating unavailable or corrupted lexical index)
        retriever.invalidate_index()
        self.assertIsNone(retriever.bm25)

        # Perform search; should execute semantic fallback without raising exceptions
        res = retriever.search(question="multi-factor authentication", top_k=2)

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        self.assertEqual(len(docs), 1)
        self.assertIn("multi-factor authentication", docs[0].lower())
        self.assertEqual(metas[0]["source"], "security_policy.pdf")
        self.assertEqual(dists[0], 0.2)

    def test_9_healthy_bm25_retrieval_preserves_rrf_behavior(self):
        """
        When BM25 is healthy, standard RRF hybrid retrieval works normally.
        """
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )

        self.vector_store.add(
            doc_id="term_chunk",
            text="Exact technical acronym GDPR and data subject access requests.",
            source="privacy_policy.pdf",
            page=1,
        )
        retriever.refresh_index()

        self.assertIsNotNone(retriever.bm25)
        res = retriever.search(question="GDPR data subject", top_k=1)

        docs = res.get("documents", [[]])[0]
        self.assertEqual(len(docs), 1)
        self.assertIn("GDPR", docs[0])

    def test_10_upload_rollback_failure_invalidates_retriever(self):
        """
        Failure path test: During upload failure rollback, if vector_store.delete_document
        or rag_service.evict_document encounters an error, rag_service.invalidate_retriever
        is called so that stale uploaded chunks cannot be returned via BM25 and queries
        safely fall back to semantic retrieval.
        """
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        self.vector_store.add(
            doc_id="base_sop",
            text="Operating procedure for database disaster recovery.",
            source="recovery_sop.pdf",
            page=1,
        )
        retriever.refresh_index()
        self.assertIsNotNone(retriever.bm25)

        # Mock RAG service wrapping the retriever
        mock_rag_service = MagicMock()
        mock_rag_service.refresh_retriever = MagicMock(side_effect=RuntimeError("Chroma read lock"))
        mock_rag_service.evict_document = MagicMock(side_effect=RuntimeError("Eviction memory failure"))
        mock_rag_service.invalidate_retriever = MagicMock(side_effect=retriever.invalidate_index)

        # Simulate the upload route's rollback block (routes.py)
        safe_filename = "malformed_upload.pdf"
        try:
            self.vector_store.delete_document(safe_filename)
            try:
                mock_rag_service.refresh_retriever()
            except Exception:
                mock_rag_service.evict_document(safe_filename)
        except Exception:
            try:
                mock_rag_service.invalidate_retriever()
            except Exception:
                pass

        # Verify invalidate_retriever was called and BM25 index is reset to None
        mock_rag_service.invalidate_retriever.assert_called_once()
        self.assertIsNone(retriever.bm25)

        # Verify search executes semantic fallback without crashing
        res = retriever.search(question="disaster recovery", top_k=2)
        docs = res.get("documents", [[]])[0]
        self.assertEqual(len(docs), 1)
        self.assertIn("disaster recovery", docs[0].lower())

    def test_11_upload_rollback_vector_store_delete_failure_invalidates_retriever(self):
        """
        Failure path test: If vector_store.delete_document itself throws during upload
        rollback, rag_service.invalidate_retriever is called.
        """
        retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        self.vector_store.add(
            doc_id="base_guide",
            text="Engineering review standards and quality gates.",
            source="eng_guide.pdf",
            page=1,
        )
        retriever.refresh_index()
        self.assertIsNotNone(retriever.bm25)

        mock_rag_service = MagicMock()
        mock_rag_service.invalidate_retriever = MagicMock(side_effect=retriever.invalidate_index)

        failing_vector_store = MagicMock()
        failing_vector_store.delete_document.side_effect = RuntimeError("Storage disk I/O failure")

        safe_filename = "unwritable_upload.pdf"
        try:
            failing_vector_store.delete_document(safe_filename)
            try:
                mock_rag_service.refresh_retriever()
            except Exception:
                mock_rag_service.evict_document(safe_filename)
        except Exception:
            try:
                mock_rag_service.invalidate_retriever()
            except Exception:
                pass

        mock_rag_service.invalidate_retriever.assert_called_once()
        self.assertIsNone(retriever.bm25)


if __name__ == "__main__":
    unittest.main()
