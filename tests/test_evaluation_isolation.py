import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from app.config import get_chroma_dir, get_documents_dir
from app.rag_service import RAGService
from evaluation.storage_isolation import (
    PROD_COLLECTION_NAME,
    StorageIsolationError,
    assert_collection_isolation,
    assert_storage_isolation,
    create_isolated_chroma_store,
    verify_path_containment,
)


class TestEvaluationIsolation(unittest.TestCase):
    """
    Tests production storage anti-contamination and path containment guarantees (B3.1).
    """

    def setUp(self):
        self.temp_root = Path(tempfile.mkdtemp(prefix="test_eval_isolation_"))
        self.eval_dir = self.temp_root / "isolated_eval_chroma"
        self.eval_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        if self.temp_root.exists():
            shutil.rmtree(self.temp_root, ignore_errors=True)

    def test_valid_eval_path_containment(self):
        """Valid child directory inside allowed eval root must pass."""
        self.assertTrue(verify_path_containment(self.eval_dir, self.temp_root))
        # assert_storage_isolation must not raise
        assert_storage_isolation(self.eval_dir, self.temp_root)

    def test_production_chroma_dir_is_rejected(self):
        """Attempting to use the production ChromaDB directory must fail closed."""
        prod_chroma = get_chroma_dir()
        with self.assertRaises(StorageIsolationError) as ctx:
            assert_storage_isolation(prod_chroma, self.temp_root)
        self.assertIn("intersects with production ChromaDB", str(ctx.exception))

    def test_production_chroma_subdirectory_is_rejected(self):
        """Subdirectories inside the production ChromaDB directory must fail closed."""
        prod_sub = get_chroma_dir() / "some_collection_uuid"
        with self.assertRaises(StorageIsolationError) as ctx:
            assert_storage_isolation(prod_sub, self.temp_root)
        self.assertIn("intersects with production ChromaDB", str(ctx.exception))

    def test_production_documents_dir_is_rejected(self):
        """Attempting to use the production documents directory must fail closed."""
        prod_docs = get_documents_dir()
        with self.assertRaises(StorageIsolationError) as ctx:
            assert_storage_isolation(prod_docs, self.temp_root)
        self.assertIn("intersects with production documents", str(ctx.exception))

    def test_external_path_outside_allowed_root_is_rejected(self):
        """Any path outside the allowed evaluation root must raise StorageIsolationError."""
        outside_path = Path(tempfile.gettempdir()) / "completely_unrelated_dir"
        outside_path.mkdir(parents=True, exist_ok=True)
        try:
            with self.assertRaises(StorageIsolationError) as ctx:
                assert_storage_isolation(outside_path, self.temp_root)
            self.assertIn("not contained within allowed evaluation root", str(ctx.exception))
        finally:
            shutil.rmtree(outside_path, ignore_errors=True)

    def test_production_collection_name_is_rejected(self):
        """Using the production collection name 'enterprise_documents' must raise StorageIsolationError."""
        with self.assertRaises(StorageIsolationError) as ctx:
            assert_collection_isolation(PROD_COLLECTION_NAME)
        self.assertIn("Collection isolation violation", str(ctx.exception))

        # Whitespace or empty name
        with self.assertRaises(StorageIsolationError):
            assert_collection_isolation("")
        with self.assertRaises(StorageIsolationError):
            assert_collection_isolation("   ")

    def test_isolated_chroma_store_creation(self):
        """Verifies creating an isolated ChromaVectorStore creates a disjoint collection."""
        eval_col_name = "test_isolated_eval_collection"
        isolated_store = create_isolated_chroma_store(
            eval_dir=self.eval_dir,
            collection_name=eval_col_name,
        )

        self.assertEqual(isolated_store.collection.name, eval_col_name)
        self.assertNotEqual(isolated_store.collection.name, PROD_COLLECTION_NAME)
        self.assertTrue(
            Path(isolated_store.persist_directory).resolve().is_relative_to(self.temp_root.resolve())
        )

    @patch("app.rag_service.GeminiLLM")
    @patch("app.rag_service.Embedder")
    def test_rag_service_dependency_injection_preserves_isolation(self, mock_embedder, mock_llm):
        """
        Verifies that injecting an isolated vector store into RAGService
        binds HybridRetriever to that store and leaves production storage untouched.
        """
        eval_col_name = "test_rag_service_injection"
        isolated_store = create_isolated_chroma_store(
            eval_dir=self.eval_dir,
            collection_name=eval_col_name,
        )

        # Mock embedder instance
        mock_embedder_instance = MagicMock()
        mock_embedder.return_value = mock_embedder_instance

        # Instantiate RAGService with injected vector store
        service = RAGService(
            similarity_threshold=0.95,
            use_reranker=False,
            vector_store=isolated_store,
        )

        # Assert service vector store is the isolated one
        self.assertEqual(service.vector_store.collection.name, eval_col_name)
        self.assertEqual(
            service.hybrid_retriever.vector_store.collection.name,
            eval_col_name,
        )
        self.assertNotEqual(service.vector_store.collection.name, PROD_COLLECTION_NAME)

        # Assert paths are isolated
        assert_storage_isolation(service.vector_store.persist_directory, self.temp_root)


if __name__ == "__main__":
    unittest.main()
