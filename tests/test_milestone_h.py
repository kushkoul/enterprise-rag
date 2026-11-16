import os
import shutil
import tempfile
import unittest
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ---------------------------------------------------------------------------
# Deterministic Test Doubles for Hermetic Offline Testing
# ---------------------------------------------------------------------------

class FakeEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = None

    def embed_text(self, text: str) -> list[float]:
        return [0.05] * 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.05] * 384 for _ in texts]


class FakeGeminiLLM:
    def __init__(self, model: str | None = None, max_retries: int = 2):
        self.model = "fake-gemini"
        self.custom_response = None

    def generate(self, prompt: str) -> str:
        if self.custom_response is not None:
            return self.custom_response
        return "Annual leave entitlement is 25 days [C1]."


import app.embeddings.embedder
import app.generation.llm

app.embeddings.embedder.Embedder = FakeEmbedder
app.generation.llm.GeminiLLM = FakeGeminiLLM

import pymupdf
from fastapi import HTTPException

from app.agentic.nodes import FALLBACK_ANSWER
from app.agentic.workflow import AgenticRAGWorkflow
from app.api.routes import QueryRequest, query_documents
from app.auth.models import Role, User
from app.ingestion.registry import DocumentRegistry, LifecycleStatus
from app.rag_service import RAGService
from app.vectorstore.chroma_store import ChromaVectorStore


def create_synthetic_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestMilestoneHMultiDocAndTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp(prefix="milestone_h_test_")
        cls.chroma_dir = os.path.join(cls.test_dir, "chroma")
        cls.bm25_dir = os.path.join(cls.test_dir, "bm25")
        cls.reg_path = os.path.join(cls.test_dir, "registry.json")
        os.makedirs(cls.chroma_dir, exist_ok=True)
        os.makedirs(cls.bm25_dir, exist_ok=True)

        cls.user_alpha = User(
            id="user_alpha",
            email="alpha@acme.corp",
            hashed_password="fake_hash_alpha",
            tenant_id="acme",
            role=Role.CONTRIBUTOR.value,
        )
        cls.user_beta = User(
            id="user_beta",
            email="beta@other.corp",
            hashed_password="fake_hash_beta",
            tenant_id="other",
            role=Role.VIEWER.value,
        )

        cls.vector_store = ChromaVectorStore(
            persist_directory=cls.chroma_dir,
            collection_name="test_milestone_h_coll",
        )
        cls.registry = DocumentRegistry(registry_path=cls.reg_path)
        cls.rag_service = RAGService(
            vector_store=cls.vector_store,
            use_reranker=False,
            registry=cls.registry,
        )
        cls.rag_service.llm = FakeGeminiLLM()

        # Ingest Document 1 (Acme HR)
        cls.doc1 = cls.registry.create_document(
            name="acme_leave_policy.pdf",
            tenant_id="acme",
            owner_id="user_alpha",
            is_tenant_wide=True,
        )
        cls.v1 = cls.registry.add_version(
            document_id=cls.doc1.document_id,
            original_filename="acme_leave_policy.pdf",
            stored_filename="acme_leave_policy.pdf",
            document_hash="hash_alpha_1",
            file_size=1024,
            doc_type="pdf",
            chunk_ids=["chunk_doc1_1"],
        )

        # Ingest Document 2 (Acme IT)
        cls.doc2 = cls.registry.create_document(
            name="acme_security_policy.pdf",
            tenant_id="acme",
            owner_id="user_alpha",
            is_tenant_wide=True,
        )
        cls.v2 = cls.registry.add_version(
            document_id=cls.doc2.document_id,
            original_filename="acme_security_policy.pdf",
            stored_filename="acme_security_policy.pdf",
            document_hash="hash_alpha_2",
            file_size=2048,
            doc_type="pdf",
            chunk_ids=["chunk_doc2_1"],
        )

        # Ingest Document 3 (Other Corp Finance)
        cls.doc3 = cls.registry.create_document(
            name="other_finance_report.pdf",
            tenant_id="other",
            owner_id="user_beta",
            is_tenant_wide=True,
        )
        cls.v3 = cls.registry.add_version(
            document_id=cls.doc3.document_id,
            original_filename="other_finance_report.pdf",
            stored_filename="other_finance_report.pdf",
            document_hash="hash_beta_3",
            file_size=4096,
            doc_type="pdf",
            chunk_ids=["chunk_doc3_1"],
        )

        # Index vectors into vectorstore
        v1 = cls.v1
        v2 = cls.v2
        v3 = cls.v3

        cls.vector_store.collection.upsert(
            documents=["Employees receive 25 days of paid annual vacation."],
            metadatas=[{
                "source": v1.original_filename,
                "document_id": cls.doc1.document_id,
                "version_id": v1.version_id,
                "version_number": v1.version_number,
                "tenant_id": "acme",
                "status": "active",
                "page_number": 1,
            }],
            ids=["chunk_doc1_1"],
            embeddings=[[0.05] * 384],
        )
        cls.vector_store.collection.upsert(
            documents=["Laptops must have full-disk encryption and 16-character passwords."],
            metadatas=[{
                "source": v2.original_filename,
                "document_id": cls.doc2.document_id,
                "version_id": v2.version_id,
                "version_number": v2.version_number,
                "tenant_id": "acme",
                "status": "active",
                "page_number": 1,
            }],
            ids=["chunk_doc2_1"],
            embeddings=[[0.05] * 384],
        )
        cls.vector_store.collection.upsert(
            documents=["Quarterly earnings exceeded expectations by twelve percent."],
            metadatas=[{
                "source": v3.original_filename,
                "document_id": cls.doc3.document_id,
                "version_id": v3.version_id,
                "version_number": v3.version_number,
                "tenant_id": "other",
                "status": "active",
                "page_number": 1,
            }],
            ids=["chunk_doc3_1"],
            embeddings=[[0.05] * 384],
        )

        cls.rag_service.refresh_retriever()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def test_multi_doc_filter_standard_workflow(self):
        """Standard workflow respects multi-document ID selection."""
        # Query only doc1
        res = self.rag_service.query(
            question="What is the leave vacation policy?",
            user=self.user_alpha,
            document_ids=[self.doc1.document_id],
            workflow="standard",
        )
        self.assertIn("answer", res)
        # All returned sources must be from doc1
        for src in res["sources"]:
            self.assertEqual(src["source"], "acme_leave_policy.pdf")

        # Query only doc2
        res2 = self.rag_service.query(
            question="What are the laptop security requirements?",
            user=self.user_alpha,
            document_ids=[self.doc2.document_id],
            workflow="standard",
        )
        for src in res2["sources"]:
            self.assertEqual(src["source"], "acme_security_policy.pdf")

    def test_multi_doc_filter_agentic_workflow(self):
        """Agentic workflow respects multi-document ID selection and produces structured trace_events."""
        workflow = AgenticRAGWorkflow(self.rag_service)
        res = workflow.run(
            question="How many days of vacation do employees get?",
            user=self.user_alpha,
            document_ids=[self.doc1.document_id],
        )

        self.assertEqual(res["workflow"], "agentic")
        self.assertIn("trace_events", res)
        self.assertTrue(len(res["trace_events"]) >= 4)

        # Check trace event structure
        step_names = [ev["step"] for ev in res["trace_events"]]
        self.assertIn("classify_query", step_names)
        self.assertIn("authorized_retrieve", step_names)
        self.assertIn("grade_relevance", step_names)
        self.assertIn("generate_grounded_answer", step_names)
        self.assertIn("verify_citations", step_names)

        titles = [ev["title"] for ev in res["trace_events"]]
        self.assertIn("Query Classification", titles)
        self.assertIn("Authorized Retrieval", titles)

        for ev in res["trace_events"]:
            self.assertIn("title", ev)
            self.assertIn("status", ev)
            self.assertIn("duration_ms", ev)
            self.assertGreaterEqual(ev["duration_ms"], 0.0)
            self.assertIn("details", ev)
            self.assertIsInstance(ev["details"], dict)

        # Evidence sources must only reference doc1
        for src in res["sources"]:
            self.assertEqual(src["source"], "acme_leave_policy.pdf")

    def test_multi_doc_cross_tenant_rejection_at_api(self):
        """Querying with a document_id belonging to another tenant raises 404 (preventing leak)."""
        req = QueryRequest(
            question="What are the earnings?",
            document_ids=[self.doc3.document_id],  # doc3 belongs to 'other' tenant
        )
        with patch("app.api.routes.get_registry", return_value=self.registry):
            with self.assertRaises(HTTPException) as ctx:
                query_documents(request=req, current_user=self.user_alpha)
            self.assertEqual(ctx.exception.status_code, 404)

    def test_multi_doc_forbidden_acl_rejection(self):
        """Querying with a document_id user does not have permission for raises 403."""
        restricted_doc = self.registry.create_document(
            name="executive_salaries.pdf",
            tenant_id="acme",
            owner_id="admin_user",
            is_tenant_wide=False,
            allowed_user_ids=["admin_user"],
        )
        self.registry.add_version(
            document_id=restricted_doc.document_id,
            original_filename="executive_salaries.pdf",
            stored_filename="executive_salaries.pdf",
            document_hash="hash_exec",
            file_size=1024,
            doc_type="pdf",
            chunk_ids=["chunk_exec_1"],
        )

        req = QueryRequest(
            question="What are the salaries?",
            document_ids=[restricted_doc.document_id],
        )
        with patch("app.api.routes.get_registry", return_value=self.registry):
            with self.assertRaises(HTTPException) as ctx:
                query_documents(request=req, current_user=self.user_alpha)
            self.assertEqual(ctx.exception.status_code, 403)

    def test_multi_doc_fallback_when_none_authorized(self):
        """If requested document_ids have no authorized match, fallback triggers cleanly."""
        workflow = AgenticRAGWorkflow(self.rag_service)
        res = workflow.run(
            question="Tell me about finance",
            user=self.user_alpha,
            document_ids=["non_existent_doc_id"],
        )
        self.assertEqual(res["answer"], FALLBACK_ANSWER)
        self.assertEqual(res["verification_status"], "fallback")
        self.assertTrue(len(res["trace_events"]) > 0)
        self.assertEqual(res["trace_events"][0]["status"], "error")

    def test_multi_doc_filtering_ignores_soft_deleted(self):
        """Soft-deleted documents are filtered out from effective document_ids in API."""
        deleted_doc = self.registry.create_document(
            name="deprecated_guide.pdf",
            tenant_id="acme",
            owner_id="user_alpha",
            is_tenant_wide=True,
        )
        self.registry.add_version(
            document_id=deleted_doc.document_id,
            original_filename="deprecated_guide.pdf",
            stored_filename="deprecated_guide.pdf",
            document_hash="hash_deprecated",
            file_size=512,
            doc_type="pdf",
            chunk_ids=["chunk_deprecated_1"],
        )
        self.registry.soft_delete_document(deleted_doc.document_id)

        req = QueryRequest(
            question="What is in the guide?",
            document_ids=[self.doc1.document_id, deleted_doc.document_id],
        )
        with patch("app.api.routes.get_registry", return_value=self.registry), \
             patch("app.api.routes.rag_service", self.rag_service):
            res = query_documents(request=req, current_user=self.user_alpha)
            self.assertIn("answer", res)
            for src in res["sources"]:
                self.assertNotEqual(src["source"], "deprecated_guide.pdf")


if __name__ == "__main__":
    unittest.main()
