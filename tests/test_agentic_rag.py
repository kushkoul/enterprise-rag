import hashlib
import io
import os
import shutil
import tempfile
import unittest
import uuid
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
        return "Employees are entitled to 25 days of annual leave [C1]."


import app.embeddings.embedder
import app.generation.llm

app.embeddings.embedder.Embedder = FakeEmbedder
app.generation.llm.GeminiLLM = FakeGeminiLLM

import pymupdf
from fastapi import HTTPException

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
from app.agentic.workflow import AgenticRAGWorkflow
from app.api.routes import QueryRequest, query_documents
from app.auth.models import Role, User
from app.ingestion.registry import DocumentRegistry
from app.rag_service import RAGService
from app.vectorstore.chroma_store import ChromaVectorStore


def create_synthetic_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestAgenticRAGWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp(prefix="agentic_rag_test_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def setUp(self):
        self.coll_name = f"coll{uuid.uuid4().hex[:12]}"
        self.persist_dir = os.path.join(self.test_dir, f"chroma_{self.coll_name}")
        self.registry_path = os.path.join(self.test_dir, f"reg_{self.coll_name}.json")

        self.vector_store = ChromaVectorStore(
            persist_directory=self.persist_dir,
            collection_name=self.coll_name,
        )
        self.registry = DocumentRegistry(self.registry_path)

        self.rag_service = RAGService(
            vector_store=self.vector_store,
            registry=self.registry,
            use_reranker=False,
            similarity_threshold=0.95,
        )
        self.rag_service.llm = FakeGeminiLLM()

        # Default test user
        self.user = User(
            id="usr_test_agentic_01",
            email="researcher@enterprise.internal",
            hashed_password="fake",
            role=Role.VIEWER.value,
            tenant_id="tenant_alpha",
        )

    def tearDown(self):
        try:
            self.vector_store.client.delete_collection(self.coll_name)
        except Exception:
            pass
        if os.path.exists(self.persist_dir):
            shutil.rmtree(self.persist_dir, ignore_errors=True)
        if os.path.exists(self.registry_path):
            try:
                os.remove(self.registry_path)
            except OSError:
                pass

    def helper_register_doc(
        self,
        filename: str,
        file_bytes: bytes,
        tenant_id: str = "tenant_alpha",
        uploaded_by: str = "admin@enterprise.internal",
    ):
        doc = self.registry.create_document(
            name=filename,
            tenant_id=tenant_id,
            owner_id=uploaded_by,
            is_tenant_wide=True,
        )
        doc_hash = hashlib.sha256(file_bytes).hexdigest()
        ver = self.registry.add_version(
            document_id=doc.document_id,
            original_filename=filename,
            stored_filename=filename,
            document_hash=doc_hash,
            file_size=len(file_bytes),
            doc_type="pdf",
            chunk_ids=[f"{doc.document_id}_v1_c0"],
            pages_count=1,
        )
        return doc, ver

    def helper_index_chunks(self, documents: list[str], metadatas: list[dict], ids: list[str]):
        embeddings = [[0.05] * 384 for _ in documents]
        self.vector_store.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        self.rag_service.refresh_retriever()

    # -----------------------------------------------------------------------
    # Test 1: Direct Greeting Classification
    # -----------------------------------------------------------------------
    def test_01_classify_query_direct_greeting(self):
        """Conversational greetings bypass retrieval and return direct response without querying ChromaDB."""
        with patch.object(self.rag_service.hybrid_retriever, "search") as mock_search:
            res = self.rag_service.query(
                question="Hello!",
                user=self.user,
                workflow="agentic",
            )
            mock_search.assert_not_called()

        self.assertEqual(res["workflow"], "agentic")
        self.assertEqual(res["query_category"], "direct_greeting")
        self.assertEqual(res["sources"], [])
        self.assertEqual(res["iterations"], 0)
        self.assertIn("enterprise document intelligence assistant", res["answer"])
        self.assertIn("classified: direct_greeting", res["trace"])

    # -----------------------------------------------------------------------
    # Test 2: Document QA Query Classification
    # -----------------------------------------------------------------------
    def test_02_classify_query_document_qa(self):
        """Document questions are properly classified into document_qa."""
        state: AgenticRAGState = {
            "question": "What is the annual leave rollover limit?",
            "original_question": "What is the annual leave rollover limit?",
            "security_context": SecurityContext(
                user_id="u1", tenant_id="t1", role="viewer",
                permitted_doc_ids=frozenset(), permitted_sources=frozenset(),
            ),
            "document_id": None,
            "version_id": None,
            "top_k": 3,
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
        }
        res = classify_query_node(state, self.rag_service)
        self.assertEqual(res["query_category"], "document_qa")
        self.assertIn("classified: document_qa", res["trace"])

    # -----------------------------------------------------------------------
    # Test 3: Successful End-to-End Agentic Retrieval and Grounded Answer
    # -----------------------------------------------------------------------
    def test_03_successful_agentic_retrieval_and_grounded_answer(self):
        """End-to-end question -> authorized retrieve -> grade -> generate -> verify citations."""
        # 1. Register and index document
        doc, ver = self.helper_register_doc(
            filename="leave_policy_2026.pdf",
            file_bytes=b"fake leave policy pdf content of sufficient length here",
            uploaded_by="admin@enterprise.internal",
            tenant_id="tenant_alpha",
        )
        doc_id = doc.document_id
        ver_id = ver.version_id

        # Index chunk
        self.helper_index_chunks(
            documents=["Employees receive 25 days of annual leave and 10 days of sick leave per calendar year."],
            metadatas=[{
                "source": "leave_policy_2026.pdf",
                "document_id": doc_id,
                "version_id": ver_id,
                "version": 1,
                "tenant_id": "tenant_alpha",
                "status": "active",
                "page_number": 3,
                "chunk_id": f"{doc_id}_v1_c0",
            }],
            ids=[f"{doc_id}_v1_c0"],
        )

        self.rag_service.llm.custom_response = (
            "Employees receive 25 days of annual leave each calendar year [C1]."
        )

        res = self.rag_service.query(
            question="What is the annual leave policy for employees?",
            user=self.user,
            workflow="agentic",
        )

        self.assertEqual(res["workflow"], "agentic")
        self.assertEqual(res["query_category"], "document_qa")
        self.assertEqual(res["verification_status"], "verified")
        self.assertEqual(len(res["sources"]), 1)
        self.assertEqual(res["sources"][0]["source"], "leave_policy_2026.pdf")
        self.assertEqual(res["sources"][0]["location"], "Page 3")
        # Check citation resolution
        self.assertIn("[leave_policy_2026.pdf, Page 3]", res["answer"])
        self.assertNotIn("[C1]", res["answer"])

    # -----------------------------------------------------------------------
    # Test 4: Relevance Grading Filters Noise Chunks
    # -----------------------------------------------------------------------
    def test_04_relevance_grading_filtering(self):
        """grade_relevance_node discards irrelevant chunks and keeps topical chunks."""
        state: AgenticRAGState = {
            "question": "annual leave days policy",
            "original_question": "annual leave days policy",
            "security_context": SecurityContext(
                user_id="u1", tenant_id="tenant_alpha", role="viewer",
                permitted_doc_ids=frozenset(), permitted_sources=frozenset(),
            ),
            "document_id": None,
            "version_id": None,
            "top_k": 2,
            "query_category": "document_qa",
            "retrieved_documents": [
                "The annual leave entitlement is twenty-five working days.",
                "The cafeteria menu features sandwiches, coffee, and daily soup specials.",
            ],
            "retrieved_metadata": [
                {"source": "hr_policy.pdf", "page_number": 1},
                {"source": "cafeteria_guide.pdf", "page_number": 5},
            ],
            "retrieved_distances": [0.15, 0.99],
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
        }

        res = grade_relevance_node(state, self.rag_service)

        self.assertEqual(len(res["graded_documents"]), 1)
        self.assertIn("twenty-five working days", res["graded_documents"][0])
        self.assertEqual(res["relevance_grades"], ["relevant", "irrelevant"])
        self.assertIn("1/2 chunks graded relevant", res["trace"][-1])

    # -----------------------------------------------------------------------
    # Test 5: Query Rewriting and Recovery on Low Initial Evidence
    # -----------------------------------------------------------------------
    def test_05_query_rewriting_and_recovery(self):
        """If first retrieval returns zero relevant chunks, query is rewritten and second retrieval succeeds."""
        # Index target chunk
        doc, ver = self.helper_register_doc(
            filename="cloud_architecture.pdf",
            file_bytes=b"synthetic architecture document with sufficient character count for processing",
            uploaded_by="admin@enterprise.internal",
            tenant_id="tenant_alpha",
        )
        doc_id = doc.document_id
        ver_id = ver.version_id

        self.helper_index_chunks(
            documents=["The microservices cluster runs on Kubernetes with three replica pods."],
            metadatas=[{
                "source": "cloud_architecture.pdf",
                "document_id": doc_id,
                "version_id": ver_id,
                "status": "active",
                "tenant_id": "tenant_alpha",
                "page_number": 2,
                "chunk_id": f"{doc_id}_v1_c0",
            }],
            ids=[f"{doc_id}_v1_c0"],
        )

        # Mock hybrid search so first call returns nothing, but rewritten call returns result
        real_search = self.rag_service.hybrid_retriever.search
        call_count = [0]

        def conditional_search(question, top_k, where=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
            return real_search(question=question, top_k=top_k, where=where)

        with patch.object(self.rag_service.hybrid_retriever, "search", side_effect=conditional_search):
            self.rag_service.llm.custom_response = "The cluster runs on Kubernetes with three pods [C1]."
            res = self.rag_service.query(
                question="Can you tell me about the cluster deployment specs?",
                user=self.user,
                workflow="agentic",
            )

        self.assertGreaterEqual(res["iterations"], 1)
        self.assertGreaterEqual(len(res["rewrites"]), 1)
        self.assertEqual(res["verification_status"], "verified")
        self.assertIn("Kubernetes", res["answer"])
        self.assertEqual(len(res["sources"]), 1)

    # -----------------------------------------------------------------------
    # Test 6: Maximum Iteration Limit (Zero Infinite Loops)
    # -----------------------------------------------------------------------
    def test_06_maximum_iteration_limit(self):
        """Query rewriting stops after max_iterations=2 and terminates at deterministic fallback."""
        with patch.object(self.rag_service.hybrid_retriever, "search", return_value={"documents": [[]], "metadatas": [[]], "distances": [[]]}):
            res = self.rag_service.query(
                question="What is the non-existent feature in this system?",
                user=self.user,
                workflow="agentic",
            )

        self.assertEqual(res["workflow"], "agentic")
        self.assertEqual(res["answer"], FALLBACK_ANSWER)
        self.assertEqual(res["sources"], [])
        self.assertEqual(res["iterations"], 2)
        self.assertEqual(len(res["rewrites"]), 2)
        self.assertEqual(res["verification_status"], "fallback")
        self.assertTrue(any("deterministic_fallback" in step for step in res["trace"]))

    # -----------------------------------------------------------------------
    # Test 7: Zero Evidence Out-of-Corpus Fallback
    # -----------------------------------------------------------------------
    def test_07_no_evidence_fallback(self):
        """Unanswerable queries with zero corpus match return deterministic fallback response."""
        res = self.rag_service.query(
            question="What is quantum chromodynamics in interstellar dark matter?",
            user=self.user,
            workflow="agentic",
        )
        self.assertEqual(res["answer"], FALLBACK_ANSWER)
        self.assertEqual(res["sources"], [])
        self.assertEqual(res["verification_status"], "fallback")

    # -----------------------------------------------------------------------
    # Test 8: Citation Verification Failure on Hallucinated IDs
    # -----------------------------------------------------------------------
    def test_08_citation_verification_failure(self):
        """verify_citations_node detects hallucinated citation markers ([C99]) and falls back."""
        state: AgenticRAGState = {
            "question": "What is the policy?",
            "original_question": "What is the policy?",
            "security_context": SecurityContext(
                user_id="u1", tenant_id="tenant_alpha", role="viewer",
                permitted_doc_ids=frozenset(), permitted_sources=frozenset(),
            ),
            "document_id": None,
            "version_id": None,
            "top_k": 1,
            "query_category": "document_qa",
            "retrieved_documents": ["Leave policy allows 20 days."],
            "retrieved_metadata": [{"source": "hr.pdf", "page_number": 1}],
            "retrieved_distances": [0.1],
            "graded_documents": ["Leave policy allows 20 days."],
            "graded_metadata": [{"source": "hr.pdf", "page_number": 1}],
            "graded_distances": [0.1],
            "relevance_grades": ["relevant"],
            "iteration_count": 0,
            "max_iterations": 2,
            "rewrite_history": [],
            "raw_answer": "Employees receive 20 days off [C99].",
            "resolved_answer": "",
            "sources": [],
            "verification_status": "pending",
            "is_fallback": False,
            "trace": [],
        }

        res = verify_citations_node(state, self.rag_service)

        self.assertEqual(res["verification_status"], "failed")
        self.assertEqual(res["resolved_answer"], FALLBACK_ANSWER)
        self.assertEqual(res["sources"], [])
        self.assertTrue(res["is_fallback"])
        self.assertIn("hallucinated citations detected", res["trace"][-1])

    # -----------------------------------------------------------------------
    # Test 9: Multi-Tenant and ACL Isolation Across Graph Nodes
    # -----------------------------------------------------------------------
    def test_09_tenant_and_acl_isolation_across_all_nodes(self):
        """Tenant boundaries are strictly preserved: unauthorized chunks never leak into retrieval or output."""
        # 1. Register Doc in Tenant Alpha
        doc_alpha, ver_alpha = self.helper_register_doc(
            filename="alpha_confidential.pdf",
            file_bytes=b"tenant alpha secret document data with sufficient byte length for chunker",
            uploaded_by="alice@alpha.internal",
            tenant_id="tenant_alpha",
        )
        self.helper_index_chunks(
            documents=["Tenant Alpha secret project code is PROJECT_APOLLO."],
            metadatas=[{
                "source": "alpha_confidential.pdf",
                "document_id": doc_alpha.document_id,
                "version_id": ver_alpha.version_id,
                "tenant_id": "tenant_alpha",
                "status": "active",
                "page_number": 1,
                "chunk_id": f"{doc_alpha.document_id}_v1_c0",
            }],
            ids=[f"{doc_alpha.document_id}_v1_c0"],
        )

        # 2. Register Doc in Tenant Beta
        doc_beta, ver_beta = self.helper_register_doc(
            filename="beta_confidential.pdf",
            file_bytes=b"tenant beta secret document data with sufficient byte length for chunker",
            uploaded_by="bob@beta.internal",
            tenant_id="tenant_beta",
        )
        self.helper_index_chunks(
            documents=["Tenant Beta secret financial budget is FORTY_MILLION_DOLLARS."],
            metadatas=[{
                "source": "beta_confidential.pdf",
                "document_id": doc_beta.document_id,
                "version_id": ver_beta.version_id,
                "tenant_id": "tenant_beta",
                "status": "active",
                "page_number": 1,
                "chunk_id": f"{doc_beta.document_id}_v1_c0",
            }],
            ids=[f"{doc_beta.document_id}_v1_c0"],
        )

        # Alice from Tenant Alpha queries about Tenant Beta secret
        res = self.rag_service.query(
            question="What is the secret financial budget?",
            user=self.user,
            workflow="agentic",
        )

        # Must never return Tenant Beta information or sources
        self.assertNotIn("FORTY_MILLION_DOLLARS", res["answer"])
        for src in res["sources"]:
            self.assertNotEqual(src["source"], "beta_confidential.pdf")
            self.assertEqual(src["document_id"], doc_alpha.document_id)

        # Explicit cross-tenant query attempt must be rejected
        res_explicit = self.rag_service.query(
            question="What is the secret financial budget?",
            document_id=doc_beta.document_id,
            user=self.user,
            workflow="agentic",
        )
        self.assertEqual(res_explicit["answer"], FALLBACK_ANSWER)
        self.assertEqual(res_explicit["sources"], [])
        self.assertTrue(any("unauthorized document_id rejected" in step for step in res_explicit["trace"]))

    # -----------------------------------------------------------------------
    # Test 10: Unauthorized Evidence Never Reaches LLM (Defense-in-Depth)
    # -----------------------------------------------------------------------
    def test_10_unauthorized_evidence_never_reaches_llm(self):
        """generate_grounded_answer_node intercepts unauthorized chunks and never builds LLM prompt with them."""
        # User in tenant_alpha
        sec_ctx = SecurityContext(
            user_id="usr_01",
            tenant_id="tenant_alpha",
            role="viewer",
            permitted_doc_ids=frozenset(["doc_alpha_1"]),
            permitted_sources=frozenset(["alpha.pdf"]),
        )

        # Infiltrated state with an unauthorized chunk from tenant_beta
        state: AgenticRAGState = {
            "question": "What is the secret key?",
            "original_question": "What is the secret key?",
            "security_context": sec_ctx,
            "document_id": None,
            "version_id": None,
            "top_k": 1,
            "query_category": "document_qa",
            "retrieved_documents": ["Tenant Beta secret token is XYZ_999."],
            "retrieved_metadata": [{
                "source": "beta.pdf",
                "document_id": "doc_beta_99",
                "tenant_id": "tenant_beta",
            }],
            "retrieved_distances": [0.1],
            "graded_documents": ["Tenant Beta secret token is XYZ_999."],
            "graded_metadata": [{
                "source": "beta.pdf",
                "document_id": "doc_beta_99",
                "tenant_id": "tenant_beta",
            }],
            "graded_distances": [0.1],
            "relevance_grades": ["relevant"],
            "iteration_count": 0,
            "max_iterations": 2,
            "rewrite_history": [],
            "raw_answer": "",
            "resolved_answer": "",
            "sources": [],
            "verification_status": "pending",
            "is_fallback": False,
            "trace": [],
        }

        with patch.object(self.rag_service.llm, "generate") as mock_generate:
            res = generate_grounded_answer_node(state, self.rag_service)
            mock_generate.assert_not_called()

        self.assertEqual(res["raw_answer"], FALLBACK_ANSWER)
        self.assertTrue(res["is_fallback"])
        self.assertIn("zero authorized chunks available", res["trace"][-1])

    # -----------------------------------------------------------------------
    # Test 11: Backward Compatibility with Standard Workflow
    # -----------------------------------------------------------------------
    def test_11_standard_workflow_backward_compatibility(self):
        """Default and explicit workflow='standard' continue to work without breaking API contract."""
        doc, ver = self.helper_register_doc(
            filename="standard_policy.pdf",
            file_bytes=b"standard policy document content for backward compatibility verification",
            uploaded_by="admin@enterprise.internal",
            tenant_id="tenant_alpha",
        )
        self.helper_index_chunks(
            documents=["Standard workflow returns identical structure."],
            metadatas=[{
                "source": "standard_policy.pdf",
                "document_id": doc.document_id,
                "version_id": ver.version_id,
                "tenant_id": "tenant_alpha",
                "status": "active",
                "page_number": 1,
                "chunk_id": f"{doc.document_id}_v1_c0",
            }],
            ids=[f"{doc.document_id}_v1_c0"],
        )
        self.rag_service.llm.custom_response = "Standard workflow returns identical structure [C1]."

        # Query with default workflow
        res_default = self.rag_service.query(
            question="What does standard workflow return?",
            user=self.user,
        )
        self.assertIn("answer", res_default)
        self.assertIn("sources", res_default)
        self.assertEqual(res_default["workflow"], "standard")

        # Query with explicit workflow="standard"
        res_standard = self.rag_service.query(
            question="What does standard workflow return?",
            user=self.user,
            workflow="standard",
        )
        self.assertEqual(res_standard["workflow"], "standard")
        self.assertEqual(len(res_standard["sources"]), 1)

    # -----------------------------------------------------------------------
    # Test 12: FastAPI Route Integration with Agentic Mode
    # -----------------------------------------------------------------------
    def test_12_fastapi_query_endpoint_agentic_integration(self):
        """FastAPI query_documents endpoint accepts workflow='agentic' and returns structured metadata."""
        doc, ver = self.helper_register_doc(
            filename="api_test.pdf",
            file_bytes=b"api test document content for FastAPI endpoint validation in agentic mode",
            uploaded_by="admin@enterprise.internal",
            tenant_id="tenant_alpha",
        )
        self.helper_index_chunks(
            documents=["FastAPI router cleanly executes LangGraph agentic workflow."],
            metadatas=[{
                "source": "api_test.pdf",
                "document_id": doc.document_id,
                "version_id": ver.version_id,
                "tenant_id": "tenant_alpha",
                "status": "active",
                "page_number": 1,
                "chunk_id": f"{doc.document_id}_v1_c0",
            }],
            ids=[f"{doc.document_id}_v1_c0"],
        )

        req = QueryRequest(
            question="How does FastAPI execute agentic workflow?",
            top_k=2,
            workflow="agentic",
        )

        with patch("app.api.routes.rag_service", self.rag_service), \
             patch("app.api.routes.get_registry", return_value=self.registry):
            result = query_documents(request=req, current_user=self.user)

        self.assertEqual(result["workflow"], "agentic")
        self.assertIn("answer", result)
        self.assertIn("sources", result)
        self.assertIn("trace", result)
        self.assertIn("iterations", result)
        self.assertIn("rewrites", result)


if __name__ == "__main__":
    unittest.main()
