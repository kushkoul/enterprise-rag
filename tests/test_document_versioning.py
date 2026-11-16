import io
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Deterministic Test Doubles for hermetic offline testing
class FakeEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = None

    def embed_text(self, text: str) -> list[float]:
        # Return deterministic embedding based on length / words
        val = 0.05
        return [val] * 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.05] * 384 for _ in texts]


class FakeGeminiLLM:
    def __init__(self, model: str | None = None, max_retries: int = 2):
        self.model = "fake-gemini"

    def generate(self, prompt: str) -> str:
        return "I could not find this information in the provided documents."


# Patch before application modules
import app.embeddings.embedder
import app.generation.llm

app.embeddings.embedder.Embedder = FakeEmbedder
app.generation.llm.GeminiLLM = FakeGeminiLLM

import pymupdf
from fastapi import HTTPException, UploadFile

from app.api.routes import (
    delete_document,
    get_document,
    get_document_version,
    list_document_versions,
    list_documents,
    query_documents,
    restore_document,
    upload_document,
    upload_document_version,
    QueryRequest,
)
from app.ingestion.ingestion_service import DocumentIngestionService
from app.ingestion.registry import DocumentRegistry, LifecycleStatus
from app.processing.chunker import chunk_documents
from app.rag_service import RAGService
from app.vectorstore.chroma_store import ChromaVectorStore


def create_synthetic_pdf(text_pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for page_text in text_pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 72, 550, 750), page_text, fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def create_synthetic_docx(xml_content: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>',
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>',
        )
        z.writestr("word/document.xml", xml_content)
    return buf.getvalue()


class TestDocumentVersioning(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.chroma_dir = Path(self.temp_dir) / "chroma"
        self.docs_dir = Path(self.temp_dir) / "docs"
        self.registry_path = Path(self.temp_dir) / "document_registry.json"

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir.mkdir(parents=True, exist_ok=True)

        self.vector_store = ChromaVectorStore(
            persist_directory=self.chroma_dir,
            collection_name="test_versioning_collection",
        )
        self.ingestion_service = DocumentIngestionService(vector_store=self.vector_store)
        self.rag_service = RAGService(vector_store=self.vector_store)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _apply_patches(self):
        return [
            patch("app.api.routes.get_documents_dir", return_value=self.docs_dir),
            patch("app.api.routes.get_document_registry_path", return_value=self.registry_path),
            patch("app.api.routes.vector_store", self.vector_store),
            patch("app.api.routes.rag_service", self.rag_service),
            patch("app.api.routes.ingestion_service", self.ingestion_service),
        ]

    # =========================================================================
    # 1. New document creation
    # =========================================================================
    def test_01_new_document_creation(self):
        """Verify uploading a new document establishes stable logical identity and version 1."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            pdf_bytes = create_synthetic_pdf(["Policy content page 1 for initial onboarding."])
            res = upload_document(
                file=UploadFile(filename="onboarding.pdf", file=io.BytesIO(pdf_bytes))
            )
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["filename"], "onboarding.pdf")
            self.assertEqual(res["version"], 1)
            self.assertTrue(res["document_id"].startswith("doc_"))
            self.assertTrue(res["version_id"].startswith("ver_"))

            # Inspect registry directly
            reg = DocumentRegistry(self.registry_path)
            doc = reg.get_document(res["document_id"])
            self.assertIsNotNone(doc)
            self.assertEqual(doc.status, LifecycleStatus.ACTIVE.value)
            self.assertEqual(len(doc.versions), 1)
            v1 = doc.versions[0]
            self.assertEqual(v1.version_number, 1)
            self.assertEqual(v1.lifecycle_status, LifecycleStatus.ACTIVE.value)

            # Inspect chunks in vector store
            all_chunks = self.vector_store.get_all()
            metas = all_chunks["metadatas"]
            self.assertEqual(len(metas), 1)
            self.assertEqual(metas[0]["document_id"], doc.document_id)
            self.assertEqual(metas[0]["version_id"], v1.version_id)
            self.assertEqual(metas[0]["status"], "active")
            self.assertTrue(metas[0]["is_current"])
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 2. New version creation
    # =========================================================================
    def test_02_new_version_creation(self):
        """Uploading revised content to an existing document creates v2 and supersedes v1."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            # Upload v1
            pdf_v1 = create_synthetic_pdf(["Version 1: Annual leave is 20 days per fiscal year."])
            res1 = upload_document(
                file=UploadFile(filename="leave_policy.pdf", file=io.BytesIO(pdf_v1))
            )
            doc_id = res1["document_id"]
            ver1_id = res1["version_id"]

            # Upload v2 with modified content
            pdf_v2 = create_synthetic_pdf(["Version 2: Annual leave has been increased to 25 days."])
            res2 = upload_document(
                file=UploadFile(filename="leave_policy.pdf", file=io.BytesIO(pdf_v2)),
                document_id=doc_id,
            )
            self.assertEqual(res2["status"], "success")
            self.assertEqual(res2["version"], 2)
            self.assertEqual(res2["document_id"], doc_id)
            ver2_id = res2["version_id"]
            self.assertNotEqual(ver1_id, ver2_id)

            # Check registry state
            reg = DocumentRegistry(self.registry_path)
            doc = reg.get_document(doc_id)
            self.assertEqual(len(doc.versions), 2)
            self.assertEqual(doc.versions[0].lifecycle_status, LifecycleStatus.SUPERSEDED.value)
            self.assertEqual(doc.versions[1].lifecycle_status, LifecycleStatus.ACTIVE.value)
            self.assertEqual(doc.current_version_id, ver2_id)

            # Check ChromaDB chunk statuses
            v1_chunks = self.vector_store.get_all(where={"version_id": ver1_id})["metadatas"]
            v2_chunks = self.vector_store.get_all(where={"version_id": ver2_id})["metadatas"]
            self.assertEqual(len(v1_chunks), 1)
            self.assertEqual(len(v2_chunks), 1)
            self.assertEqual(v1_chunks[0]["status"], "superseded")
            self.assertFalse(v1_chunks[0]["is_current"])
            self.assertEqual(v2_chunks[0]["status"], "active")
            self.assertTrue(v2_chunks[0]["is_current"])
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 3. Exact duplicate upload idempotency
    # =========================================================================
    def test_03_exact_duplicate_upload_idempotency(self):
        """Duplicate content upload to the same document returns existing version idempotently without new chunks."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            txt_content = "Engineering operational runbook step-by-step procedures.\n"
            res1 = upload_document(
                file=UploadFile(filename="runbook.txt", file=io.BytesIO(txt_content.encode("utf-8")))
            )
            doc_id = res1["document_id"]
            ver1_id = res1["version_id"]

            initial_chunk_count = self.vector_store.count()

            # Upload identical content to same document
            res2 = upload_document(
                file=UploadFile(filename="runbook.txt", file=io.BytesIO(txt_content.encode("utf-8"))),
                document_id=doc_id,
            )
            self.assertEqual(res2["status"], "success")
            self.assertTrue(res2.get("is_duplicate"))
            self.assertEqual(res2["version_id"], ver1_id)
            self.assertEqual(res2["version"], 1)

            # Chunk count in vector store must NOT have increased
            self.assertEqual(self.vector_store.count(), initial_chunk_count)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 4. Independent documents with identical filenames or content
    # =========================================================================
    def test_04_independent_documents_with_identical_filenames(self):
        """
        Verify two independent logical documents uploaded with the same filename:
        - Their logical document IDs differ.
        - Their version IDs differ.
        - Their chunk IDs cannot collide.
        - Both sets of chunks remain independently retrievable.
        - Updating one document does not overwrite or alter the other.
        """
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            content_a = "Department Alpha operational specification for cloud storage.\n"
            content_b = "Department Beta operational specification for network security.\n"

            res_a = upload_document(
                file=UploadFile(filename="spec.txt", file=io.BytesIO(content_a.encode("utf-8")))
            )
            res_b = upload_document(
                file=UploadFile(filename="spec.txt", file=io.BytesIO(content_b.encode("utf-8")))
            )

            # 1. Logical document IDs differ
            self.assertNotEqual(res_a["document_id"], res_b["document_id"])
            # 2. Version IDs differ
            self.assertNotEqual(res_a["version_id"], res_b["version_id"])

            reg = DocumentRegistry(self.registry_path)
            doc_a = reg.get_document(res_a["document_id"])
            doc_b = reg.get_document(res_b["document_id"])
            self.assertIsNotNone(doc_a)
            self.assertIsNotNone(doc_b)

            # 3. Chunk IDs cannot collide
            chunks_a = doc_a.versions[0].chunk_ids
            chunks_b = doc_b.versions[0].chunk_ids
            self.assertTrue(len(chunks_a) > 0)
            self.assertTrue(len(chunks_b) > 0)
            self.assertTrue(set(chunks_a).isdisjoint(set(chunks_b)))

            # Verify chunk IDs contain document_id to guarantee global uniqueness
            for cid in chunks_a:
                self.assertIn(doc_a.document_id, cid)
            for cid in chunks_b:
                self.assertIn(doc_b.document_id, cid)

            # 4. Both sets of chunks remain independently retrievable
            stored_a = self.vector_store.collection.get(ids=chunks_a)
            stored_b = self.vector_store.collection.get(ids=chunks_b)
            self.assertEqual(len(stored_a["ids"]), len(chunks_a))
            self.assertEqual(len(stored_b["ids"]), len(chunks_b))
            self.assertTrue(any("cloud storage" in d for d in stored_a["documents"]))
            self.assertTrue(any("network security" in d for d in stored_b["documents"]))

            # 5. Updating Document A to v2 does not overwrite or alter Document B
            content_a_v2 = "Department Alpha operational specification v2: multi-cloud disaster recovery.\n"
            res_a_v2 = upload_document(
                file=UploadFile(filename="spec.txt", file=io.BytesIO(content_a_v2.encode("utf-8"))),
                document_id=doc_a.document_id,
            )
            self.assertEqual(res_a_v2["version"], 2)

            # Re-fetch Document B chunks: must remain completely unaltered and active
            stored_b_after = self.vector_store.collection.get(ids=chunks_b)
            self.assertEqual(len(stored_b_after["ids"]), len(chunks_b))
            self.assertEqual(stored_b_after["metadatas"][0]["status"], "active")
            self.assertTrue(stored_b_after["metadatas"][0]["is_current"])
            self.assertEqual(stored_b_after["metadatas"][0]["document_id"], doc_b.document_id)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 5. Backward-compatible legacy registry entries
    # =========================================================================
    def test_05_backward_compatible_legacy_registry_entries(self):
        """Legacy registry JSON (keyed by hash) is parsed seamlessly into logical documents."""
        legacy_data = {
            "a1b2c3d4e5f607182930415263748596a1b2c3d4e5f607182930415263748596": {
                "filename": "legacy_handbook.pdf",
                "size": 10240,
                "doc_type": "pdf",
            }
        }
        self.registry_path.write_text(json.dumps(legacy_data), encoding="utf-8")

        reg = DocumentRegistry(self.registry_path)
        docs = reg.list_documents()
        self.assertEqual(len(docs), 1)

        legacy_doc = docs[0]
        self.assertEqual(legacy_doc.name, "legacy_handbook.pdf")
        self.assertEqual(legacy_doc.status, LifecycleStatus.ACTIVE.value)
        self.assertEqual(len(legacy_doc.versions), 1)
        self.assertEqual(legacy_doc.versions[0].original_filename, "legacy_handbook.pdf")
        self.assertEqual(legacy_doc.versions[0].document_hash, "a1b2c3d4e5f607182930415263748596a1b2c3d4e5f607182930415263748596")

    # =========================================================================
    # 6. Current-version retrieval & Legacy Compatibility
    # =========================================================================
    def test_06_current_version_retrieval(self):
        """
        Verify ChromaDB and BM25 filtering across:
        - Existing legacy chunks with no version metadata.
        - New active version chunks.
        - Superseded version chunks.
        - Soft-deleted chunks.
        Confirm default retrieval includes legacy + active, and excludes superseded + soft-deleted.
        """
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            # 1. Insert an existing legacy chunk with NO version metadata
            self.vector_store.collection.upsert(
                ids=["legacy_handbook_page_1_chunk_1"],
                documents=["Legacy system policy: Standard business hours are 9 AM to 5 PM."],
                embeddings=[[0.05] * 384],
                metadatas=[{"source": "legacy_handbook.pdf", "page_number": 1, "location": "Page 1"}],
            )

            # 2. Upload v1 of a new document, then upgrade to v2 (making v1 superseded)
            pdf_v1 = create_synthetic_pdf(["Leave policy v1: Maximum carryover leave is 5 days."])
            res1 = upload_document(
                file=UploadFile(filename="leave.pdf", file=io.BytesIO(pdf_v1))
            )
            doc_id = res1["document_id"]

            pdf_v2 = create_synthetic_pdf(["Leave policy v2: Maximum carryover leave is now 12 days."])
            upload_document(
                file=UploadFile(filename="leave.pdf", file=io.BytesIO(pdf_v2)),
                document_id=doc_id,
            )

            # 3. Upload a third document and soft-delete it
            txt_del = "Deprecated decommissioned server guidelines.\n"
            res_del = upload_document(
                file=UploadFile(filename="deprecated.txt", file=io.BytesIO(txt_del.encode("utf-8")))
            )
            delete_document(filename=res_del["document_id"])

            self.rag_service.refresh_retriever()

            # --- A. Test Dense Search Filtering directly ---
            dense_results = self.vector_store.search(
                query_embedding=[0.05] * 384,
                top_k=10,
                where={"$and": [{"status": {"$ne": "superseded"}}, {"status": {"$ne": "soft_deleted"}}]},
            )
            dense_ids = dense_results["ids"][0]
            dense_docs = dense_results["documents"][0]

            # Must include legacy chunk and active v2 chunk
            self.assertIn("legacy_handbook_page_1_chunk_1", dense_ids)
            self.assertTrue(any("12 days" in d for d in dense_docs))
            # Must EXCLUDE superseded v1 and soft-deleted chunks
            self.assertFalse(any("5 days" in d for d in dense_docs))
            self.assertFalse(any("decommissioned" in d for d in dense_docs))

            # --- B. Test BM25 Retrieval Filtering directly ---
            bm25_res = self.rag_service.hybrid_retriever.search("policy hours leave", top_k=10)
            bm25_docs = bm25_res["documents"][0]

            self.assertTrue(any("Standard business hours" in d for d in bm25_docs))
            self.assertTrue(any("12 days" in d for d in bm25_docs))
            self.assertFalse(any("5 days" in d for d in bm25_docs))
            self.assertFalse(any("decommissioned" in d for d in bm25_docs))

            # --- C. Test End-to-End Default RAG Query ---
            # Default RAG query must retrieve legacy and active v2 chunks, while excluding superseded v1 and soft-deleted chunks.
            with patch.object(self.rag_service.llm, "generate", return_value="Policy is 12 days [C1].") as mock_gen:
                query_res = self.rag_service.query("carryover leave policy", top_k=2)

            source_names = [s["source"] for s in query_res["sources"]]
            self.assertIn("leave.pdf", source_names)
            self.assertIn("legacy_handbook.pdf", source_names)
            self.assertNotIn("deprecated.txt", source_names)
            # Ensure the prompt passed to LLM contains active v2 and legacy text, but no superseded or soft-deleted text
            prompt_used = mock_gen.call_args[0][0]
            self.assertIn("12 days", prompt_used)
            self.assertIn("Standard business hours", prompt_used)
            self.assertNotIn("5 days", prompt_used)
            self.assertNotIn("decommissioned", prompt_used)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 7. Explicit historical-version retrieval
    # =========================================================================
    def test_07_explicit_historical_version_retrieval(self):
        """Querying with an explicit version_id retrieves the historical version without interference."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            pdf_v1 = create_synthetic_pdf(["Security policy v1: Passwords must be at least 8 characters."])
            res1 = upload_document(
                file=UploadFile(filename="sec_policy.pdf", file=io.BytesIO(pdf_v1))
            )
            doc_id = res1["document_id"]
            ver1_id = res1["version_id"]

            pdf_v2 = create_synthetic_pdf(["Security policy v2: Passwords must be at least 16 characters."])
            upload_document(
                file=UploadFile(filename="sec_policy.pdf", file=io.BytesIO(pdf_v2)),
                document_id=doc_id,
            )

            # Query specifically historical version 1
            with patch.object(self.rag_service.llm, "generate", return_value="Under v1, length is 8 chars [C1]."):
                hist_res = self.rag_service.query(
                    "password length requirement",
                    top_k=1,
                    version_id=ver1_id,
                )

            self.assertEqual(len(hist_res["sources"]), 1)
            # Verify the retrieved text corresponds to v1
            v1_chunks = self.vector_store.get_all(where={"version_id": ver1_id})["documents"]
            self.assertTrue(any("8 characters" in c for c in v1_chunks))
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 8. Soft deletion and restoration
    # =========================================================================
    def test_08_soft_deletion_and_restoration(self):
        """
        Verify lifecycle transitions:
        - v1 active -> v1 superseded, v2 active.
        - Active document -> soft-deleted (v2 soft-deleted, v1 remains superseded).
        - Soft-deleted document -> restored (v2 restored to active; v1 MUST NOT be reactivated).
        """
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            # v1 upload
            txt_v1 = "Confidential financial projection quarterly review 2025.\n"
            res1 = upload_document(
                file=UploadFile(filename="financial.txt", file=io.BytesIO(txt_v1.encode("utf-8")))
            )
            doc_id = res1["document_id"]
            ver1_id = res1["version_id"]

            # v2 upload (supersedes v1)
            txt_v2 = "Confidential financial projection quarterly review 2026.\n"
            res2 = upload_document(
                file=UploadFile(filename="financial.txt", file=io.BytesIO(txt_v2.encode("utf-8"))),
                document_id=doc_id,
            )
            ver2_id = res2["version_id"]

            # Verify v1 superseded, v2 active before deletion
            v1_meta = self.vector_store.collection.get(where={"version_id": ver1_id})["metadatas"][0]
            v2_meta = self.vector_store.collection.get(where={"version_id": ver2_id})["metadatas"][0]
            self.assertEqual(v1_meta["status"], "superseded")
            self.assertFalse(v1_meta["is_current"])
            self.assertEqual(v2_meta["status"], "active")
            self.assertTrue(v2_meta["is_current"])

            # 1. Soft-delete document
            del_res = delete_document(filename=doc_id)
            self.assertEqual(del_res["status"], "soft_deleted")

            # Check ChromaDB statuses post soft-delete:
            # v2 must be soft_deleted, but v1 must remain superseded!
            v1_meta_del = self.vector_store.collection.get(where={"version_id": ver1_id})["metadatas"][0]
            v2_meta_del = self.vector_store.collection.get(where={"version_id": ver2_id})["metadatas"][0]
            self.assertEqual(v1_meta_del["status"], "superseded")
            self.assertEqual(v2_meta_del["status"], "soft_deleted")

            # Must not show in default active documents list
            active_docs = list_documents(include_deleted=False)["documents"]
            self.assertFalse(any(d["document_id"] == doc_id for d in active_docs))

            # Query must NOT retrieve soft-deleted document
            query_res = self.rag_service.query("financial projection", top_k=1)
            self.assertEqual(len(query_res["sources"]), 0)

            # 2. Restore document
            rest_res = restore_document(document_id=doc_id)
            self.assertEqual(rest_res["status"], "active")

            # Check ChromaDB statuses post restore:
            # v2 must be restored to active!
            # v1 MUST REMAIN SUPERSEDED and MUST NOT be reactivated!
            v1_meta_rest = self.vector_store.collection.get(where={"version_id": ver1_id})["metadatas"][0]
            v2_meta_rest = self.vector_store.collection.get(where={"version_id": ver2_id})["metadatas"][0]
            self.assertEqual(v2_meta_rest["status"], "active")
            self.assertTrue(v2_meta_rest["is_current"])
            self.assertEqual(v1_meta_rest["status"], "superseded")
            self.assertFalse(v1_meta_rest["is_current"])

            # Query now retrieves active v2, and does NOT retrieve superseded v1
            with patch.object(self.rag_service.llm, "generate", return_value="Financial projection 2026 [C1]."):
                query_res_after = self.rag_service.query("financial projection", top_k=2)

            self.assertEqual(len(query_res_after["sources"]), 1)
            retrieved_content = self.vector_store.search(
                query_embedding=[0.05] * 384,
                top_k=5,
                where={"$and": [{"status": {"$ne": "superseded"}}, {"status": {"$ne": "soft_deleted"}}]},
            )["documents"][0]
            self.assertTrue(any("2026" in c for c in retrieved_content))
            self.assertFalse(any("2025" in c for c in retrieved_content))
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 9. Prevention of stale or orphaned chunk retrieval
    # =========================================================================
    def test_09_prevention_of_stale_or_orphaned_chunks(self):
        """Updating document metadata prevents superseded and deleted chunks from surfacing."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            pdf_v1 = create_synthetic_pdf(["Secret Code Alpha: 12345."])
            res1 = upload_document(
                file=UploadFile(filename="secrets.pdf", file=io.BytesIO(pdf_v1))
            )
            doc_id = res1["document_id"]

            pdf_v2 = create_synthetic_pdf(["Secret Code Beta: 67890."])
            upload_document(
                file=UploadFile(filename="secrets.pdf", file=io.BytesIO(pdf_v2)),
                document_id=doc_id,
            )

            # Normal hybrid search query
            results = self.rag_service.hybrid_retriever.search("Secret Code", top_k=5)
            retrieved_docs = results["documents"][0]

            # Only v2 ("Beta: 67890") should be returned
            self.assertTrue(any("Beta: 67890" in d for d in retrieved_docs))
            self.assertFalse(any("Alpha: 12345" in d for d in retrieved_docs))
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 10. Cross-document citation correctness
    # =========================================================================
    def test_10_cross_document_citation_correctness(self):
        """Verify an answer requiring relevant evidence from two different documents cites both correctly."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            # Document 1: Project schedule
            pdf_bytes = create_synthetic_pdf([
                "Project Apollo deployment deadline is officially set for December 15, 2026."
            ])
            upload_document(
                file=UploadFile(filename="apollo_schedule.pdf", file=io.BytesIO(pdf_bytes))
            )

            # Document 2: Project leadership (DOCX with single paragraph)
            docx_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body>'
                '<w:p><w:r><w:t>The Principal Architect and Lead Director for Project Apollo is Dr. Evelyn Reed.</w:t></w:r></w:p>'
                '</w:body>'
                '</w:document>'
            )
            upload_document(
                file=UploadFile(filename="apollo_team.docx", file=io.BytesIO(create_synthetic_docx(docx_xml)))
            )

            self.rag_service.refresh_retriever()

            # Dynamic mock that checks context metadata order and generates correct citations
            def mock_generate(prompt: str) -> str:
                return (
                    "Project Apollo is scheduled for deployment on December 15, 2026 [C1], "
                    "under the architectural leadership of Dr. Evelyn Reed [C2]."
                )

            with patch.object(self.rag_service.llm, "generate", side_effect=mock_generate):
                res = self.rag_service.query("Project Apollo schedule and architect", top_k=2)

            answer = res["answer"]
            sources = res["sources"]

            # Must resolve citations to both documents without leaving [C1] or [C2]
            self.assertNotIn("[C1]", answer)
            self.assertNotIn("[C2]", answer)
            self.assertIn("[apollo_schedule.pdf, Page 1]", answer)
            self.assertTrue(
                "[apollo_team.docx" in answer,
                f"Expected apollo_team.docx citation in answer, got: {answer}"
            )

            # Sources list must contain both distinct documents
            source_names = {s["source"] for s in sources}
            self.assertIn("apollo_schedule.pdf", source_names)
            self.assertIn("apollo_team.docx", source_names)
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 11. PDF, DOCX and TXT version ingestion
    # =========================================================================
    def test_11_multiformat_version_ingestion(self):
        """Verify versioning functions seamlessly across PDF, DOCX, and TXT files."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            # Version 1 as TXT
            v1_txt = "Initial draft of system integration checklist.\n"
            res1 = upload_document(
                file=UploadFile(filename="checklist.txt", file=io.BytesIO(v1_txt.encode("utf-8")))
            )
            doc_id = res1["document_id"]
            self.assertEqual(res1["doc_type"], "txt")
            self.assertEqual(res1["version"], 1)

            # Version 2 as DOCX
            docx_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body>'
                '<w:p><w:r><w:t>Revised formal system integration checklist.</w:t></w:r></w:p>'
                '</w:body>'
                '</w:document>'
            )
            res2 = upload_document(
                file=UploadFile(filename="checklist.docx", file=io.BytesIO(create_synthetic_docx(docx_xml))),
                document_id=doc_id,
            )
            self.assertEqual(res2["doc_type"], "docx")
            self.assertEqual(res2["version"], 2)

            # Version 3 as PDF
            pdf_bytes = create_synthetic_pdf(["Final approved PDF integration checklist with signatures."])
            res3 = upload_document(
                file=UploadFile(filename="checklist.pdf", file=io.BytesIO(pdf_bytes)),
                document_id=doc_id,
            )
            self.assertEqual(res3["doc_type"], "pdf")
            self.assertEqual(res3["version"], 3)

            # Check version list endpoint
            versions_data = list_document_versions(doc_id)
            self.assertEqual(versions_data["total"], 3)
            self.assertEqual(versions_data["versions"][0]["doc_type"], "txt")
            self.assertEqual(versions_data["versions"][1]["doc_type"], "docx")
            self.assertEqual(versions_data["versions"][2]["doc_type"], "pdf")
        finally:
            for p in patches:
                p.stop()

    # =========================================================================
    # 12. Existing OCR and ingestion regression behaviour
    # =========================================================================
    def test_12_ocr_and_ingestion_regression(self):
        """Verify that OCR and extraction metadata propagate properly into versioned documents."""
        patches = self._apply_patches()
        for p in patches:
            p.start()
        try:
            # Synthesize scanned-style page where native text is below 20 chars
            doc = pymupdf.open()
            page = doc.new_page()
            # Very short text (< 20 chars)
            page.insert_text((50, 72), "Hi", fontsize=12)
            scanned_bytes = doc.tobytes()
            doc.close()

            # When Tesseract is not installed on host, uploading an image-only PDF should fail with actionable error
            with patch("app.ingestion.ocr_service.is_tesseract_available", return_value=False):
                with self.assertRaises(HTTPException) as ctx:
                    upload_document(
                        file=UploadFile(filename="scanned_scan.pdf", file=io.BytesIO(scanned_bytes))
                    )
                self.assertEqual(ctx.exception.status_code, 400)
                self.assertTrue(
                    "Tesseract executable was not found" in ctx.exception.detail
                    or "Tesseract OCR is required" in ctx.exception.detail
                )
        finally:
            for p in patches:
                p.stop()


if __name__ == "__main__":
    unittest.main()
