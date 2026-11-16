import io
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

# -----------------------------------------------------------------------------
# Offline Safeguards & Embedding Model Mocking
# -----------------------------------------------------------------------------
# Force Hugging Face & Transformers into offline mode so no HTTP checks occur.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Deterministic Test Doubles for Embedder & GeminiLLM
class FakeEmbedder:
    """
    Deterministic fake embedder for hermetic offline testing.
    Produces 384-dimensional vectors matching all-MiniLM-L6-v2 dimensionality
    without downloading or initializing any real ML models.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = None

    def embed_text(self, text: str) -> list[float]:
        return [0.05] * 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.05] * 384 for _ in texts]


class FakeGeminiLLM:
    """
    Test Double for Gemini LLM to prevent external API calls in integration tests.
    """
    def __init__(self, model: str | None = None, max_retries: int = 2):
        self.model = "fake-gemini"

    def generate(self, prompt: str) -> str:
        return "I could not find this information in the provided documents."


# Patch Embedder & GeminiLLM before any application modules are imported
import app.embeddings.embedder
import app.generation.llm

app.embeddings.embedder.Embedder = FakeEmbedder
app.generation.llm.GeminiLLM = FakeGeminiLLM

import pymupdf
from fastapi import HTTPException, UploadFile

from app.api.routes import delete_document, list_documents, upload_document
from app.ingestion.ingestion_service import DocumentIngestionService
from app.ingestion.loaders.base import compute_sha256
from app.processing.chunker import chunk_documents
from app.rag_service import RAGService
from app.vectorstore.chroma_store import ChromaVectorStore
from app.main import app


def create_synthetic_pdf(text_pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for page_text in text_pages:
        page = doc.new_page()
        page.insert_text((50, 72), page_text, fontsize=12)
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


class TestB12Integration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.chroma_dir = Path(self.temp_dir) / "chroma"
        self.docs_dir = Path(self.temp_dir) / "docs"
        self.registry_path = Path(self.temp_dir) / "document_registry.json"

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir.mkdir(parents=True, exist_ok=True)

        self.vector_store = ChromaVectorStore(
            persist_directory=self.chroma_dir,
            collection_name="test_b1_2_collection",
        )
        self.ingestion_service = DocumentIngestionService(vector_store=self.vector_store)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # =========================================================================
    # 1. PDF Backward-Compatibility Regression
    # =========================================================================
    def test_pdf_backward_compatibility(self):
        """Verify PDF chunk IDs, metadata, and citations match legacy format exactly."""
        pdf_bytes = create_synthetic_pdf([
            "Enterprise Policy Section 1: This is page one of the formal compliance document.",
            "Enterprise Policy Section 2: This is page two containing operational instructions.",
        ])
        pdf_path = self.docs_dir / "compliance_policy.pdf"
        pdf_path.write_bytes(pdf_bytes)

        # Ingest via backward-compatible ingest_pdf
        res = self.ingestion_service.ingest_pdf(str(pdf_path))
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["filename"], "compliance_policy.pdf")
        self.assertEqual(res["doc_type"], "pdf")
        self.assertEqual(res["pages_processed"], 2)
        self.assertEqual(res["units_processed"], 2)

        # Check ChromaDB contents
        all_data = self.vector_store.get_all()
        ids = all_data["ids"]
        metadatas = all_data["metadatas"]

        # PDF Chunk ID format: {document_name}_page_{page_number}_chunk_{chunk_index}
        expected_p1_prefix = "compliance_policy_page_1_chunk_"
        expected_p2_prefix = "compliance_policy_page_2_chunk_"
        self.assertTrue(any(i.startswith(expected_p1_prefix) for i in ids))
        self.assertTrue(any(i.startswith(expected_p2_prefix) for i in ids))

        # Check metadata
        for meta in metadatas:
            self.assertEqual(meta["source"], "compliance_policy.pdf")
            self.assertIn("page_number", meta)
            self.assertIsInstance(meta["page_number"], int)
            self.assertIn("location", meta)
            self.assertTrue(meta["location"].startswith("Page "))
            # Ensure no None stored
            for v in meta.values():
                self.assertIsNotNone(v)

    def test_legacy_chroma_pdf_records_citation_resolution(self):
        """Verify legacy ChromaDB records with only source and page_number resolve correctly."""
        # Directly insert legacy record into vector store without 'location'
        legacy_chunk = {
            "chunk_id": "legacy_doc_page_3_chunk_1",
            "source": "legacy_doc.pdf",
            "page_number": 3,
            "text": "Legacy enterprise information regarding security rules.",
        }
        self.vector_store.collection.upsert(
            ids=[legacy_chunk["chunk_id"]],
            documents=[legacy_chunk["text"]],
            embeddings=[[0.05] * 384],
            metadatas=[{"source": legacy_chunk["source"], "page_number": 3}],
        )

        rag = RAGService(vector_store=self.vector_store)
        with patch.object(rag.llm, "generate", return_value="Security rules apply [C1]."):
            query_res = rag.query("security rules", top_k=1)

        # Citation should be resolved as [legacy_doc.pdf, Page 3]
        self.assertIn("[legacy_doc.pdf, Page 3]", query_res["answer"])
        self.assertEqual(len(query_res["sources"]), 1)
        src = query_res["sources"][0]
        self.assertEqual(src["source"], "legacy_doc.pdf")
        self.assertEqual(src["location"], "Page 3")
        self.assertEqual(src["page_number"], 3)

    # =========================================================================
    # 2. DOCX Ingestion & Chunk ID Determinism
    # =========================================================================
    def test_docx_ingestion_and_chunk_ids(self):
        """Verify DOCX deterministic chunk IDs, metadata, table rows, and citations."""
        xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Architecture Design</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>The platform uses a hybrid retriever with RRF ranking.</w:t></w:r></w:p>'
            '<w:tbl>'
            '<w:tr>'
            '<w:tc><w:p><w:r><w:t>Component</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:p><w:r><w:t>Technology</w:t></w:r></w:p></w:tc>'
            '</w:tr>'
            '<w:tr>'
            '<w:tc><w:p><w:r><w:t>Vector Store</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:p><w:r><w:t>ChromaDB</w:t></w:r></w:p></w:tc>'
            '</w:tr>'
            '</w:tbl>'
            '</w:body>'
            '</w:document>'
        )
        docx_bytes = create_synthetic_docx(xml)
        docx_path = self.docs_dir / "system_spec.docx"
        docx_path.write_bytes(docx_bytes)

        expected_hash = compute_sha256(docx_path)

        res = self.ingestion_service.ingest_document(str(docx_path))
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["filename"], "system_spec.docx")
        self.assertEqual(res["doc_type"], "docx")
        self.assertIsNone(res["pages_processed"])
        self.assertGreater(res["units_processed"], 0)

        all_data = self.vector_store.get_all()
        ids = all_data["ids"]
        metadatas = all_data["metadatas"]

        # DOCX Chunk ID format: {document_name}_docx_{document_hash}_u{unit_index}_chunk_{chunk_index}
        for chunk_id in ids:
            self.assertTrue(chunk_id.startswith(f"system_spec_docx_{expected_hash}_u"))
            self.assertIn("_chunk_", chunk_id)

        # Verify no None in metadatas
        for meta in metadatas:
            for k, v in meta.items():
                self.assertIsNotNone(v, f"Metadata key {k} has None value")
            self.assertEqual(meta["doc_type"], "docx")
            self.assertEqual(meta["document_hash"], expected_hash)
            self.assertIn("location", meta)

        # Check table row metadata exists
        table_metas = [m for m in metadatas if m.get("element_type") == "table_row"]
        self.assertGreater(len(table_metas), 0)
        self.assertEqual(table_metas[0]["table_index"], 1)
        self.assertIn("Row", table_metas[0]["location"])

    def test_docx_reingestion_deterministic_and_collision_free(self):
        """Verify identical DOCX produces same IDs, while different content produces distinct IDs."""
        xml_1 = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>Version 1 of the architecture design document.</w:t></w:r></w:p></w:body>'
            '</w:document>'
        )
        xml_2 = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>Version 2 with completely altered system requirements.</w:t></w:r></w:p></w:body>'
            '</w:document>'
        )
        bytes_1 = create_synthetic_docx(xml_1)
        bytes_2 = create_synthetic_docx(xml_2)

        file_1 = self.docs_dir / "notes.docx"
        file_1.write_bytes(bytes_1)

        from app.ingestion.loaders.docx_loader import DocxLoader
        loader_1a = DocxLoader()
        chunks_1a = chunk_documents(loader_1a.load(str(file_1)))

        loader_1b = DocxLoader()
        chunks_1b = chunk_documents(loader_1b.load(str(file_1)))

        # Deterministic: Identical bytes produce identical chunk IDs
        self.assertEqual([c["chunk_id"] for c in chunks_1a], [c["chunk_id"] for c in chunks_1b])

        # Overwrite with different content
        file_1.write_bytes(bytes_2)
        loader_2 = DocxLoader()
        chunks_2 = chunk_documents(loader_2.load(str(file_1)))

        # Collision-resistant: Different bytes with same filename produce different chunk IDs
        ids_1 = [c["chunk_id"] for c in chunks_1a]
        ids_2 = [c["chunk_id"] for c in chunks_2]
        self.assertNotEqual(ids_1, ids_2)

    # =========================================================================
    # 3. TXT Ingestion & Chunk IDs
    # =========================================================================
    def test_txt_ingestion_and_chunk_ids(self):
        """Verify TXT line-range locations, deterministic chunk IDs, and metadata."""
        lines = [f"Line {i}: This is an enterprise audit log statement." for i in range(1, 31)]
        txt_content = "\n".join(lines)
        txt_bytes = txt_content.encode("utf-8")
        txt_path = self.docs_dir / "server_audit.txt"
        txt_path.write_bytes(txt_bytes)

        expected_hash = compute_sha256(txt_path)

        res = self.ingestion_service.ingest_document(str(txt_path))
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["filename"], "server_audit.txt")
        self.assertEqual(res["doc_type"], "txt")
        self.assertIsNone(res["pages_processed"])

        all_data = self.vector_store.get_all()
        ids = all_data["ids"]
        metadatas = all_data["metadatas"]

        # TXT Chunk ID format: {document_name}_txt_{document_hash}_u{unit_index}_chunk_{chunk_index}
        for chunk_id in ids:
            self.assertTrue(chunk_id.startswith(f"server_audit_txt_{expected_hash}_u"))
            self.assertIn("_chunk_", chunk_id)

        for meta in metadatas:
            self.assertEqual(meta["doc_type"], "txt")
            self.assertEqual(meta["document_hash"], expected_hash)
            self.assertIn("location", meta)
            self.assertTrue(meta["location"].startswith("Lines "))
            self.assertIn("line_start", meta)
            self.assertIn("line_end", meta)
            for v in meta.values():
                self.assertIsNotNone(v)

    # =========================================================================
    # 4. Mixed-Format Retrieval & Multi-Document Citations
    # =========================================================================
    def test_mixed_format_retrieval_and_citations(self):
        """Index PDF, DOCX, and TXT, and verify citation resolution and source structures."""
        # 1. Ingest PDF
        pdf_path = self.docs_dir / "policy.pdf"
        pdf_path.write_bytes(create_synthetic_pdf(["PDF Compliance rule about remote access security."]))
        self.ingestion_service.ingest_document(str(pdf_path))

        # 2. Ingest DOCX
        docx_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Security Guidelines</w:t></w:r></w:p>'
            '</w:body>'
            '</w:document>'
        )
        docx_path = self.docs_dir / "guide.docx"
        docx_path.write_bytes(create_synthetic_docx(docx_xml))
        self.ingestion_service.ingest_document(str(docx_path))

        # 3. Ingest TXT
        txt_path = self.docs_dir / "audit.txt"
        txt_path.write_text("TXT statement: Audit log shows user access security from authorized subnet.\n", encoding="utf-8")
        self.ingestion_service.ingest_document(str(txt_path))

        rag = RAGService(vector_store=self.vector_store)
        rag.refresh_retriever()

        # Mock LLM output that cites all 3 sources
        simulated_llm_answer = (
            "According to the policy [C1], remote access is strictly regulated. "
            "Password guidelines require MFA [C2], and audit logs confirm authorization [C3]."
        )
        with patch.object(rag.llm, "generate", return_value=simulated_llm_answer):
            query_res = rag.query("security access guidelines", top_k=3)

        answer = query_res["answer"]
        sources = query_res["sources"]

        # Assert citations resolved without [C1] remaining
        self.assertNotIn("[C1]", answer)
        self.assertNotIn("[C2]", answer)
        self.assertNotIn("[C3]", answer)

        # Check resolved citations format
        self.assertIn("[policy.pdf, Page 1]", answer)
        self.assertTrue(
            "[guide.docx, Section: Security Guidelines, Para 1]" in answer
            or "[guide.docx, Heading: Security Guidelines]" in answer
            or "[guide.docx, Section: Security Guidelines" in answer,
            f"Expected guide.docx citation in answer, got: {answer}"
        )
        self.assertIn("[audit.txt, Line 1]", answer)

        # Verify sources array
        self.assertEqual(len(sources), 3)
        sources_by_file = {s["source"]: s for s in sources}
        self.assertIn("policy.pdf", sources_by_file)
        self.assertIn("guide.docx", sources_by_file)
        self.assertIn("audit.txt", sources_by_file)

        self.assertEqual(sources_by_file["policy.pdf"]["location"], "Page 1")
        self.assertEqual(sources_by_file["policy.pdf"]["page_number"], 1)

        self.assertEqual(sources_by_file["audit.txt"]["location"], "Line 1")
        self.assertEqual(sources_by_file["audit.txt"]["line_start"], 1)
        self.assertEqual(sources_by_file["audit.txt"]["line_end"], 1)
        self.assertNotIn("page_number", sources_by_file["audit.txt"])

    # =========================================================================
    # 5. API Upload Validation & Multi-Format Endpoints
    # =========================================================================
    def test_api_upload_rejections_and_success(self):
        """
        Test API validation guards directly at the route-function level:
        extension whitelist, magic bytes, NUL bytes, duplicate rejection,
        document listing, and document deletion.

        Note: This verifies route-function business logic directly (using Starlette UploadFile);
        it does NOT establish complete HTTP/ASGI integration coverage due to AnyIO BlockingPortal
        deadlocks in Starlette TestClient on Windows with Python 3.14.
        """
        test_rag = RAGService(vector_store=self.vector_store)

        with patch("app.api.routes.get_documents_dir", return_value=self.docs_dir), \
             patch("app.api.routes.get_document_registry_path", return_value=self.registry_path), \
             patch("app.api.routes.vector_store", self.vector_store), \
             patch("app.api.routes.rag_service", test_rag), \
             patch("app.api.routes.ingestion_service", self.ingestion_service):

            # 1. Reject unsupported extension
            with self.assertRaises(HTTPException) as ctx:
                upload_document(
                    file=UploadFile(filename="malware.exe", file=io.BytesIO(b"binary content"))
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("Unsupported file type", ctx.exception.detail)

            # 2. Reject fake PDF (missing %PDF-)
            with self.assertRaises(HTTPException) as ctx:
                upload_document(
                    file=UploadFile(filename="fake.pdf", file=io.BytesIO(b"NOT_A_PDF_CONTENT"))
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("missing %PDF- signature", ctx.exception.detail)

            # 3. Reject fake DOCX (missing PK\x03\x04)
            with self.assertRaises(HTTPException) as ctx:
                upload_document(
                    file=UploadFile(filename="fake.docx", file=io.BytesIO(b"NOT_A_ZIP_CONTENT"))
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("missing PK", ctx.exception.detail)

            # 4. Reject TXT with NUL byte
            with self.assertRaises(HTTPException) as ctx:
                upload_document(
                    file=UploadFile(filename="binary.txt", file=io.BytesIO(b"Hello\x00World"))
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("contains binary NUL bytes", ctx.exception.detail)

            # 5. Reject empty file
            with self.assertRaises(HTTPException) as ctx:
                upload_document(
                    file=UploadFile(filename="empty.txt", file=io.BytesIO(b""))
                )
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn("empty", ctx.exception.detail)

            # 6. Successful upload of valid TXT
            valid_txt = "Valid enterprise notes on cloud deployment infrastructure.\n"
            data = upload_document(
                file=UploadFile(filename="cloud_notes.txt", file=io.BytesIO(valid_txt.encode("utf-8")))
            )
            self.assertEqual(data["status"], "success")
            self.assertEqual(data["doc_type"], "txt")
            self.assertEqual(data["filename"], "cloud_notes.txt")
            self.assertGreater(data["chunks_created"], 0)

            # 7. Duplicate upload rejected with 409
            with self.assertRaises(HTTPException) as ctx:
                upload_document(
                    file=UploadFile(filename="cloud_notes_copy.txt", file=io.BytesIO(valid_txt.encode("utf-8")))
                )
            self.assertEqual(ctx.exception.status_code, 409)
            self.assertIn("already exists", ctx.exception.detail["message"])

            # 8. GET /documents includes doc_type
            list_res = list_documents()
            docs = list_res["documents"]
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["filename"], "cloud_notes.txt")
            self.assertEqual(docs[0]["doc_type"], "txt")

            # 9. DELETE /documents removes the file
            del_res = delete_document(filename="cloud_notes.txt")
            self.assertEqual(del_res["filename"], "cloud_notes.txt")
            self.assertEqual(list_documents()["total"], 0)


if __name__ == "__main__":
    unittest.main()
