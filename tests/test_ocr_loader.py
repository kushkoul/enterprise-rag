import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
from PIL import Image, ImageDraw

from app.ingestion.loaders import PDFLoader, get_loader
from app.ingestion.ocr_service import (
    OCRError,
    OCRPageError,
    TesseractNotFoundError,
    TesseractOCR,
    is_tesseract_available,
)
from app.ingestion.ingestion_service import DocumentIngestionService
from app.processing.chunker import chunk_documents
from app.vectorstore.chroma_store import ChromaVectorStore


def create_scanned_page_pdf(file_path: Path, pages_text: list[str]) -> None:
    """Creates a synthetic scanned PDF where text is rasterized into page images."""
    doc = pymupdf.open()
    for text in pages_text:
        img = Image.new("RGB", (800, 300), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((30, 40), text, fill=(0, 0, 0))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        page = doc.new_page(width=800, height=300)
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(str(file_path))
    doc.close()


def create_mixed_pdf(file_path: Path, pages_spec: list[tuple[str, str]]) -> None:
    """
    Creates a mixed PDF based on a spec list of (type, text):
      - type="native": native vector text
      - type="scanned": rasterized image text
    """
    doc = pymupdf.open()
    for p_type, text in pages_spec:
        if p_type == "native":
            page = doc.new_page(width=800, height=300)
            page.insert_text((50, 72), text)
        else:
            img = Image.new("RGB", (800, 300), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.text((30, 40), text, fill=(0, 0, 0))

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)

            page = doc.new_page(width=800, height=300)
            page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(str(file_path))
    doc.close()


class TestOCRLoader(unittest.TestCase):
    """Focused B1.3 test suite covering local OCR, mixed PDFs, metadata, and regression."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.temp_path = Path(self.temp_dir.name)

        # Mock OCR Service for deterministic testing
        self.mock_ocr = MagicMock(spec=TesseractOCR)
        self.mock_ocr.language = "eng"
        self.mock_ocr.dpi = 200

    def tearDown(self):
        import gc
        gc.collect()
        self.temp_dir.cleanup()

    def test_native_text_pdf_regression_preserves_native_metadata(self):
        """1. Existing native-text PDF regression: OCR is never initialized or called."""
        pdf_path = self.temp_path / "native_sample.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((50, 72), "Standard Operating Procedure: Enterprise Infrastructure Security Policy.")
        doc.save(str(pdf_path))
        doc.close()

        loader = PDFLoader(ocr_service=self.mock_ocr)
        units = loader.load(pdf_path)

        self.assertEqual(len(units), 1)
        self.assertEqual(units[0]["extraction_method"], "native_text")
        self.assertFalse(units[0]["is_ocr"])
        self.assertIsNone(units[0]["ocr_confidence"])
        self.assertEqual(units[0]["page_number"], 1)
        self.assertEqual(units[0]["location"], "Page 1")

        # Verify mock OCR service was never called
        self.mock_ocr.extract_page_text.assert_not_called()

    def test_fully_scanned_pdf_extraction(self):
        """2. Fully scanned PDF extraction: OCR is invoked for every page."""
        pdf_path = self.temp_path / "scanned_doc.pdf"
        pages_content = [
            "Invoice #9901: Total Amount Due is $45,000 for server hardware.",
            "Payment Terms: Net 30 days payable to Global Tech Logistics.",
        ]
        create_scanned_page_pdf(pdf_path, pages_content)

        # Mock returns respective text and confidence
        self.mock_ocr.extract_page_text.side_effect = [
            (pages_content[0], 0.95),
            (pages_content[1], 0.91),
        ]

        loader = PDFLoader(ocr_service=self.mock_ocr)
        units = loader.load(pdf_path)

        self.assertEqual(len(units), 2)
        self.assertEqual(self.mock_ocr.extract_page_text.call_count, 2)

        # Page 1
        self.assertEqual(units[0]["extraction_method"], "ocr")
        self.assertTrue(units[0]["is_ocr"])
        self.assertEqual(units[0]["ocr_confidence"], 0.95)
        self.assertEqual(units[0]["page_number"], 1)
        self.assertEqual(units[0]["location"], "Page 1")
        self.assertIn("Invoice #9901", units[0]["text"])

        # Page 2
        self.assertEqual(units[1]["extraction_method"], "ocr")
        self.assertTrue(units[1]["is_ocr"])
        self.assertEqual(units[1]["ocr_confidence"], 0.91)
        self.assertEqual(units[1]["page_number"], 2)
        self.assertEqual(units[1]["location"], "Page 2")
        self.assertIn("Payment Terms", units[1]["text"])

    def test_mixed_pdf_with_native_and_scanned_pages(self):
        """3. Mixed PDF with native and scanned pages: processes each page appropriately."""
        pdf_path = self.temp_path / "mixed_doc.pdf"
        spec = [
            ("native", "Page 1: Executive Summary - Cloud Infrastructure Architecture."),
            ("scanned", "Page 2 (Scanned Diagram Note): Database failover cluster operates across zones A and B."),
            ("native", "Page 3: Conclusion and Operational Checklist for 2026."),
        ]
        create_mixed_pdf(pdf_path, spec)

        # OCR should only be invoked for Page 2
        self.mock_ocr.extract_page_text.return_value = (
            "Page 2 (Scanned Diagram Note): Database failover cluster operates across zones A and B.",
            0.88,
        )

        loader = PDFLoader(ocr_service=self.mock_ocr)
        units = loader.load(pdf_path)

        self.assertEqual(len(units), 3)
        self.assertEqual(self.mock_ocr.extract_page_text.call_count, 1)

        # Page 1: Native
        self.assertEqual(units[0]["page_number"], 1)
        self.assertEqual(units[0]["extraction_method"], "native_text")
        self.assertFalse(units[0]["is_ocr"])
        self.assertIsNone(units[0]["ocr_confidence"])
        self.assertIn("Executive Summary", units[0]["text"])

        # Page 2: OCR
        self.assertEqual(units[1]["page_number"], 2)
        self.assertEqual(units[1]["extraction_method"], "ocr")
        self.assertTrue(units[1]["is_ocr"])
        self.assertEqual(units[1]["ocr_confidence"], 0.88)
        self.assertIn("failover cluster", units[1]["text"])

        # Page 3: Native
        self.assertEqual(units[2]["page_number"], 3)
        self.assertEqual(units[2]["extraction_method"], "native_text")
        self.assertFalse(units[2]["is_ocr"])
        self.assertIsNone(units[2]["ocr_confidence"])
        self.assertIn("Operational Checklist", units[2]["text"])

    def test_correct_original_page_numbering_and_reading_order(self):
        """4. Correct original page numbering and sequential reading order across 5 pages."""
        pdf_path = self.temp_path / "order_doc.pdf"
        spec = [
            ("native", "Section 101: Initial setup."),
            ("scanned", "Section 102: Hardware scan."),
            ("scanned", "Section 103: Optical scan."),
            ("native", "Section 104: Network config."),
            ("native", "Section 105: Final verification."),
        ]
        create_mixed_pdf(pdf_path, spec)

        self.mock_ocr.extract_page_text.side_effect = [
            ("Section 102: Hardware scan.", 0.85),
            ("Section 103: Optical scan.", 0.89),
        ]

        loader = PDFLoader(ocr_service=self.mock_ocr)
        units = loader.load(pdf_path)

        self.assertEqual(len(units), 5)
        for expected_num, unit in enumerate(units, start=1):
            self.assertEqual(unit["page_number"], expected_num)
            self.assertEqual(unit["unit_index"], expected_num)
            self.assertEqual(unit["location"], f"Page {expected_num}")
            self.assertIn(f"Section 10{expected_num}", unit["text"])

    def test_duplicate_prevention_no_overlapping_chunks(self):
        """6. Duplicate prevention: Ensures each page is processed once without duplicate chunks."""
        pdf_path = self.temp_path / "nodup.pdf"
        spec = [
            ("native", "Unique Native Text Content Alpha 12345."),
            ("scanned", "Unique Scanned Text Content Beta 67890."),
        ]
        create_mixed_pdf(pdf_path, spec)
        self.mock_ocr.extract_page_text.return_value = ("Unique Scanned Text Content Beta 67890.", 0.90)

        loader = PDFLoader(ocr_service=self.mock_ocr)
        units = loader.load(pdf_path)
        chunks = chunk_documents(units, chunk_size=800, chunk_overlap=120)

        self.assertEqual(len(chunks), 2)
        chunk_texts = [c["text"] for c in chunks]
        self.assertEqual(len(chunk_texts), len(set(chunk_texts)))
        self.assertEqual(chunks[0]["chunk_id"], "nodup_page_1_chunk_1")
        self.assertEqual(chunks[1]["chunk_id"], "nodup_page_2_chunk_1")

    def test_missing_tesseract_executable_raises_actionable_error(self):
        """7. Missing Tesseract executable raises clear TesseractNotFoundError with guidance."""
        pdf_path = self.temp_path / "scanned_needs_ocr.pdf"
        create_scanned_page_pdf(pdf_path, ["Scanned content that cannot be read natively."])

        # Create OCR service pointing to non-existent executable
        bad_ocr = TesseractOCR(tesseract_cmd="C:/non_existent_path/tesseract.exe")
        loader = PDFLoader(ocr_service=bad_ocr)

        with self.assertRaises(TesseractNotFoundError) as ctx:
            loader.load(pdf_path)

        err_msg = str(ctx.exception)
        self.assertIn("Tesseract", err_msg)
        self.assertIn("TESSERACT_CMD", err_msg)

    def test_ocr_failure_and_empty_output_handling(self):
        """8. OCR failure and empty output handling: Raises ValueError if total text < MIN_TEXT_LENGTH."""
        pdf_path = self.temp_path / "blank_scanned.pdf"
        create_scanned_page_pdf(pdf_path, [""])  # Blank image

        # OCR returns empty string
        self.mock_ocr.extract_page_text.return_value = ("", None)
        loader = PDFLoader(ocr_service=self.mock_ocr)

        with self.assertRaises(ValueError) as ctx:
            loader.load(pdf_path)

        self.assertIn("little or no extractable text", str(ctx.exception).lower())

        # Also test OCRPageError propagation
        self.mock_ocr.extract_page_text.side_effect = OCRPageError("Corrupted raster stream")
        with self.assertRaises(OCRError):
            loader.load(pdf_path)

    def test_downstream_chunking_and_chroma_metadata_persistence(self):
        """5 & 9. Downstream chunking and ingestion into isolated Chroma vector store."""
        pdf_path = self.temp_path / "policy_mixed.pdf"
        spec = [
            ("native", "Health insurance covers outpatient consultations up to $2,000 annually."),
            ("scanned", "Dental coverage covers preventive care and routine checkups up to $1,500 annually."),
        ]
        create_mixed_pdf(pdf_path, spec)
        self.mock_ocr.extract_page_text.return_value = (
            "Dental coverage covers preventive care and routine checkups up to $1,500 annually.",
            0.92,
        )

        loader = PDFLoader(ocr_service=self.mock_ocr)
        units = loader.load(pdf_path)
        chunks = chunk_documents(units)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["extraction_method"], "native_text")
        self.assertFalse(chunks[0]["is_ocr"])
        self.assertEqual(chunks[1]["extraction_method"], "ocr")
        self.assertTrue(chunks[1]["is_ocr"])
        self.assertEqual(chunks[1]["ocr_confidence"], 0.92)

        # Ingest into isolated Chroma store
        chroma_dir = self.temp_path / "eval_chroma"
        store = ChromaVectorStore(persist_directory=chroma_dir, collection_name="test_ocr_col")

        # Fake embedding vectors (length 384)
        dummy_embeddings = [[0.01 * i for i in range(384)], [0.02 * i for i in range(384)]]
        store.add_documents(chunks=chunks, embeddings=dummy_embeddings)

        # Retrieve and inspect metadata in ChromaDB
        col_data = store.collection.get(ids=[chunks[0]["chunk_id"], chunks[1]["chunk_id"]])
        meta_by_id = {m_id: meta for m_id, meta in zip(col_data["ids"], col_data["metadatas"])}

        # Validate Page 1 metadata
        p1_meta = meta_by_id[chunks[0]["chunk_id"]]
        self.assertEqual(p1_meta["extraction_method"], "native_text")
        self.assertEqual(p1_meta["is_ocr"], False)
        self.assertEqual(p1_meta["page_number"], 1)

        # Validate Page 2 metadata
        p2_meta = meta_by_id[chunks[1]["chunk_id"]]
        self.assertEqual(p2_meta["extraction_method"], "ocr")
        self.assertEqual(p2_meta["is_ocr"], True)
        self.assertEqual(p2_meta["ocr_confidence"], 0.92)
        self.assertEqual(p2_meta["page_number"], 2)

    def test_docx_and_txt_ingestion_regression(self):
        """10. Existing DOCX and TXT ingestion regression remains 100% intact."""
        # DOCX test
        docx_path = self.temp_path / "sample.docx"
        from tests.test_document_loaders import create_minimal_docx_bytes
        docx_bytes = create_minimal_docx_bytes("<w:p><w:r><w:t>Enterprise DOCX content for B1.3 regression.</w:t></w:r></w:p>")
        docx_path.write_bytes(docx_bytes)

        docx_loader = get_loader(docx_path)
        d_units = docx_loader.load(docx_path)
        self.assertEqual(len(d_units), 1)
        self.assertIn("Enterprise DOCX content", d_units[0]["text"])

        # TXT test
        txt_path = self.temp_path / "sample.txt"
        txt_path.write_text("Enterprise TXT content for B1.3 regression.\nSecond line of audit log.", encoding="utf-8")

        txt_loader = get_loader(txt_path)
        t_units = txt_loader.load(txt_path)
        self.assertEqual(len(t_units), 1)
        self.assertIn("Enterprise TXT content", t_units[0]["text"])

    @unittest.skipUnless(is_tesseract_available(), "Tesseract OCR executable not installed on this host")
    def test_real_tesseract_integration_when_available(self):
        """Live Tesseract integration test executed only when tesseract is installed."""
        pdf_path = self.temp_path / "real_scanned.pdf"
        create_scanned_page_pdf(pdf_path, ["Testing Live Tesseract OCR Execution."])

        # Use real TesseractOCR instance
        real_loader = PDFLoader()
        units = real_loader.load(pdf_path)
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0]["extraction_method"], "ocr")
        self.assertTrue(units[0]["is_ocr"])
        self.assertIn("Tesseract", units[0]["text"])
