import logging
from pathlib import Path
from typing import Optional

import pymupdf

from app.ingestion.loaders.base import BaseDocumentLoader, DocumentUnit, compute_sha256
from app.ingestion.ocr_service import TesseractOCR
from app.ingestion.pdf_loader import MIN_TEXT_LENGTH


logger = logging.getLogger(__name__)

# Threshold of non-whitespace characters on a page below which OCR is triggered
PAGE_TEXT_THRESHOLD = 20


class PDFLoader(BaseDocumentLoader):
    """
    Page-aware PDF document loader supporting native-text, scanned, and mixed PDFs.

    Features:
      - Page-level extraction: attempts native text extraction first.
      - Scanned page fallback: triggers local Tesseract OCR only on pages with insufficient native text.
      - Preserves physical page numbering (1-indexed) and document reading order.
      - Enforces lazy OCR initialization (native PDFs never invoke Tesseract).
      - Attaches extraction metadata: extraction_method, is_ocr, and ocr_confidence.
    """

    def __init__(
        self,
        ocr_service: Optional[TesseractOCR] = None,
        page_text_threshold: int = PAGE_TEXT_THRESHOLD,
        min_text_length: int = MIN_TEXT_LENGTH,
    ):
        self._ocr_service = ocr_service
        self.page_text_threshold = page_text_threshold
        self.min_text_length = min_text_length

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        return (".pdf",)

    @property
    def ocr_service(self) -> TesseractOCR:
        if self._ocr_service is None:
            self._ocr_service = TesseractOCR()
        return self._ocr_service

    def load(self, file_path: str | Path) -> list[DocumentUnit]:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        if path.suffix.lower() != ".pdf":
            raise ValueError(f"The provided file is not a PDF: {path.name}")

        document_hash = compute_sha256(path)

        try:
            with path.open("rb") as f:
                pdf_bytes = f.read()
            if not pdf_bytes:
                raise ValueError("Uploaded PDF file is empty.")
            document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"Failed to parse PDF document: {error}") from error

        units: list[DocumentUnit] = []
        total_text_length = 0

        try:
            for page_number, page in enumerate(document, start=1):
                native_text = page.get_text("text").strip()

                if len(native_text) >= self.page_text_threshold:
                    # Native extraction is sufficient; do not run OCR on this page
                    text = native_text
                    extraction_method = "native_text"
                    is_ocr = False
                    ocr_confidence = None
                else:
                    # Page has insufficient extractable text; invoke Tesseract OCR
                    logger.info(
                        "PDF '%s' page %d has insufficient native text (%d chars); triggering local OCR",
                        path.name,
                        page_number,
                        len(native_text),
                    )
                    ocr_text, ocr_conf = self.ocr_service.extract_page_text(page)
                    text = ocr_text.strip()
                    extraction_method = "ocr"
                    is_ocr = True
                    ocr_confidence = ocr_conf

                total_text_length += len(text)
                units.append(
                    {
                        "source": path.name,
                        "text": text,
                        "location": f"Page {page_number}",
                        "doc_type": "pdf",
                        "unit_index": page_number,
                        "document_hash": document_hash,
                        "page_number": page_number,
                        "extraction_method": extraction_method,
                        "is_ocr": is_ocr,
                        "ocr_confidence": ocr_confidence,
                    }
                )
        except Exception as error:
            if isinstance(error, ValueError):
                raise
            from app.ingestion.ocr_service import OCRError
            if isinstance(error, OCRError):
                raise
            raise ValueError(f"Failed to extract text from PDF document: {error}") from error
        finally:
            document.close()

        # Detect completely empty PDFs (scanned or native with no meaningful text even after OCR)
        if total_text_length < self.min_text_length:
            raise ValueError(
                "The PDF contains little or no extractable text. "
                "It may be a scanned or image-only PDF. OCR is required."
            )

        return units
