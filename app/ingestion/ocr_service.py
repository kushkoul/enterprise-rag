import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import pymupdf
from PIL import Image
import pytesseract

from app.config import get_ocr_dpi, get_ocr_language, get_tesseract_cmd


logger = logging.getLogger(__name__)

# Maximum pixel dimension to rasterize in memory to prevent OOM on abnormal PDFs
MAX_RENDER_PIXEL_DIM = 4000


class OCRError(ValueError):
    """Base exception for OCR extraction and pipeline failures."""
    pass


class TesseractNotFoundError(OCRError):
    """Raised when the Tesseract OCR executable is required but not installed or found."""
    pass


class OCRPageError(OCRError):
    """Raised when page rasterization or OCR text extraction fails on a specific page."""
    pass


def resolve_tesseract_cmd(tesseract_cmd: Optional[str] = None) -> Optional[str]:
    """
    Resolves the Tesseract binary path in order:
    1. Explicit function argument
    2. TESSERACT_CMD environment variable / app.config
    3. pytesseract.pytesseract.tesseract_cmd if set to a valid existing file
    4. System PATH via shutil.which("tesseract")
    """
    if tesseract_cmd and Path(tesseract_cmd).is_file():
        return str(Path(tesseract_cmd).resolve())

    cfg_cmd = get_tesseract_cmd()
    if cfg_cmd and Path(cfg_cmd).is_file():
        return str(Path(cfg_cmd).resolve())

    # Check pytesseract default if already configured
    pyt_cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
    if pyt_cmd and pyt_cmd != "tesseract" and Path(pyt_cmd).is_file():
        return str(Path(pyt_cmd).resolve())

    # Fallback to system PATH
    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return str(Path(which_cmd).resolve())

    return None


def is_tesseract_available(tesseract_cmd: Optional[str] = None) -> bool:
    """
    Checks if a working Tesseract OCR executable is available by running --version.
    Returns True if execution succeeds with exit code 0; False otherwise.
    """
    resolved = resolve_tesseract_cmd(tesseract_cmd)
    target = resolved or "tesseract"
    try:
        proc = subprocess.run(
            [target, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3.0,
            check=False,
        )
        return proc.returncode == 0
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError):
        return False


class TesseractOCR:
    """
    Local Tesseract OCR provider using PyMuPDF page rendering and pytesseract.
    Features:
      - Lazy verification (native text extraction never invokes Tesseract).
      - Configurable DPI and language.
      - Safe memory bounds for large page dimensions.
      - Extraction of word-level confidence scores.
    """

    def __init__(
        self,
        tesseract_cmd: Optional[str] = None,
        language: Optional[str] = None,
        dpi: Optional[int] = None,
    ):
        self._tesseract_cmd = tesseract_cmd
        self._language = language or get_ocr_language()
        self._dpi = dpi or get_ocr_dpi()
        self._configured = False

    @property
    def language(self) -> str:
        return self._language

    @property
    def dpi(self) -> int:
        return self._dpi

    def _ensure_tesseract_configured(self) -> str:
        """
        Validates Tesseract presence lazily when OCR is genuinely required.
        Configures pytesseract.pytesseract.tesseract_cmd.
        """
        resolved = resolve_tesseract_cmd(self._tesseract_cmd)
        if not resolved or not is_tesseract_available(resolved):
            raise TesseractNotFoundError(
                "The PDF contains little or no extractable text. "
                "It may be a scanned or image-only PDF. "
                "Tesseract OCR is required to extract text from scanned page(s), "
                "but the Tesseract executable was not found. "
                "Please install Tesseract OCR and configure TESSERACT_CMD in your environment "
                "or ensure 'tesseract' is accessible in your system PATH."
            )
        pytesseract.pytesseract.tesseract_cmd = resolved
        self._configured = True
        return resolved

    def extract_page_text(self, page: pymupdf.Page) -> Tuple[str, Optional[float]]:
        """
        Renders a PyMuPDF page to an image and extracts text and confidence via Tesseract.

        Returns:
            Tuple of (extracted_text, ocr_confidence) where confidence is in [0.0, 1.0] or None.
        """
        self._ensure_tesseract_configured()

        rect = page.rect
        width_pts = rect.width
        height_pts = rect.height

        # Calculate effective DPI to bound memory usage
        target_dpi = self._dpi
        max_dim_pts = max(width_pts, height_pts)
        if max_dim_pts > 0:
            projected_pixels = (max_dim_pts / 72.0) * target_dpi
            if projected_pixels > MAX_RENDER_PIXEL_DIM:
                target_dpi = max(72, int((MAX_RENDER_PIXEL_DIM * 72.0) / max_dim_pts))
                logger.warning(
                    "Page dimension (%.1f pts) exceeds memory threshold; adjusting DPI from %d to %d",
                    max_dim_pts,
                    self._dpi,
                    target_dpi,
                )

        pixmap = None
        pil_image = None
        try:
            # 1. Rasterize page incrementally
            pixmap = page.get_pixmap(dpi=target_dpi, alpha=False)
            pil_image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)

            # 2. Extract clean text string
            extracted_text = pytesseract.image_to_string(pil_image, lang=self._language).strip()

            # 3. Extract confidence data
            confidence = None
            try:
                data = pytesseract.image_to_data(
                    pil_image,
                    lang=self._language,
                    output_type=pytesseract.Output.DICT,
                )
                raw_confs = data.get("conf", [])
                valid_confs = [
                    float(c)
                    for c in raw_confs
                    if isinstance(c, (int, float, str)) and str(c).replace(".", "", 1).isdigit() and float(c) >= 0
                ]
                if valid_confs:
                    confidence = round((sum(valid_confs) / len(valid_confs)) / 100.0, 4)
            except Exception as conf_err:
                logger.debug("Could not compute OCR confidence: %s", conf_err)
                confidence = None

            return extracted_text, confidence

        except pytesseract.TesseractNotFoundError as exc:
            raise TesseractNotFoundError(
                "Tesseract executable disappeared or failed to run: please check your Tesseract installation."
            ) from exc
        except Exception as exc:
            if isinstance(exc, (TesseractNotFoundError, OCRPageError)):
                raise
            raise OCRPageError(f"OCR extraction failed on page: {exc}") from exc
        finally:
            # Free image memory immediately
            if pixmap is not None:
                del pixmap
            if pil_image is not None:
                del pil_image
