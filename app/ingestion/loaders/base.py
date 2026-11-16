import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, NotRequired, TypedDict


class DocumentUnit(TypedDict):
    """
    Normalized document extraction unit contract.
    Represents an extracted structural slice (page, paragraph, table row, or line window).
    """

    # Required core fields
    source: str
    text: str
    location: str
    doc_type: Literal["pdf", "docx", "txt"]
    unit_index: int
    document_hash: str

    # Optional format-specific and extraction metadata fields
    page_number: NotRequired[int]
    section: NotRequired[str]
    element_type: NotRequired[str]
    table_index: NotRequired[int]
    row_index: NotRequired[int]
    line_start: NotRequired[int]
    line_end: NotRequired[int]
    extraction_method: NotRequired[Literal["native_text", "ocr"]]
    is_ocr: NotRequired[bool]
    ocr_confidence: NotRequired[float | None]


def compute_sha256(file_path: Path) -> str:
    """
    Calculate the SHA-256 hash of original file bytes before parsing,
    decoding, normalization, or text extraction.
    """
    sha256 = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()


class BaseDocumentLoader(ABC):
    """
    Abstract base class for format-specific document loaders.
    """

    @property
    @abstractmethod
    def supported_extensions(self) -> tuple[str, ...]:
        """Tuple of supported lowercase file extensions (e.g., ('.pdf',))."""
        pass

    @abstractmethod
    def load(self, file_path: str | Path) -> list[DocumentUnit]:
        """
        Extract text and metadata from the document into a list of DocumentUnits.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is invalid, corrupt, or unsupported.
        """
        pass
