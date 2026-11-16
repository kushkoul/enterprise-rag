from pathlib import Path

from app.ingestion.loaders.base import BaseDocumentLoader
from app.ingestion.loaders.docx_loader import DocxLoader
from app.ingestion.loaders.pdf_loader import PDFLoader
from app.ingestion.loaders.txt_loader import TextLoader

_LOADER_REGISTRY: dict[str, type[BaseDocumentLoader]] = {
    ".pdf": PDFLoader,
    ".docx": DocxLoader,
    ".txt": TextLoader,
}


def get_loader(file_path: str | Path) -> BaseDocumentLoader:
    """
    Factory function returning the appropriate BaseDocumentLoader for a given file.

    Raises:
        ValueError: If file extension is unsupported or missing.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if not ext:
        raise ValueError(
            f"File '{path.name}' has no file extension. "
            f"Supported formats: {', '.join(_LOADER_REGISTRY.keys())}"
        )

    loader_cls = _LOADER_REGISTRY.get(ext)
    if not loader_cls:
        supported = ", ".join(sorted(_LOADER_REGISTRY.keys()))
        raise ValueError(
            f"Unsupported file format '{ext}' for file '{path.name}'. "
            f"Supported formats: {supported}"
        )

    return loader_cls()


def get_supported_extensions() -> tuple[str, ...]:
    """Return tuple of all registered lowercase file extensions."""
    return tuple(sorted(_LOADER_REGISTRY.keys()))
