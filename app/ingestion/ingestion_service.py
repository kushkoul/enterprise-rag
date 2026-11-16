import logging
from pathlib import Path

from app.ingestion.loaders.factory import get_loader
from app.processing.chunker import chunk_documents
from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore


logger = logging.getLogger(__name__)


class DocumentIngestionService:
    """
    Handles the complete document ingestion pipeline across supported formats (PDF, DOCX, TXT):

    File (PDF / DOCX / TXT)
      ↓
    Document Loader (Factory)
      ↓
    Chunking
      ↓
    Embeddings
      ↓
    Vector database (ChromaDB)
    """

    def __init__(self, vector_store: ChromaVectorStore | None = None):

        self.embedder = Embedder()
        self.vector_store = (
            vector_store
            if vector_store is not None
            else ChromaVectorStore()
        )

    def ingest_document(
        self,
        file_path: str,
        document_id: str | None = None,
        version_id: str | None = None,
        version_number: int = 1,
        is_current: bool = True,
        status: str = "active",
        original_filename: str | None = None,
        tenant_id: str = "default",
        owner_id: str = "system",
        is_tenant_wide: bool = True,
    ) -> dict:
        """
        Ingest a document of any supported format (PDF, DOCX, TXT) into the vector store.
        Supports document identity, version lifecycle tracking, tenant isolation, and metadata propagation.
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {file_path}"
            )

        loader = get_loader(str(path))
        ext = path.suffix.lower().lstrip(".")
        doc_type = ext if ext in ("pdf", "docx", "txt") else "pdf"

        source_name = original_filename or path.name

        logger.info(
            "Starting document ingestion | file=%s | type=%s | version=%d | tenant=%s",
            source_name,
            doc_type,
            version_number,
            tenant_id,
        )

        units = loader.load(str(path))

        logger.info(
            "Content extraction completed | units=%d | type=%s",
            len(units),
            doc_type,
        )

        if not units:
            raise ValueError(
                f"No content could be extracted from {source_name}."
            )

        # Ensure source filename, versioning, and tenant metadata are attached to all units
        for unit in units:
            unit["source"] = source_name
            if document_id is not None:
                unit["document_id"] = document_id
            if version_id is not None:
                unit["version_id"] = version_id
            unit["version_number"] = version_number
            unit["is_current"] = is_current
            unit["status"] = status
            unit["tenant_id"] = tenant_id
            unit["owner_id"] = owner_id
            unit["is_tenant_wide"] = is_tenant_wide

        chunks = chunk_documents(units)

        logger.info(
            "Chunking completed | chunks=%d",
            len(chunks),
        )

        if not chunks:
            raise ValueError(
                f"No text could be extracted from {source_name}. "
                "The document may be scanned, image-only, or contain only unsupported elements."
            )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        logger.info(
            "Generating embeddings | chunks=%d",
            len(texts),
        )

        embeddings = self.embedder.embed_documents(
            texts
        )

        logger.info(
            "Storing document in vector database"
        )

        self.vector_store.add_documents(
            chunks=chunks,
            embeddings=embeddings,
        )

        logger.info(
            "Document ingestion completed | file=%s",
            source_name,
        )

        pages_count = len(units) if doc_type == "pdf" else None
        chunk_ids = [c["chunk_id"] for c in chunks]

        return {
            "filename": source_name,
            "doc_type": doc_type,
            "pages_processed": pages_count,
            "units_processed": len(units),
            "chunks_created": len(chunks),
            "chunk_ids": chunk_ids,
            "document_id": document_id,
            "version_id": version_id,
            "version_number": version_number,
            "status": "success",
        }

    def ingest_pdf(self, pdf_path: str) -> dict:
        """
        Backward-compatible wrapper for PDF ingestion.
        """
        path = Path(pdf_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {pdf_path}"
            )

        if path.suffix.lower() != ".pdf":
            raise ValueError(
                "Only PDF documents are supported."
            )

        return self.ingest_document(str(path))
