import logging
from pathlib import Path

from app.ingestion.pdf_loader import extract_text_from_pdf
from app.processing.chunker import chunk_documents
from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore


logger = logging.getLogger(__name__)


class DocumentIngestionService:
    """
    Handles the complete document ingestion pipeline:

    PDF
      ↓
    Text extraction
      ↓
    Chunking
      ↓
    Embeddings
      ↓
    Vector database
    """

    def __init__(self, vector_store: ChromaVectorStore | None = None):

        self.embedder = Embedder()
        self.vector_store = (
            vector_store
            if vector_store is not None
            else ChromaVectorStore()
        )

    def ingest_pdf(self, pdf_path: str) -> dict:

        path = Path(pdf_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {pdf_path}"
            )

        if path.suffix.lower() != ".pdf":
            raise ValueError(
                "Only PDF documents are supported."
            )

        logger.info(
            "Starting document ingestion | file=%s",
            path.name,
        )

        # 1. Extract text
        pages = extract_text_from_pdf(
            str(path)
        )

        logger.info(
            "Text extraction completed | pages=%d",
            len(pages),
        )

        if not pages:
            raise ValueError(
                "No pages could be extracted from the PDF."
            )

        # 2. Add source metadata
        for page in pages:
            page["source"] = path.name

        # 3. Create chunks
        chunks = chunk_documents(pages)

        logger.info(
            "Chunking completed | chunks=%d",
            len(chunks),
        )

        if not chunks:
            raise ValueError(
                "No text could be extracted from the PDF. "
                "The document may be scanned or image-only."
            )

        # 4. Generate embeddings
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

        # 5. Store in ChromaDB
        logger.info(
            "Storing document in vector database"
        )

        self.vector_store.add_documents(
            chunks=chunks,
            embeddings=embeddings,
        )

        logger.info(
            "Document ingestion completed | file=%s",
            path.name,
        )

        return {
            "filename": path.name,
            "pages_processed": len(pages),
            "chunks_created": len(chunks),
            "status": "success",
        }