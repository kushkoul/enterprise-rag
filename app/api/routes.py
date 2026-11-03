from app.vectorstore.chroma_store import ChromaVectorStore
import hashlib
import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, File, UploadFile
from pydantic import BaseModel, Field

from app.rag_service import RAGService
from app.ingestion.ingestion_service import DocumentIngestionService


logger = logging.getLogger(__name__)

router = APIRouter()


# --------------------------------------------------
# Configuration
# --------------------------------------------------

UPLOAD_DIR = Path("data/documents")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DOCUMENT_REGISTRY = Path("data/document_registry.json")

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


# --------------------------------------------------
# Services
# --------------------------------------------------

rag_service = RAGService()

ingestion_service = DocumentIngestionService()
vector_store = ChromaVectorStore()


# --------------------------------------------------
# Document Registry Helpers
# --------------------------------------------------

def load_document_registry() -> dict:
    """
    Load previously processed document hashes.
    """

    if not DOCUMENT_REGISTRY.exists():
        return {}

    try:

        with DOCUMENT_REGISTRY.open(
            "r",
            encoding="utf-8",
        ) as file:

            return json.load(file)

    except (json.JSONDecodeError, OSError):

        logger.warning(
            "Could not read document registry. "
            "Starting with an empty registry."
        )

        return {}


def save_document_registry(
    registry: dict,
) -> None:
    """
    Save processed document hashes.
    """

    DOCUMENT_REGISTRY.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with DOCUMENT_REGISTRY.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            registry,
            file,
            indent=4,
        )


def calculate_file_hash(
    file_path: Path,
) -> str:
    """
    Calculate SHA-256 hash of a file.
    """

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:

        while chunk := file.read(1024 * 1024):

            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# Request Models
# --------------------------------------------------

class QueryRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Question to ask about the uploaded documents.",
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of document chunks to retrieve.",
    )


# --------------------------------------------------
# Query Endpoint
# --------------------------------------------------

@router.post("/query")
def query_documents(
    request: QueryRequest,
):

    logger.info(
        "Received query request | "
        "question_length=%d | top_k=%d",
        len(request.question),
        request.top_k,
    )

    try:

        result = rag_service.query(
            question=request.question,
            top_k=request.top_k,
        )

        logger.info(
            "Query completed successfully"
        )

        return result

    except ValueError as error:

        logger.warning(
            "Query rejected: %s",
            error,
        )

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except RuntimeError as error:

        logger.error(
            "RAG service error: %s",
            error,
        )

        raise HTTPException(
            status_code=503,
            detail=str(error),
        )

    except Exception:

        logger.exception(
            "Unexpected error while processing query"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred "
                "while processing the request."
            ),
        )

# --------------------------------------------------
# List Documents
# --------------------------------------------------

@router.get("/documents")
def list_documents():

    registry = load_document_registry()

    documents = []

    for document_hash, metadata in registry.items():

        documents.append(
            {
                "filename": metadata.get("filename"),
                "size": metadata.get("size"),
                "document_hash": document_hash,
                "status": "processed",
            }
        )

    return {
        "documents": documents,
        "total": len(documents),
    }
# --------------------------------------------------
# Delete Document
# --------------------------------------------------

@router.delete("/documents/{filename}")
def delete_document(
    filename: str,
):

    safe_filename = Path(filename).name

    if safe_filename != filename:

        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    registry = load_document_registry()

    # Find document hash
    document_hash = None

    for hash_value, metadata in registry.items():

        if metadata.get("filename") == safe_filename:

            document_hash = hash_value
            break

    if document_hash is None:

        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    try:

        # --------------------------------------------------
        # 1. Delete chunks from ChromaDB
        # --------------------------------------------------

        vector_store.delete_document(
            safe_filename
        )

        # --------------------------------------------------
        # 2. Delete PDF
        # --------------------------------------------------

        file_path = UPLOAD_DIR / safe_filename

        file_path.unlink(
            missing_ok=True
        )

        # --------------------------------------------------
        # 3. Remove from registry
        # --------------------------------------------------

        del registry[document_hash]

        save_document_registry(
            registry
        )

        # --------------------------------------------------
        # 4. Refresh BM25 index with fallback eviction
        # --------------------------------------------------

        try:
            rag_service.refresh_retriever()
        except Exception as refresh_error:
            logger.error(
                "Document deleted from storage, but full BM25 refresh failed. Attempting in-memory eviction | "
                "filename=%s | error=%s",
                safe_filename,
                refresh_error,
            )
            try:
                rag_service.evict_document(safe_filename)
            except Exception as evict_error:
                logger.error(
                    "BM25 in-memory eviction failed; invalidating BM25 index to prevent stale retrieval | "
                    "filename=%s | error=%s",
                    safe_filename,
                    evict_error,
                )
                rag_service.invalidate_retriever()

        logger.info(
            "Document deleted successfully | "
            "filename=%s",
            safe_filename,
        )

        return {
            "message": "Document deleted successfully.",
            "filename": safe_filename,
        }

    except Exception:

        logger.exception(
            "Failed to delete document | "
            "filename=%s",
            safe_filename,
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to delete document.",
        )
# --------------------------------------------------
# Document Upload Endpoint
# --------------------------------------------------

@router.post("/documents/upload")
def upload_document(
    file: UploadFile = File(...),
):

    logger.info(
        "Document upload request received | filename=%s",
        file.filename,
    )

    # --------------------------------------------------
    # 1. Validate filename
    # --------------------------------------------------

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    # --------------------------------------------------
    # 2. Validate file type
    # --------------------------------------------------

    if Path(file.filename).suffix.lower() != ".pdf":

        logger.warning(
            "Upload rejected: unsupported file type | "
            "filename=%s",
            file.filename,
        )

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    # --------------------------------------------------
    # 3. Prevent unsafe filenames
    # --------------------------------------------------

    safe_filename = Path(file.filename).name

    file_path = UPLOAD_DIR / safe_filename

    try:

        # --------------------------------------------------
        # 4. Save uploaded file with size protection
        # --------------------------------------------------

        total_size = 0

        with file_path.open("wb") as buffer:

            while chunk := file.file.read(
                1024 * 1024
            ):

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:

                    file_path.unlink(
                        missing_ok=True
                    )

                    logger.warning(
                        "Upload rejected: file too large | "
                        "filename=%s | size=%d",
                        safe_filename,
                        total_size,
                    )

                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "File size exceeds "
                            "the 10 MB limit."
                        ),
                    )

                buffer.write(chunk)

        logger.info(
            "Document saved | "
            "filename=%s | size=%d bytes",
            safe_filename,
            total_size,
        )

        # --------------------------------------------------
        # 5. Calculate document hash
        # --------------------------------------------------

        document_hash = calculate_file_hash(
            file_path
        )

        logger.info(
            "Document hash calculated | "
            "filename=%s | hash=%s",
            safe_filename,
            document_hash,
        )

        # --------------------------------------------------
        # 6. Check for duplicate document
        # --------------------------------------------------

        registry = load_document_registry()

        if document_hash in registry:

            existing_document = registry[
                document_hash
            ]

            logger.warning(
                "Duplicate document rejected | "
                "filename=%s | original=%s",
                safe_filename,
                existing_document.get(
                    "filename",
                    "unknown",
                ),
            )

            file_path.unlink(
                missing_ok=True
            )

            raise HTTPException(
                status_code=409,
                detail={
                    "message": "Document already exists.",
                    "existing_filename": existing_document.get(
                        "filename"
                    ),
                },
            )

        # --------------------------------------------------
        # 7. Ingest document
        # --------------------------------------------------

        ingested = False
        try:
            result = ingestion_service.ingest_pdf(
                str(file_path)
            )
            ingested = True

            # Refresh BM25 index to make newly ingested chunks immediately searchable
            rag_service.refresh_retriever()

            # --------------------------------------------------
            # 8. Register successfully processed document
            # --------------------------------------------------

            registry[document_hash] = {
                "filename": safe_filename,
                "size": total_size,
            }

            save_document_registry(
                registry
            )

            logger.info(
                "Document upload and ingestion successful | "
                "filename=%s",
                safe_filename,
            )

            return result

        except Exception as error:
            # If ingestion occurred but subsequent refresh or registration failed,
            # roll back ChromaDB chunks to keep storage, registry, and BM25 consistent.
            if ingested:
                logger.warning(
                    "Rolling back ChromaDB chunks for failed ingestion | filename=%s",
                    safe_filename,
                )
                try:
                    vector_store.delete_document(safe_filename)
                    try:
                        rag_service.refresh_retriever()
                    except Exception as refresh_err:
                        logger.warning(
                            "Refresh failed during upload rollback. Evicting document | error=%s",
                            refresh_err,
                        )
                        rag_service.evict_document(safe_filename)
                except Exception as rollback_error:
                    logger.error(
                        "Rollback failed; invalidating retriever to prevent stale retrieval | filename=%s | error=%s",
                        safe_filename,
                        rollback_error,
                    )
                    try:
                        rag_service.invalidate_retriever()
                    except Exception as inv_err:
                        logger.error("Failed to invalidate retriever: %s", inv_err)
            raise

    # --------------------------------------------------
    # Preserve HTTP exceptions
    # --------------------------------------------------

    except HTTPException:

        raise

    # --------------------------------------------------
    # Handle validation errors
    # --------------------------------------------------

    except ValueError as error:

        logger.warning(
            "Document ingestion rejected | "
            "filename=%s | error=%s",
            safe_filename,
            error,
        )

        file_path.unlink(
            missing_ok=True
        )

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    # --------------------------------------------------
    # Handle missing file
    # --------------------------------------------------

    except FileNotFoundError as error:

        logger.error(
            "Uploaded document could not be found | "
            "filename=%s | error=%s",
            safe_filename,
            error,
        )

        file_path.unlink(
            missing_ok=True
        )

        raise HTTPException(
            status_code=404,
            detail=str(error),
        )

    # --------------------------------------------------
    # Handle unexpected errors
    # --------------------------------------------------

    except Exception:

        logger.exception(
            "Unexpected document ingestion error | "
            "filename=%s",
            safe_filename,
        )

        file_path.unlink(
            missing_ok=True
        )

        raise HTTPException(
            status_code=500,
            detail="Document processing failed.",
        )

    finally:

        file.file.close()