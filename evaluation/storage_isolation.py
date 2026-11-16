import os
import uuid
from pathlib import Path
from typing import Optional, Union

from app.config import get_chroma_dir, get_documents_dir
from app.vectorstore.chroma_store import ChromaVectorStore


class StorageIsolationError(RuntimeError):
    """Raised whenever storage or collection isolation is violated or cannot be verified."""
    pass


PROD_COLLECTION_NAME = "enterprise_documents"


def verify_path_containment(
    child_path: Union[str, Path],
    parent_boundary: Union[str, Path],
) -> bool:
    """
    Robust resolved-path containment check using pathlib.
    Resolves symlinks, normalizes paths, and fails closed if isolation cannot be verified.
    """
    try:
        resolved_child = Path(child_path).resolve(strict=False)
        resolved_parent = Path(parent_boundary).resolve(strict=False)

        # Check containment via is_relative_to (Python 3.9+)
        is_contained = resolved_child.is_relative_to(resolved_parent)
        return is_contained
    except Exception:
        # Fail closed on any resolution or filesystem error
        return False


def assert_storage_isolation(
    active_path: Union[str, Path],
    allowed_eval_root: Union[str, Path],
) -> None:
    """
    Enforces that active_path is strictly inside allowed_eval_root and completely
    disjoint from production ChromaDB or production document storage.
    Fails closed if isolation cannot be verified.
    """
    try:
        resolved_active = Path(active_path).resolve(strict=False)
        resolved_eval_root = Path(allowed_eval_root).resolve(strict=False)
    except Exception as exc:
        raise StorageIsolationError(
            f"Failed to resolve evaluation storage paths: {exc}"
        ) from exc

    # 1. Check against production ChromaDB directory
    try:
        resolved_prod_chroma = get_chroma_dir().resolve(strict=False)
        if (
            resolved_active == resolved_prod_chroma
            or resolved_active.is_relative_to(resolved_prod_chroma)
            or resolved_prod_chroma.is_relative_to(resolved_active)
        ):
            raise StorageIsolationError(
                f"Contamination violation: Active path '{resolved_active}' intersects "
                f"with production ChromaDB directory '{resolved_prod_chroma}'."
            )
    except StorageIsolationError:
        raise
    except Exception as exc:
        raise StorageIsolationError(
            f"Failed to check production ChromaDB containment: {exc}"
        ) from exc

    # 2. Check against production documents directory
    try:
        resolved_prod_docs = get_documents_dir().resolve(strict=False)
        if (
            resolved_active == resolved_prod_docs
            or resolved_active.is_relative_to(resolved_prod_docs)
            or resolved_prod_docs.is_relative_to(resolved_active)
        ):
            raise StorageIsolationError(
                f"Contamination violation: Active path '{resolved_active}' intersects "
                f"with production documents directory '{resolved_prod_docs}'."
            )
    except StorageIsolationError:
        raise
    except Exception as exc:
        raise StorageIsolationError(
            f"Failed to check production documents containment: {exc}"
        ) from exc

    # 3. Active path must be contained within allowed evaluation root
    if not verify_path_containment(resolved_active, resolved_eval_root):
        raise StorageIsolationError(
            f"Isolation violation: Active path '{resolved_active}' is not contained "
            f"within allowed evaluation root '{resolved_eval_root}'."
        )


def assert_collection_isolation(collection_name: str) -> None:
    """
    Enforces that the evaluation collection name is never the production collection name.
    """
    if not collection_name or not collection_name.strip():
        raise StorageIsolationError("Collection name cannot be empty.")

    if collection_name.strip() == PROD_COLLECTION_NAME:
        raise StorageIsolationError(
            f"Collection isolation violation: Evaluation cannot use "
            f"production collection '{PROD_COLLECTION_NAME}'."
        )


def create_isolated_chroma_store(
    eval_dir: Path,
    collection_name: Optional[str] = None,
) -> ChromaVectorStore:
    """
    Creates a verified, isolated ChromaVectorStore instance for evaluation.
    Fails closed if the destination intersects production paths or uses the production collection.
    """
    target_collection = collection_name or f"eval_col_{uuid.uuid4().hex[:12]}"

    # Validate isolation before instantiation
    assert_storage_isolation(eval_dir, eval_dir.parent)
    assert_collection_isolation(target_collection)

    store = ChromaVectorStore(
        persist_directory=eval_dir,
        collection_name=target_collection,
    )

    # Post-instantiation verification
    assert_storage_isolation(store.persist_directory, eval_dir.parent)
    assert_collection_isolation(store.collection.name)

    return store
