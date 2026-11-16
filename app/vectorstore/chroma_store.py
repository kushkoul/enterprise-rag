from pathlib import Path
from typing import Union

import chromadb

from app.config import PROJECT_ROOT, get_chroma_dir


class ChromaVectorStore:
    """
    Persistent ChromaDB vector store for document chunks.
    """

    def __init__(
        self,
        persist_directory: Union[str, Path, None] = None,
        collection_name: str = "enterprise_documents",
    ):
        if persist_directory is not None:
            p = Path(persist_directory)
            target_dir = p if p.is_absolute() else (PROJECT_ROOT / p)
            target_dir = target_dir.resolve()
        else:
            target_dir = get_chroma_dir()

        target_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.persist_directory = str(target_dir)

        self.client = chromadb.PersistentClient(
            path=str(target_dir)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "description": "Enterprise RAG document chunks"
            },
        )

    def add_documents(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        """
        Store document chunks, embeddings, and metadata.
        """

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings."
            )

        documents = [
            chunk["text"]
            for chunk in chunks
        ]

        ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        metadatas = []
        for chunk in chunks:
            source = str(chunk["source"])
            meta: dict[str, Union[str, int, float, bool]] = {
                "source": source,
            }

            # Location: prioritize explicit location, fallback to Page {page_number}
            if "location" in chunk and chunk["location"] is not None:
                meta["location"] = str(chunk["location"])
            elif "page_number" in chunk and chunk["page_number"] is not None and chunk["page_number"] > 0:
                meta["location"] = f"Page {chunk['page_number']}"

            # Format/doc_type: prioritize chunk field, deduce from extension or page_number
            if "doc_type" in chunk and chunk["doc_type"] is not None:
                meta["doc_type"] = str(chunk["doc_type"])
            else:
                ext = Path(source).suffix.lower().lstrip(".")
                meta["doc_type"] = ext if ext in ("pdf", "docx", "txt") else "pdf"

            # Page number (for PDF / legacy backwards compatibility)
            if "page_number" in chunk and chunk["page_number"] is not None and chunk["page_number"] > 0:
                meta["page_number"] = int(chunk["page_number"])

            # Hash and unit index
            if "document_hash" in chunk and chunk["document_hash"] is not None:
                meta["document_hash"] = str(chunk["document_hash"])
            if "unit_index" in chunk and chunk["unit_index"] is not None:
                meta["unit_index"] = int(chunk["unit_index"])

            # Versioning metadata
            if "document_id" in chunk and chunk["document_id"] is not None:
                meta["document_id"] = str(chunk["document_id"])
            if "version_id" in chunk and chunk["version_id"] is not None:
                meta["version_id"] = str(chunk["version_id"])
            if "version_number" in chunk and chunk["version_number"] is not None:
                meta["version_number"] = int(chunk["version_number"])
            if "is_current" in chunk and chunk["is_current"] is not None:
                meta["is_current"] = bool(chunk["is_current"])
            if "status" in chunk and chunk["status"] is not None:
                meta["status"] = str(chunk["status"])

            # Multi-tenant and access control metadata
            if "tenant_id" in chunk and chunk["tenant_id"] is not None:
                meta["tenant_id"] = str(chunk["tenant_id"])
            if "owner_id" in chunk and chunk["owner_id"] is not None:
                meta["owner_id"] = str(chunk["owner_id"])
            if "is_tenant_wide" in chunk and chunk["is_tenant_wide"] is not None:
                meta["is_tenant_wide"] = bool(chunk["is_tenant_wide"])

            # Optional format-specific & extraction attributes (only include if present and non-None)
            for attr in (
                "section",
                "element_type",
                "table_index",
                "row_index",
                "line_start",
                "line_end",
                "extraction_method",
                "is_ocr",
                "ocr_confidence",
            ):
                if attr in chunk and chunk[attr] is not None:
                    val = chunk[attr]
                    if isinstance(val, (int, float, bool)):
                        meta[attr] = val
                    else:
                        meta[attr] = str(val)

            metadatas.append(meta)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict | None = None,
    ) -> dict:
        """
        Search for the most relevant document chunks.
        """
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where

        return self.collection.query(**kwargs)

    def delete_document(
        self,
        source: str,
    ) -> None:
        """
        Delete all chunks belonging to a document.
        """

        self.collection.delete(
            where={
                "source": source
            }
        )

    def update_chunk_metadata(
        self,
        chunk_ids: list[str],
        updates: dict,
    ) -> None:
        """
        Updates metadata for existing chunks by ID.
        """
        if not chunk_ids:
            return

        existing = self.collection.get(ids=chunk_ids, include=["metadatas"])
        existing_metas = existing.get("metadatas") or []
        existing_ids = existing.get("ids") or []

        if not existing_ids:
            return

        updated_metas = []
        for meta in existing_metas:
            m = dict(meta) if meta else {}
            m.update(updates)
            updated_metas.append(m)

        self.collection.update(ids=existing_ids, metadatas=updated_metas)

    def update_where_metadata(
        self,
        where: dict,
        updates: dict,
    ) -> None:
        """
        Update metadata for all chunks matching a where filter.
        """
        data = self.collection.get(where=where, include=["metadatas"])
        ids = data.get("ids", [])
        metas = data.get("metadatas", [])
        if not ids:
            return

        updated_metas = []
        for meta in metas:
            m = dict(meta) if meta else {}
            m.update(updates)
            updated_metas.append(m)

        self.collection.update(ids=ids, metadatas=updated_metas)

    def count(self) -> int:
        """
        Return the number of stored chunks.
        """

        return self.collection.count()

    def get_all(
        self,
        where: dict | None = None,
    ) -> dict:
        """
        Return all documents and metadata for building the BM25 index.
        """
        kwargs: dict = {
            "include": ["documents", "metadatas"]
        }
        if where:
            kwargs["where"] = where
        return self.collection.get(**kwargs)
