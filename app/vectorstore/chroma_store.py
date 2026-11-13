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

        metadatas = [
            {
                "source": chunk["source"],
                "page_number": chunk["page_number"],
            }
            for chunk in chunks
        ]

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
    ) -> dict:
        """
        Search for the most relevant document chunks.
        """

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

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

    def count(self) -> int:
        """
        Return the number of stored chunks.
        """

        return self.collection.count()

    def get_all(self) -> dict:
        """
        Return all documents and metadata for building the BM25 index.
        """
        return self.collection.get(
            include=["documents", "metadatas"]
        )