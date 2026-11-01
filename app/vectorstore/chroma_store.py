from pathlib import Path

import chromadb


class ChromaVectorStore:
    """
    Persistent ChromaDB vector store for document chunks.
    """

    def __init__(
        self,
        persist_directory: str = "data/chroma",
        collection_name: str = "enterprise_documents",
    ):
        Path(persist_directory).mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = chromadb.PersistentClient(
            path=persist_directory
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