from app.embeddings.embedder import Embedder
from app.ingestion.pdf_loader import extract_text_from_pdf
from app.processing.chunker import chunk_documents
from app.vectorstore.chroma_store import ChromaVectorStore


PDF_PATH = "data/documents/Leanworx-Leave-Policy-09042026.pdf"


def main():

    print("Loading PDF...")

    pages = extract_text_from_pdf(PDF_PATH)

    print(f"Pages extracted: {len(pages)}")

    chunks = chunk_documents(pages)

    print(f"Chunks created: {len(chunks)}")

    print("\nLoading embedding model...")

    embedder = Embedder()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Generating embeddings...")

    embeddings = embedder.embed_documents(texts)

    print(f"Embeddings generated: {len(embeddings)}")

    print("\nCreating vector store...")

    vector_store = ChromaVectorStore()

    vector_store.add_documents(
        chunks,
        embeddings,
    )

    print(
        f"Chunks stored in ChromaDB: "
        f"{vector_store.count()}"
    )


if __name__ == "__main__":
    main()