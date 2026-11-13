from pathlib import Path

from app.ingestion.pdf_loader import extract_text_from_pdf
from app.processing.chunker import chunk_documents
from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore
from app.config import get_documents_dir


DOCUMENTS_DIR = get_documents_dir()


def main():

    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return

    print(f"Found {len(pdf_files)} PDF files.\n")

    embedder = Embedder()
    vector_store = ChromaVectorStore()

    total_pages = 0
    total_chunks = 0

    for pdf_path in pdf_files:

        print("=" * 70)
        print(f"Processing: {pdf_path.name}")
        print("=" * 70)

        try:
            pages = extract_text_from_pdf(str(pdf_path))

            chunks = chunk_documents(pages)

            texts = [
                chunk["text"]
                for chunk in chunks
            ]

            embeddings = embedder.embed_documents(texts)

            vector_store.add_documents(
                chunks,
                embeddings,
            )

            total_pages += len(pages)
            total_chunks += len(chunks)

            print(f"Pages extracted : {len(pages)}")
            print(f"Chunks created  : {len(chunks)}")
            print("Status          : SUCCESS\n")

        except Exception as error:

            print("Status          : FAILED")
            print(f"Error           : {error}\n")

    print("=" * 70)
    print("INGESTION SUMMARY")
    print("=" * 70)

    print(f"Documents processed : {len(pdf_files)}")
    print(f"Total pages        : {total_pages}")
    print(f"Total chunks       : {total_chunks}")
    print(f"Vector DB chunks   : {vector_store.count()}")


if __name__ == "__main__":
    main()