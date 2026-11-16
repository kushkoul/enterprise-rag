from pathlib import Path

from app.config import get_documents_dir
from app.ingestion.loaders.factory import get_loader
from app.processing.chunker import chunk_documents
from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore


DOCUMENTS_DIR = get_documents_dir()


def main():

    supported_extensions = {".pdf", ".docx", ".txt"}
    doc_files = [
        f for f in DOCUMENTS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in supported_extensions
    ]
    doc_files = sorted(doc_files, key=lambda p: p.name.lower())

    if not doc_files:
        print("No supported documents found (PDF, DOCX, TXT).")
        return

    print(f"Found {len(doc_files)} document(s).\n")

    embedder = Embedder()
    vector_store = ChromaVectorStore()

    total_units = 0
    total_chunks = 0
    successful_docs = 0

    for doc_path in doc_files:

        print("=" * 70)
        print(f"Processing: {doc_path.name}")
        print("=" * 70)

        try:
            loader = get_loader(str(doc_path))
            units = loader.load(str(doc_path))

            for unit in units:
                unit["source"] = doc_path.name

            chunks = chunk_documents(units)

            texts = [
                chunk["text"]
                for chunk in chunks
            ]

            embeddings = embedder.embed_documents(texts)

            vector_store.add_documents(
                chunks=chunks,
                embeddings=embeddings,
            )

            total_units += len(units)
            total_chunks += len(chunks)
            successful_docs += 1

            doc_type = doc_path.suffix.lower().lstrip(".")
            unit_label = "Pages" if doc_type == "pdf" else "Units"
            print(f"Type            : {doc_type.upper()}")
            print(f"{unit_label} extracted : {len(units)}")
            print(f"Chunks created  : {len(chunks)}")
            print("Status          : SUCCESS\n")

        except Exception as error:

            print("Status          : FAILED")
            print(f"Error           : {error}\n")

    print("=" * 70)
    print("INGESTION SUMMARY")
    print("=" * 70)

    print(f"Documents found     : {len(doc_files)}")
    print(f"Successfully loaded : {successful_docs}")
    print(f"Total units/pages   : {total_units}")
    print(f"Total chunks        : {total_chunks}")
    print(f"Vector DB chunks    : {vector_store.count()}")


if __name__ == "__main__":
    main()
