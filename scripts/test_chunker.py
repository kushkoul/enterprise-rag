from app.ingestion.pdf_loader import extract_text_from_pdf
from app.processing.chunker import chunk_documents


PDF_PATH = "data/documents/Leanworx-Leave-Policy-09042026.pdf"


def main():

    pages = extract_text_from_pdf(PDF_PATH)

    chunks = chunk_documents(pages)

    print(f"Pages extracted: {len(pages)}")
    print(f"Chunks created: {len(chunks)}")

    for chunk in chunks[:10]:

        print("\n" + "=" * 70)

        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Page: {chunk['page_number']}")
        print(f"Source: {chunk['source']}")

        print("-" * 70)

        print(chunk["text"])


if __name__ == "__main__":
    main()