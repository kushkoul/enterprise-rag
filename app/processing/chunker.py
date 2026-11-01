from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    pages: list[dict],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[dict]:
    """
    Split extracted PDF pages into smaller chunks.

    Each chunk retains:
    - unique chunk ID
    - source document
    - page number
    - text

    Chunk IDs are globally unique across documents.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    chunks = []

    for page in pages:

        page_text = page["text"].strip()

        if not page_text:
            continue

        source = page["source"]

        # Remove extension from filename
        document_name = Path(source).stem

        page_chunks = splitter.split_text(
            page_text
        )

        for chunk_index, chunk_text in enumerate(
            page_chunks,
            start=1,
        ):

            chunks.append(
                {
                    "chunk_id": (
                        f"{document_name}"
                        f"_page_{page['page_number']}"
                        f"_chunk_{chunk_index}"
                    ),
                    "page_number": page["page_number"],
                    "source": source,
                    "text": chunk_text,
                }
            )

    return chunks