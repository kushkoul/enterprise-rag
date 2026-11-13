from pathlib import Path

import pymupdf


MIN_TEXT_LENGTH = 20


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text from every page of a PDF.

    Returns:
        A list of dictionaries containing:
        - page_number
        - source
        - text

    Raises:
        FileNotFoundError:
            If the PDF does not exist.

        ValueError:
            If the file is not a PDF or contains
            no meaningful extractable text.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            "The provided file is not a PDF."
        )

    try:
        with path.open("rb") as f:
            pdf_bytes = f.read()
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as error:
        raise ValueError(
            f"Failed to parse PDF document: {error}"
        ) from error

    pages = []
    total_text_length = 0

    try:
        for page_number, page in enumerate(
            document,
            start=1,
        ):
            text = page.get_text("text").strip()
            total_text_length += len(text)
            pages.append(
                {
                    "page_number": page_number,
                    "source": path.name,
                    "text": text,
                }
            )
    except Exception as error:
        raise ValueError(
            f"Failed to extract text from PDF document: {error}"
        ) from error
    finally:
        document.close()

    # --------------------------------------------------
    # Detect scanned / image-only PDFs
    # --------------------------------------------------

    if total_text_length < MIN_TEXT_LENGTH:

        raise ValueError(
            "The PDF contains little or no "
            "extractable text. It may be a scanned "
            "or image-only PDF. OCR is required."
        )

    return pages