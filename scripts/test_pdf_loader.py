from app.ingestion.pdf_loader import extract_text_from_pdf


PDF_PATH = "data/documents/Leanworx-Leave-Policy-09042026.pdf"


def main():
    pages = extract_text_from_pdf(PDF_PATH)

    print(f"Total pages extracted: {len(pages)}")

    for page in pages:
        print("\n" + "=" * 60)
        print(f"PAGE {page['page_number']}")
        print("=" * 60)
        print(page["text"][:1000])


if __name__ == "__main__":
    main()