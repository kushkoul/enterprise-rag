from app.ingestion.ingestion_service import DocumentIngestionService


PDF_PATH = "data/documents/Leanworx-Leave-Policy-09042026.pdf"


def main():

    service = DocumentIngestionService()

    result = service.ingest_pdf(PDF_PATH)

    print("\n" + "=" * 70)
    print("INGESTION RESULT")
    print("=" * 70)

    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()