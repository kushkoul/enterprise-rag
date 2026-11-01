from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore


def test_query(
    question: str,
    top_k: int = 5,
):
    print()
    print("=" * 70)
    print(f"QUERY: {question}")
    print("=" * 70)

    embedder = Embedder()
    vector_store = ChromaVectorStore()

    # Generate query embedding
    query_embedding = embedder.embed_text(question)

    # Search ChromaDB
    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=top_k,
    )

    documents = results.get("documents", [[]])[0]
    metadata = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not documents:
        print("NO RESULTS FOUND")
        return

    for index, document in enumerate(documents):

        print()
        print("-" * 70)
        print(f"RESULT #{index + 1}")
        print("-" * 70)

        distance = (
            distances[index]
            if index < len(distances)
            else "N/A"
        )

        meta = (
            metadata[index]
            if index < len(metadata)
            else {}
        )

        print(f"Distance : {distance}")
        print(f"Source   : {meta.get('source', 'Unknown')}")
        print(f"Page     : {meta.get('page_number', 'Unknown')}")

        print()
        print("TEXT:")
        print(document[:1000])


def main():

    questions = [
        "How many sick leave days are employees entitled to?",
        "How much earned leave can an employee in Pune carry forward?",
        "What happens to earned leave when an employee leaves the company?",
        "What is the company's maternity leave policy?",
    ]

    for question in questions:
        test_query(question)


if __name__ == "__main__":
    main()