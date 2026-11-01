from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore
from app.generation.prompt import build_rag_prompt
from app.generation.llm import GeminiLLM


def main():

    question = "How much earned leave can an employee in Pune carry forward?"

    print("=" * 80)
    print("ENTERPRISE RAG ASSISTANT")
    print("=" * 80)

    print("\nQuestion:")
    print(question)

    # --------------------------------------------------
    # 1. Create embedding for the user's question
    # --------------------------------------------------

    print("\nGenerating query embedding...")

    embedder = Embedder()

    query_embedding = embedder.embed_text(question)

    # --------------------------------------------------
    # 2. Retrieve relevant chunks
    # --------------------------------------------------

    print("Searching vector database...")

    vector_store = ChromaVectorStore()

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=3,
    )

    documents = results["documents"][0]
    metadata = results["metadatas"][0]

    print(f"Retrieved {len(documents)} chunks.")

    # --------------------------------------------------
    # 3. Build RAG prompt
    # --------------------------------------------------

    print("Building context...")

    prompt = build_rag_prompt(
        question=question,
        retrieved_documents=documents,
        retrieved_metadata=metadata,
    )

    # --------------------------------------------------
    # 4. Send context + question to Gemini
    # --------------------------------------------------

    print("Generating answer...")

    llm = GeminiLLM()

    answer = llm.generate(prompt)

    # --------------------------------------------------
    # 5. Display final answer
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("ANSWER")
    print("=" * 80)

    print(answer)

    # --------------------------------------------------
    # 6. Display retrieved sources
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("RETRIEVED SOURCES")
    print("=" * 80)

    for index, item in enumerate(metadata, start=1):

        print(
            f"{index}. "
            f"{item.get('source', 'Unknown')} "
            f"(Page {item.get('page_number', 'Unknown')})"
        )


if __name__ == "__main__":
    main()