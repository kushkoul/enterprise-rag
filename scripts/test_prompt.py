from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore
from app.generation.prompt import build_rag_prompt


def main():

    question = "How much earned leave can an employee in Pune carry forward?"

    embedder = Embedder()
    vector_store = ChromaVectorStore()

    query_embedding = embedder.embed_text(question)

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=3,
    )

    documents = results["documents"][0]
    metadata = results["metadatas"][0]

    prompt = build_rag_prompt(
        question=question,
        retrieved_documents=documents,
        retrieved_metadata=metadata,
    )

    print(prompt)


if __name__ == "__main__":
    main()