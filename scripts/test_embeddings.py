from app.embeddings.embedder import Embedder


def main():

    embedder = Embedder()

    text = "Employees are entitled to 18 days of earned leave."

    embedding = embedder.embed_text(text)

    print(f"Embedding dimensions: {len(embedding)}")
    print(f"First 10 values: {embedding[:10]}")


if __name__ == "__main__":
    main()