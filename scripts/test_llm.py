from app.generation.llm import GeminiLLM


def main():

    llm = GeminiLLM()

    prompt = """
    Explain what Retrieval-Augmented Generation (RAG) is
    in three simple sentences.
    """

    response = llm.generate(prompt)

    print("\nGemini Response:")
    print("-" * 70)
    print(response)


if __name__ == "__main__":
    main()