import json
import logging
from pathlib import Path

from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore
from app.rag_service import RAGService


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


EVALUATION_FILE = Path(
    "tests/evaluation_questions.json"
)


def load_questions():

    with open(
        EVALUATION_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def evaluate():

    questions = load_questions()

    rag = RAGService()

    # --------------------------------------------------
    # Evaluation counters
    # --------------------------------------------------

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    print()
    print("=" * 80)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 80)

    for index, item in enumerate(
        questions,
        start=1,
    ):

        question = item["question"]
        should_find = item["should_find"]

        print()
        print("=" * 80)
        print(
            f"[{index}/{len(questions)}] "
            f"{question}"
        )

        print(
            f"Expected answerable: "
            f"{should_find}"
        )

        # --------------------------------------------------
        # Retrieve documents via Hybrid Search
        # --------------------------------------------------

        results = rag.hybrid_retriever.search(
            question=question,
            top_k=3,
        )

        documents = results.get(
            "documents",
            [[]],
        )[0]

        metadata = results.get(
            "metadatas",
            [[]],
        )[0]

        distances = results.get(
            "distances",
            [[]],
        )[0]

        if not documents:

            print()
            print("NO RESULTS")

            # No result means rejected
            predicted = False

        else:

            # --------------------------------------------------
            # Print retrieval results
            # --------------------------------------------------

            for result_index, document in enumerate(
                documents,
                start=1,
            ):

                distance = distances[
                    result_index - 1
                ]

                meta = metadata[
                    result_index - 1
                ]

                print()
                print(
                    f"--- RESULT {result_index} ---"
                )

                print(
                    f"Distance: "
                    f"{distance:.4f}"
                )

                print(
                    f"Source: "
                    f"{meta.get('source', 'Unknown')}"
                )

                print(
                    f"Page: "
                    f"{meta.get('page_number', 'Unknown')}"
                )

                print()
                safe_doc = document[:500].replace("\n", " ").encode("ascii", "ignore").decode("ascii")
                print(safe_doc)

            # --------------------------------------------------
            # Threshold decision
            # --------------------------------------------------

            best_distance = min(distances)

            print()
            print(
                f"Best distance: "
                f"{best_distance:.4f}"
            )

            print(
                f"Current threshold: "
                f"{rag.similarity_threshold:.4f}"
            )

            predicted = (
                best_distance
                <= rag.similarity_threshold
            )

        # --------------------------------------------------
        # Compare prediction with expected result
        # --------------------------------------------------

        if predicted and should_find:

            true_positive += 1
            result_type = "TRUE POSITIVE"

        elif not predicted and not should_find:

            true_negative += 1
            result_type = "TRUE NEGATIVE"

        elif predicted and not should_find:

            false_positive += 1
            result_type = "FALSE POSITIVE"

        else:

            false_negative += 1
            result_type = "FALSE NEGATIVE"

        print(
            f"CLASSIFICATION: {result_type}"
        )


    # --------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------

    total = (
        true_positive
        + true_negative
        + false_positive
        + false_negative
    )

    accuracy = (
        (true_positive + true_negative) / total
        if total
        else 0
    )

    precision = (
        true_positive
        / (true_positive + false_positive)
        if (true_positive + false_positive)
        else 0
    )

    recall = (
        true_positive
        / (true_positive + false_negative)
        if (true_positive + false_negative)
        else 0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall)
        else 0
    )


    # --------------------------------------------------
    # Final evaluation summary
    # --------------------------------------------------

    print()
    print()
    print("=" * 80)
    print("RAG EVALUATION SUMMARY")
    print("=" * 80)

    print()
    print(f"Total Questions : {total}")

    print()
    print("Confusion Matrix")
    print("----------------")
    print(f"True Positives  : {true_positive}")
    print(f"True Negatives  : {true_negative}")
    print(f"False Positives : {false_positive}")
    print(f"False Negatives : {false_negative}")

    print()
    print("Metrics")
    print("-------")
    print(f"Accuracy        : {accuracy:.2%}")
    print(f"Precision       : {precision:.2%}")
    print(f"Recall          : {recall:.2%}")
    print(f"F1 Score        : {f1:.2%}")

    print()
    print("=" * 80)


if __name__ == "__main__":
    evaluate()