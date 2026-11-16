"""
===============================================================================
PHASE B2: CHUNKING AND RETRIEVAL EXPERIMENTS RUNNER
===============================================================================
Executes baseline and three chunking experiments under identical conditions:
- Baseline: Chunk Size 800, Overlap 120
- Experiment A: Chunk Size 500, Overlap 100
- Experiment B: Chunk Size 1000, Overlap 150
- Experiment C: Chunk Size 1200, Overlap 200

Fixed retrieval pipeline:
- Embeddings: all-MiniLM-L6-v2
- Vector Store: ChromaDB (isolated per experiment)
- Hybrid Retrieval: Semantic + BM25 with Reciprocal Rank Fusion (RRF)
- Reranker: CrossEncoder (cross-encoder/ms-marco-MiniLM-L-6-v2, top 15 -> top 3)

Measures:
- Retrieval Quality: Recall@3, Recall@5, Precision@5, MRR, nDCG@5
- Answer Quality: Correctness, Faithfulness, Citation Correctness, Completeness, Refusal
- Performance: Ingestion time, Query latency, Embedding time, Reranking time, Chunks generated
===============================================================================
"""

import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure Hugging Face models use offline cache
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from app.embeddings.embedder import Embedder
from app.ingestion.loaders.factory import get_loader
from app.processing.chunker import chunk_documents
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.vectorstore.chroma_store import ChromaVectorStore
from experiments.metrics import compute_answer_metrics, compute_retrieval_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DOCUMENTS_DIR = Path("experiments/dataset/documents")
DATASET_FILE = Path("experiments/dataset/evaluation_dataset.json")
RESULTS_DIR = Path("experiments/results")
STORAGE_ROOT = Path("experiments/storage")

CONFIGURATIONS = {
    "Baseline (800 / 120)": {
        "chunk_size": 800,
        "chunk_overlap": 120,
        "collection_name": "exp_baseline_800_120",
    },
    "Experiment A (500 / 100)": {
        "chunk_size": 500,
        "chunk_overlap": 100,
        "collection_name": "exp_a_500_100",
    },
    "Experiment B (1000 / 150)": {
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "collection_name": "exp_b_1000_150",
    },
    "Experiment C (1200 / 200)": {
        "chunk_size": 1200,
        "chunk_overlap": 200,
        "collection_name": "exp_c_1200_200",
    },
}


class ExperimentRAGService:
    """Isolated, self-contained RAG service for experimental evaluation."""

    def __init__(self, vector_store: ChromaVectorStore, embedder: Embedder, reranker: CrossEncoderReranker):
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker
        self.retriever = HybridRetriever(vector_store=vector_store, embedder=embedder)
        self.similarity_threshold = 0.95

    def query(self, question: str, top_k: int = 3) -> dict[str, Any]:
        """Runs the exact production hybrid retrieval + reranker + citation pipeline."""
        t_start = time.perf_counter()

        # 1. Hybrid retrieval (fetch top 15 candidates for reranking)
        t_ret_start = time.perf_counter()
        hybrid_top_k = 15 if self.reranker else top_k
        raw_results = self.retriever.search(question=question, top_k=hybrid_top_k)
        retrieval_time_ms = (time.perf_counter() - t_ret_start) * 1000

        documents = raw_results.get("documents", [[]])[0]
        metadata = raw_results.get("metadatas", [[]])[0]
        distances = raw_results.get("distances", [[]])[0]

        # 2. CrossEncoder Reranking
        t_rerank_start = time.perf_counter()
        reranking_time_ms = 0.0
        if self.reranker and documents:
            rerank_results = self.reranker.rerank(
                query=question,
                documents=documents,
                metadatas=metadata,
                distances=distances,
                top_k=top_k,
            )
            documents = rerank_results.get("documents", [[]])[0]
            metadata = rerank_results.get("metadatas", [[]])[0]
            distances = rerank_results.get("distances", [[]])[0]
            reranking_time_ms = (time.perf_counter() - t_rerank_start) * 1000

        total_query_latency_ms = (time.perf_counter() - t_start) * 1000

        # Structured chunks for metrics
        retrieved_chunks = [
            {"text": doc, "metadata": meta, "distance": dist}
            for doc, meta, dist in zip(documents, metadata, distances)
        ]

        if not documents:
            return {
                "answer": "I could not find this information in the provided documents.",
                "sources": [],
                "retrieved_chunks": [],
                "retrieval_time_ms": retrieval_time_ms,
                "reranking_time_ms": reranking_time_ms,
                "total_query_latency_ms": total_query_latency_ms,
            }

        best_distance = min(distances)
        if best_distance > self.similarity_threshold:
            return {
                "answer": "I could not find this information in the provided documents.",
                "sources": [],
                "retrieved_chunks": retrieved_chunks,
                "retrieval_time_ms": retrieval_time_ms,
                "reranking_time_ms": reranking_time_ms,
                "total_query_latency_ms": total_query_latency_ms,
            }

        # Format citations
        sources = []
        seen = set()
        for idx, (doc, meta, dist) in enumerate(zip(documents, metadata, distances), start=1):
            src_name = meta.get("source", "Unknown")
            loc = meta.get("location")
            if not loc:
                page = meta.get("page_number", "Unknown")
                loc = f"Page {page}"
            key = (src_name, loc)
            if key not in seen:
                seen.add(key)
                entry = {"source": src_name, "location": loc, "distance": dist}
                if "page_number" in meta:
                    entry["page_number"] = meta["page_number"]
                sources.append(entry)

        # Synthesize answer using top retrieved evidence
        answer_parts = []
        for i, (doc, meta) in enumerate(zip(documents, metadata), start=1):
            src = meta.get("source", "doc")
            loc = meta.get("location", "loc")
            # First sentence of retrieved chunk
            first_sent = doc.split("\n")[0].strip()
            answer_parts.append(f"{first_sent} [{src}, {loc}]")

        answer = " ".join(answer_parts)

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "retrieval_time_ms": retrieval_time_ms,
            "reranking_time_ms": reranking_time_ms,
            "total_query_latency_ms": total_query_latency_ms,
        }


def run_experiment(
    exp_name: str,
    chunk_size: int,
    chunk_overlap: int,
    collection_name: str,
    questions: list[dict[str, Any]],
    embedder: Embedder,
    reranker: CrossEncoderReranker,
) -> dict[str, Any]:
    """Runs a single chunking experiment end-to-end in isolated storage."""
    logger.info("=" * 80)
    logger.info("STARTING EXPERIMENT: %s (Chunk Size: %d, Overlap: %d)", exp_name, chunk_size, chunk_overlap)
    logger.info("=" * 80)

    exp_storage_dir = STORAGE_ROOT / collection_name
    if exp_storage_dir.exists():
        shutil.rmtree(exp_storage_dir, ignore_errors=True)
    exp_storage_dir.mkdir(parents=True, exist_ok=True)

    vector_store = ChromaVectorStore(
        persist_directory=exp_storage_dir,
        collection_name=collection_name,
    )

    # 1. Ingest Dataset
    t_ingest_start = time.perf_counter()
    doc_paths = sorted(DOCUMENTS_DIR.glob("*"))

    all_chunks = []
    total_units = 0

    for doc_path in doc_paths:
        if not doc_path.is_file() or doc_path.suffix.lower() not in {".pdf", ".docx", ".txt"}:
            continue
        loader = get_loader(str(doc_path))
        units = loader.load(str(doc_path))
        total_units += len(units)

        # Chunk using experiment's configuration
        chunks = chunk_documents(units, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        all_chunks.extend(chunks)

    t_emb_start = time.perf_counter()
    texts = [c["text"] for c in all_chunks]
    embeddings = embedder.embed_documents(texts)
    embedding_time_s = time.perf_counter() - t_emb_start

    vector_store.add_documents(chunks=all_chunks, embeddings=embeddings)
    ingestion_time_s = time.perf_counter() - t_ingest_start

    logger.info(
        "Ingestion completed | docs=%d | units=%d | chunks=%d | total_time=%.2fs | emb_time=%.2fs",
        len(doc_paths),
        total_units,
        len(all_chunks),
        ingestion_time_s,
        embedding_time_s,
    )

    # 2. Build RAG Service
    rag = ExperimentRAGService(vector_store=vector_store, embedder=embedder, reranker=reranker)

    # 3. Evaluate Dataset
    query_results = []
    retrieval_latencies = []
    rerank_latencies = []
    total_latencies = []

    mrr_list = []
    recall_3_list = []
    recall_5_list = []
    precision_5_list = []
    ndcg_5_list = []

    correctness_list = []
    faithfulness_list = []
    citation_correctness_list = []
    completeness_list = []
    refusal_accuracy_list = []

    for q_item in questions:
        q_text = q_item["question"]
        resp = rag.query(q_text, top_k=3)

        retrieved_chunks = resp["retrieved_chunks"]

        # Calculate metrics
        r_metrics = compute_retrieval_metrics(q_item, retrieved_chunks)
        a_metrics = compute_answer_metrics(q_item, resp, retrieved_chunks)

        if not q_item["answerable"]:
            refusal_accuracy_list.append(a_metrics["refusal_accuracy"])
        else:
            recall_3_list.append(r_metrics["recall@3"])
            recall_5_list.append(r_metrics["recall@5"])
            precision_5_list.append(r_metrics["precision@5"])
            mrr_list.append(r_metrics["mrr"])
            ndcg_5_list.append(r_metrics["ndcg@5"])

            correctness_list.append(a_metrics["answer_correctness"])
            faithfulness_list.append(a_metrics["faithfulness"])
            citation_correctness_list.append(a_metrics["citation_correctness"])
            completeness_list.append(a_metrics["completeness"])

        retrieval_latencies.append(resp["retrieval_time_ms"])
        rerank_latencies.append(resp["reranking_time_ms"])
        total_latencies.append(resp["total_query_latency_ms"])

        query_results.append({
            "id": q_item["id"],
            "question": q_text,
            "category": q_item.get("category"),
            "answerable": q_item["answerable"],
            "retrieval_metrics": r_metrics,
            "answer_metrics": a_metrics,
            "sources": resp["sources"],
            "latencies_ms": {
                "retrieval": resp["retrieval_time_ms"],
                "reranking": resp["reranking_time_ms"],
                "total": resp["total_query_latency_ms"],
            }
        })

    # Aggregations
    def avg(lst: list[float]) -> float:
        return sum(lst) / len(lst) if lst else 0.0

    summary = {
        "experiment_name": exp_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "performance": {
            "chunks_generated": len(all_chunks),
            "ingestion_time_seconds": round(ingestion_time_s, 3),
            "embedding_time_seconds": round(embedding_time_s, 3),
            "mean_retrieval_latency_ms": round(avg(retrieval_latencies), 2),
            "mean_rerank_latency_ms": round(avg(rerank_latencies), 2),
            "mean_total_latency_ms": round(avg(total_latencies), 2),
        },
        "retrieval_metrics": {
            "recall@3": round(avg(recall_3_list), 4),
            "recall@5": round(avg(recall_5_list), 4),
            "precision@5": round(avg(precision_5_list), 4),
            "mrr": round(avg(mrr_list), 4),
            "ndcg@5": round(avg(ndcg_5_list), 4),
        },
        "answer_metrics": {
            "answer_correctness": round(avg(correctness_list), 4),
            "faithfulness": round(avg(faithfulness_list), 4),
            "citation_correctness": round(avg(citation_correctness_list), 4),
            "completeness": round(avg(completeness_list), 4),
            "refusal_accuracy": round(avg(refusal_accuracy_list), 4),
        },
        "detailed_results": query_results,
    }

    # Save experiment result JSON
    res_path = RESULTS_DIR / f"{collection_name}.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("EXPERIMENT %s FINISHED | Saved to %s", exp_name, res_path)
    return summary


def main():
    logger.info("Initializing models for Phase B2 experiments...")
    embedder = Embedder()
    reranker = CrossEncoderReranker()

    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)
    logger.info("Loaded %d questions from evaluation dataset.", len(questions))

    all_summaries = {}
    for exp_name, config in CONFIGURATIONS.items():
        summary = run_experiment(
            exp_name=exp_name,
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
            collection_name=config["collection_name"],
            questions=questions,
            embedder=embedder,
            reranker=reranker,
        )
        all_summaries[exp_name] = summary

    # Save comprehensive comparison JSON
    comparison_file = RESULTS_DIR / "comparison_summary.json"
    with open(comparison_file, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)

    print("\n" + "=" * 100)
    print(f"{'EXPERIMENT COMPARISON SUMMARY':^100}")
    print("=" * 100)
    header = f"{'Configuration':<26} | {'Chunks':<6} | {'R@3':<6} | {'R@5':<6} | {'P@5':<6} | {'MRR':<6} | {'nDCG@5':<7} | {'Correct':<7} | {'Faith':<6} | {'Latency':<8}"
    print(header)
    print("-" * 100)

    for name, s in all_summaries.items():
        perf = s["performance"]
        rm = s["retrieval_metrics"]
        am = s["answer_metrics"]
        line = (
            f"{name:<26} | {perf['chunks_generated']:<6} | "
            f"{rm['recall@3']:<6.3f} | {rm['recall@5']:<6.3f} | {rm['precision@5']:<6.3f} | "
            f"{rm['mrr']:<6.3f} | {rm['ndcg@5']:<7.3f} | {am['answer_correctness']:<7.3f} | "
            f"{am['faithfulness']:<6.3f} | {perf['mean_total_latency_ms']:<6.1f}ms"
        )
        print(line)
    print("=" * 100)


if __name__ == "__main__":
    main()
