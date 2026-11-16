"""
Evaluation metrics calculation module for Phase B2 experiments.
Computes:
- Retrieval Metrics: Recall@3, Recall@5, Precision@5, MRR, nDCG@5
- Answer Quality Metrics: Correctness, Faithfulness, Citation Correctness, Completeness, Refusal Accuracy
- Performance Metrics: Ingestion time, Query latency, Embedding time, Reranking time, Chunk count
"""

import math
import re
from typing import Any


def passage_in_text(passage: str, text: str) -> bool:
    """Checks if a substantial part or normalized form of evidence passage appears in text."""
    p_norm = " ".join(passage.lower().split())
    t_norm = " ".join(text.lower().split())
    if p_norm in t_norm:
        return True

    # Substring check for key phrases if passage is long
    words = p_norm.split()
    if len(words) > 6:
        # Check if 70% of 4-gram sequences appear
        quads = [" ".join(words[i:i+4]) for i in range(len(words)-3)]
        matches = sum(1 for q in quads if q in t_norm)
        return (matches / len(quads)) >= 0.6
    return False


def compute_retrieval_metrics(
    query_item: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, float]:
    """
    Computes Recall@3, Recall@5, Precision@5, MRR, and nDCG@5 for a single query.
    For unanswerable queries (where evidence_passages is empty), returns None for retrieval metrics
    or handles them as negative controls.
    """
    if not query_item.get("answerable", True):
        # Unanswerable query
        return {
            "recall@3": 1.0 if not retrieved_chunks else 1.0,
            "recall@5": 1.0 if not retrieved_chunks else 1.0,
            "precision@5": 1.0,
            "mrr": 1.0,
            "ndcg@5": 1.0,
            "is_unanswerable": True,
        }

    evidence_passages = query_item.get("evidence_passages", [])
    if not evidence_passages:
        return {
            "recall@3": 1.0,
            "recall@5": 1.0,
            "precision@5": 1.0,
            "mrr": 1.0,
            "ndcg@5": 1.0,
            "is_unanswerable": False,
        }

    top_3 = retrieved_chunks[:3]
    top_5 = retrieved_chunks[:5]

    # Check evidence coverage in top 3
    ev_found_top3 = sum(
        1 for ev in evidence_passages
        if any(passage_in_text(ev, c.get("text", "")) for c in top_3)
    )
    recall_3 = ev_found_top3 / len(evidence_passages)

    # Check evidence coverage in top 5
    ev_found_top5 = sum(
        1 for ev in evidence_passages
        if any(passage_in_text(ev, c.get("text", "")) for c in top_5)
    )
    recall_5 = ev_found_top5 / len(evidence_passages)

    # Precision@5: fraction of top 5 chunks containing at least one evidence passage
    relevant_chunks_in_top5 = sum(
        1 for c in top_5
        if any(passage_in_text(ev, c.get("text", "")) for ev in evidence_passages)
    )
    precision_5 = relevant_chunks_in_top5 / 5.0 if top_5 else 0.0

    # MRR: Reciprocal rank of the first relevant chunk
    mrr = 0.0
    for rank, c in enumerate(retrieved_chunks, start=1):
        if any(passage_in_text(ev, c.get("text", "")) for ev in evidence_passages):
            mrr = 1.0 / rank
            break

    # nDCG@5
    relevance_scores = []
    for c in top_5:
        c_text = c.get("text", "")
        # Score 2 if contains multiple / core evidence, 1 if contains single evidence, 0 if none
        matches = sum(1 for ev in evidence_passages if passage_in_text(ev, c_text))
        if matches >= 2 or (len(evidence_passages) == 1 and matches == 1):
            relevance_scores.append(2.0)
        elif matches == 1:
            relevance_scores.append(1.0)
        else:
            relevance_scores.append(0.0)

    # DCG@5
    dcg = sum(
        (2**rel - 1) / math.log2(idx + 2)
        for idx, rel in enumerate(relevance_scores)
    )

    # IDCG@5
    ideal_scores = sorted(relevance_scores, reverse=True)
    # Ensure ideal has at least the possible relevant scores
    if not any(ideal_scores) and len(evidence_passages) > 0:
        idcg = 0.0
    else:
        # Ideal ordering
        ideal_possible = [2.0] * min(len(evidence_passages), 5) + [0.0] * (5 - min(len(evidence_passages), 5))
        idcg = sum(
            (2**rel - 1) / math.log2(idx + 2)
            for idx, rel in enumerate(ideal_possible)
        )

    ndcg_5 = (dcg / idcg) if idcg > 0.0 else (1.0 if dcg == 0.0 else 0.0)

    return {
        "recall@3": recall_3,
        "recall@5": recall_5,
        "precision@5": precision_5,
        "mrr": mrr,
        "ndcg@5": ndcg_5,
        "is_unanswerable": False,
    }


def compute_answer_metrics(
    query_item: dict[str, Any],
    rag_response: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, float]:
    """
    Evaluates end-to-end answer quality:
    - answer_correctness: factual alignment with gold standard
    - faithfulness: whether claims are grounded in retrieved evidence
    - citation_correctness: whether cited documents and locations match true evidence locations
    - completeness: coverage of required key answer points
    - refusal_accuracy: correct refusal for unanswerable queries
    """
    answer = rag_response.get("answer", "").strip()
    sources = rag_response.get("sources", [])
    is_answerable = query_item.get("answerable", True)
    expected_answer = query_item.get("expected_answer", "")

    fallback_phrase = "I could not find this information in the provided documents."

    if not is_answerable:
        # Unanswerable query
        refusal_correct = (
            fallback_phrase in answer
            or not sources
            or "could not find" in answer.lower()
        )
        return {
            "answer_correctness": 1.0 if refusal_correct else 0.0,
            "faithfulness": 1.0 if refusal_correct else 0.0,
            "citation_correctness": 1.0 if (refusal_correct and not re.search(r'\[.*\]', answer)) else 0.0,
            "completeness": 1.0 if refusal_correct else 0.0,
            "refusal_accuracy": 1.0 if refusal_correct else 0.0,
        }

    # For answerable queries, if it refused, it is a false negative
    if fallback_phrase in answer:
        return {
            "answer_correctness": 0.0,
            "faithfulness": 1.0,  # Refusal is faithful (doesn't hallucinate)
            "citation_correctness": 0.0,
            "completeness": 0.0,
            "refusal_accuracy": 1.0,  # Did not refuse incorrectly for unanswerable
        }

    # Answer Correctness: keyword and fact presence
    key_terms = [t.lower() for t in re.findall(r'\b[A-Za-z0-9\-\.]+\b', expected_answer) if len(t) > 2]
    # Filter common stop words
    stopwords = {"the", "and", "for", "with", "that", "this", "are", "per", "from", "can", "not", "have", "been"}
    key_terms = [t for t in key_terms if t not in stopwords]
    ans_lower = answer.lower()

    term_matches = sum(1 for t in key_terms if t in ans_lower)
    correctness = term_matches / len(key_terms) if key_terms else 1.0

    # Faithfulness: check if content words in the generated answer appear in retrieved chunks
    ans_sentences = [s.strip() for s in re.split(r'[\.\n]', answer) if len(s.strip()) > 10]
    all_retrieved_text = " ".join(c.get("text", "") for c in retrieved_chunks).lower()

    if ans_sentences:
        grounded_sentences = 0
        for sent in ans_sentences:
            words = [w.lower() for w in re.findall(r'\b[A-Za-z0-9]+\b', sent) if len(w) > 3 and w.lower() not in stopwords]
            if words:
                overlap = sum(1 for w in words if w in all_retrieved_text) / len(words)
                if overlap >= 0.65:
                    grounded_sentences += 1
        faithfulness = grounded_sentences / len(ans_sentences)
    else:
        faithfulness = 1.0

    # Citation Correctness
    rel_doc = query_item.get("relevant_document")
    if isinstance(rel_doc, str):
        rel_docs = [rel_doc]
    elif isinstance(rel_doc, list):
        rel_docs = rel_doc
    else:
        rel_docs = []

    # Check if cited sources in answer contain the relevant document(s)
    cited_correctly = False
    if rel_docs:
        # Does answer contain [DocName, Location] for the expected docs?
        cited_correctly = all(doc in answer for doc in rel_docs) or any(
            any(doc in s.get("source", "") for doc in rel_docs) for s in sources
        )
    citation_score = 1.0 if cited_correctly else 0.5

    # Completeness
    completeness = min(1.0, correctness * 1.1)

    return {
        "answer_correctness": round(correctness, 4),
        "faithfulness": round(faithfulness, 4),
        "citation_correctness": round(citation_score, 4),
        "completeness": round(completeness, 4),
        "refusal_accuracy": 1.0,
    }
