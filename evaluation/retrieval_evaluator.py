import math
import statistics
from typing import Dict, List, Optional, Tuple

from evaluation.schemas import (
    AggregateRetrievalMetrics,
    EvaluationQuestion,
    GroundTruthAnnotation,
    MetricDistribution,
    NegativeControlMetrics,
    QueryRetrievalMetrics,
    RetrievalChunk,
)


def compute_chunk_relevance_grade(
    chunk: RetrievalChunk,
    ground_truth: GroundTruthAnnotation,
) -> int:
    """
    Computes graded relevance for a chunk against ground truth annotations:
      Grade 2: Matches target document AND contains verbatim evidence passage substring
               or key evidence phrase tokens.
      Grade 1: Matches target document (and location if annotated), but lacks specific evidence text.
      Grade 0: Irrelevant document or unrelated chunk.
    """
    if not ground_truth.is_answerable or not ground_truth.relevant_documents:
        # For unanswerable queries, no chunks are relevant (Grade 0)
        return 0

    chunk_doc = (chunk.document or "").strip().lower()
    target_docs = [d.strip().lower() for d in ground_truth.relevant_documents]

    # Document match check
    doc_match = any(
        td in chunk_doc or chunk_doc in td or Path_doc_equal(chunk_doc, td)
        for td in target_docs
    )
    if not doc_match:
        return 0

    # Evidence passage check (Grade 2)
    chunk_text_lower = (chunk.text or "").lower()
    if ground_truth.evidence_passages:
        for passage in ground_truth.evidence_passages:
            cleaned_passage = passage.strip().lower()
            if not cleaned_passage:
                continue
            # Substring containment
            if cleaned_passage in chunk_text_lower:
                return 2
            # Key multi-word phrase containment if passage is longer
            words = [w for w in cleaned_passage.split() if len(w) > 3]
            if len(words) >= 2 and all(w in chunk_text_lower for w in words):
                return 2

    # If document matches, chunk is relevant context (Grade 1), preserving multi-chunk
    # or cross-boundary relevance even if exact evidence string spans chunk boundary.
    return 1


def Path_doc_equal(doc1: str, doc2: str) -> bool:
    """Helper to check if document filenames match ignoring paths."""
    from pathlib import Path
    return Path(doc1).name.lower() == Path(doc2).name.lower()


def calculate_standard_precision(
    binary_relevances: List[bool],
    k: int,
) -> float:
    """
    Standard Precision@K:
    Denominator is strictly the fixed cutoff K.
    If fewer than K chunks are returned, missing ranks are treated as non-relevant.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    top_k = binary_relevances[:k]
    relevant_count = sum(1 for r in top_k if r)
    return relevant_count / float(k)


def calculate_observed_precision(
    binary_relevances: List[bool],
    k: int,
) -> float:
    """
    Observed Precision@K:
    Denominator is the actual number of chunks retrieved up to cutoff K.
    Avoids penalizing systems when fewer than K chunks were returned.
    If 0 chunks retrieved, returns 0.0.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    top_k = binary_relevances[:k]
    retrieved_count = len(top_k)
    if retrieved_count == 0:
        return 0.0
    relevant_count = sum(1 for r in top_k if r)
    return relevant_count / float(retrieved_count)


def calculate_evidence_recovery(
    binary_relevances: List[bool],
    total_relevant_in_corpus: int,
    k: int,
) -> Optional[float]:
    """
    RelevantEvidenceRecovery@K:
    Denominator is min(K, total_relevant_in_corpus).
    Measures recovery of attainable relevant evidence within cutoff K budget.
    Returns None if total_relevant_in_corpus <= 0 (undefined for unanswerable queries).
    """
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    if total_relevant_in_corpus <= 0:
        return None

    denominator = min(k, total_relevant_in_corpus)
    top_k = binary_relevances[:k]
    relevant_count = sum(1 for r in top_k if r)
    return min(1.0, relevant_count / float(denominator))


def calculate_chunk_recall(
    binary_relevances: List[bool],
    total_relevant_in_corpus: int,
    k: int,
) -> Optional[float]:
    """
    Chunk-level Recall@K:
    Denominator is total relevant chunks in corpus.
    Returns None if total_relevant_in_corpus <= 0 (undefined for unanswerable queries).
    """
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    if total_relevant_in_corpus <= 0:
        return None

    top_k = binary_relevances[:k]
    relevant_count = sum(1 for r in top_k if r)
    return min(1.0, relevant_count / float(total_relevant_in_corpus))


def calculate_document_recall(
    retrieved_docs: List[str],
    relevant_docs: List[str],
    k: int,
) -> Optional[float]:
    """
    Document-level Recall@K:
    Fraction of ground-truth target documents represented in the top K chunks.
    Returns None if no relevant documents annotated (undefined for unanswerable queries).
    """
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    if not relevant_docs:
        return None

    norm_target = set(d.strip().lower() for d in relevant_docs)
    top_k_docs = retrieved_docs[:k]
    found_targets = set()
    for d in top_k_docs:
        d_lower = d.strip().lower()
        for t in norm_target:
            if t in d_lower or d_lower in t or Path_doc_equal(t, d_lower):
                found_targets.add(t)

    return len(found_targets) / float(len(norm_target))


def calculate_mrr(
    binary_relevances: List[bool],
    k: int,
) -> float:
    """
    Mean Reciprocal Rank (MRR@K):
    Reciprocal rank of the first relevant chunk in the top K.
    Returns 0.0 if no relevant chunk found.
    """
    if k <= 0:
        raise ValueError("k must be greater than 0.")
    for idx, is_rel in enumerate(binary_relevances[:k], start=1):
        if is_rel:
            return 1.0 / float(idx)
    return 0.0


def calculate_ndcg(
    grades: List[int],
    ideal_grades: List[int],
    k: int,
) -> Optional[float]:
    """
    Normalized Discounted Cumulative Gain (nDCG@K) using graded relevance.
    DCG@K = sum_{j=1..K} (2^grade_j - 1) / log2(j + 1)
    Returns None if ideal_grades contains no relevant items (undefined for negative queries).
    """
    if k <= 0:
        raise ValueError("k must be greater than 0.")

    def _dcg(g_list: List[int]) -> float:
        dcg_val = 0.0
        for idx, g in enumerate(g_list[:k], start=1):
            if g > 0:
                dcg_val += (math.pow(2, g) - 1.0) / math.log2(idx + 1)
        return dcg_val

    sorted_ideal = sorted(ideal_grades, reverse=True)
    ideal_dcg = _dcg(sorted_ideal)

    if ideal_dcg == 0.0:
        return None

    actual_dcg = _dcg(grades)
    return min(1.0, actual_dcg / ideal_dcg)


def evaluate_query_retrieval(
    question: EvaluationQuestion,
    retrieved_chunks: List[RetrievalChunk],
    total_relevant_in_corpus: Optional[int] = None,
    k_cutoffs: Optional[List[int]] = None,
) -> QueryRetrievalMetrics:
    """
    Evaluates retrieval quality for a single query across multiple K cutoffs.
    Distinguishes answerable queries from unanswerable negative controls.
    """
    cutoffs = k_cutoffs or [3, 5]
    gt = question.ground_truth
    is_answerable = gt.is_answerable

    # Compute grades for retrieved chunks
    grades = [compute_chunk_relevance_grade(c, gt) for c in retrieved_chunks]
    binary_relevances = [g >= 1 for g in grades]

    retrieved_docs = [c.document for c in retrieved_chunks]

    std_prec: Dict[int, Optional[float]] = {}
    obs_prec: Dict[int, Optional[float]] = {}
    ev_rec: Dict[int, Optional[float]] = {}
    chunk_rec: Dict[int, Optional[float]] = {}
    doc_rec: Dict[int, Optional[float]] = {}
    ndcg: Dict[int, Optional[float]] = {}

    if not is_answerable:
        # Negative control query: standard retrieval metrics are undefined or explicitly None
        for k in cutoffs:
            std_prec[k] = None
            obs_prec[k] = None
            ev_rec[k] = None
            chunk_rec[k] = None
            doc_rec[k] = None
            ndcg[k] = None
        mrr_val = None
        total_rel = 0
    else:
        # Answerable query
        if total_relevant_in_corpus is not None:
            total_rel = total_relevant_in_corpus
        else:
            total_rel = max(1, len(gt.evidence_passages) or len(gt.relevant_documents))

        grade2_count = len(gt.evidence_passages) if gt.evidence_passages else 1
        grade1_count = max(0, total_rel - grade2_count)
        ideal_grades = [2] * grade2_count + [1] * grade1_count

        for k in cutoffs:
            std_prec[k] = calculate_standard_precision(binary_relevances, k)
            obs_prec[k] = calculate_observed_precision(binary_relevances, k)
            ev_rec[k] = calculate_evidence_recovery(binary_relevances, total_rel, k)
            chunk_rec[k] = calculate_chunk_recall(binary_relevances, total_rel, k)
            doc_rec[k] = calculate_document_recall(retrieved_docs, gt.relevant_documents, k)
            ndcg[k] = calculate_ndcg(grades, ideal_grades, k)

        max_k = max(cutoffs)
        mrr_val = calculate_mrr(binary_relevances, max_k)

    return QueryRetrievalMetrics(
        query_id=question.id,
        split=question.split,
        is_answerable=is_answerable,
        retrieved_chunks_count=len(retrieved_chunks),
        relevant_chunks_in_corpus=total_rel,
        relevant_chunks_retrieved=sum(1 for r in binary_relevances if r),
        standard_precision_at_k=std_prec,
        observed_precision_at_k=obs_prec,
        relevant_evidence_recovery_at_k=ev_rec,
        chunk_recall_at_k=chunk_rec,
        doc_recall_at_k=doc_rec,
        mrr=mrr_val,
        ndcg_at_k=ndcg,
    )


def _compute_distribution(values: List[float]) -> MetricDistribution:
    """Computes mean, median, stddev, min, max for a series of values."""
    if not values:
        return MetricDistribution(mean=0.0, median=0.0, std=0.0, min=0.0, max=0.0)
    mean_val = float(statistics.mean(values))
    median_val = float(statistics.median(values))
    std_val = float(statistics.stdev(values)) if len(values) > 1 else 0.0
    min_val = float(min(values))
    max_val = float(max(values))
    return MetricDistribution(
        mean=round(mean_val, 4),
        median=round(median_val, 4),
        std=round(std_val, 4),
        min=round(min_val, 4),
        max=round(max_val, 4),
    )


def aggregate_retrieval_metrics(
    query_metrics: List[QueryRetrievalMetrics],
    k_cutoffs: Optional[List[int]] = None,
) -> AggregateRetrievalMetrics:
    """
    Macro-aggregates retrieval metrics.
    Excludes unanswerable queries from answerable Precision, Recall, MRR, and nDCG aggregates.
    Reports unanswerable negative controls separately under NegativeControlMetrics.
    """
    if not query_metrics:
        raise ValueError("Cannot aggregate empty query metrics list.")

    cutoffs = k_cutoffs or sorted(list(query_metrics[0].standard_precision_at_k.keys()))

    total_q = len(query_metrics)
    answerable_metrics = [q for q in query_metrics if q.is_answerable]
    unanswerable_metrics = [q for q in query_metrics if not q.is_answerable]

    ans_q = len(answerable_metrics)
    unans_q = len(unanswerable_metrics)

    mean_std_prec: Dict[int, float] = {}
    mean_obs_prec: Dict[int, float] = {}
    mean_ev_rec: Dict[int, float] = {}
    mean_chunk_rec: Dict[int, float] = {}
    mean_doc_rec: Dict[int, float] = {}
    mean_ndcg: Dict[int, float] = {}
    distributions: Dict[str, MetricDistribution] = {}

    if answerable_metrics:
        for k in cutoffs:
            std_p_vals = [
                q.standard_precision_at_k[k]
                for q in answerable_metrics
                if q.standard_precision_at_k[k] is not None
            ]
            mean_std_prec[k] = round(float(statistics.mean(std_p_vals)), 4) if std_p_vals else 0.0
            distributions[f"standard_precision@{k}"] = _compute_distribution(std_p_vals)

            obs_p_vals = [
                q.observed_precision_at_k[k]
                for q in answerable_metrics
                if q.observed_precision_at_k[k] is not None
            ]
            mean_obs_prec[k] = round(float(statistics.mean(obs_p_vals)), 4) if obs_p_vals else 0.0
            distributions[f"observed_precision@{k}"] = _compute_distribution(obs_p_vals)

            ev_rec_vals = [
                q.relevant_evidence_recovery_at_k[k]
                for q in answerable_metrics
                if q.relevant_evidence_recovery_at_k[k] is not None
            ]
            mean_ev_rec[k] = round(float(statistics.mean(ev_rec_vals)), 4) if ev_rec_vals else 0.0
            distributions[f"evidence_recovery@{k}"] = _compute_distribution(ev_rec_vals)

            chunk_rec_vals = [
                q.chunk_recall_at_k[k]
                for q in answerable_metrics
                if q.chunk_recall_at_k[k] is not None
            ]
            mean_chunk_rec[k] = round(float(statistics.mean(chunk_rec_vals)), 4) if chunk_rec_vals else 0.0
            distributions[f"chunk_recall@{k}"] = _compute_distribution(chunk_rec_vals)

            doc_rec_vals = [
                q.doc_recall_at_k[k]
                for q in answerable_metrics
                if q.doc_recall_at_k[k] is not None
            ]
            mean_doc_rec[k] = round(float(statistics.mean(doc_rec_vals)), 4) if doc_rec_vals else 0.0
            distributions[f"doc_recall@{k}"] = _compute_distribution(doc_rec_vals)

            ndcg_vals = [
                q.ndcg_at_k[k]
                for q in answerable_metrics
                if q.ndcg_at_k[k] is not None
            ]
            mean_ndcg[k] = round(float(statistics.mean(ndcg_vals)), 4) if ndcg_vals else 0.0
            distributions[f"ndcg@{k}"] = _compute_distribution(ndcg_vals)

        mrr_vals = [q.mrr for q in answerable_metrics if q.mrr is not None]
        mean_mrr = round(float(statistics.mean(mrr_vals)), 4) if mrr_vals else 0.0
        distributions["mrr"] = _compute_distribution(mrr_vals)
    else:
        for k in cutoffs:
            mean_std_prec[k] = 0.0
            mean_obs_prec[k] = 0.0
            mean_ev_rec[k] = 0.0
            mean_chunk_rec[k] = 0.0
            mean_doc_rec[k] = 0.0
            mean_ndcg[k] = 0.0
        mean_mrr = 0.0

    # Negative controls reporting
    neg_controls: Optional[NegativeControlMetrics] = None
    if unanswerable_metrics:
        empty_count = sum(1 for q in unanswerable_metrics if q.retrieved_chunks_count == 0)
        empty_rate = round(empty_count / float(unans_q), 4)

        fpr_at_k: Dict[int, float] = {}
        for k in cutoffs:
            fp_count = sum(
                1 for q in unanswerable_metrics if q.retrieved_chunks_count > 0
            )
            fpr_at_k[k] = round(fp_count / float(unans_q), 4)

        mean_retrieved_unans = round(
            float(statistics.mean([q.retrieved_chunks_count for q in unanswerable_metrics])),
            4,
        )

        neg_controls = NegativeControlMetrics(
            total_unanswerable_queries=unans_q,
            empty_retrieval_count=empty_count,
            empty_retrieval_rate=empty_rate,
            retrieval_false_positive_rate_at_k=fpr_at_k,
            mean_retrieved_chunks_per_unanswerable_query=mean_retrieved_unans,
        )

    return AggregateRetrievalMetrics(
        total_queries=total_q,
        answerable_queries=ans_q,
        unanswerable_queries=unans_q,
        k_cutoffs=cutoffs,
        mean_standard_precision_at_k=mean_std_prec,
        mean_observed_precision_at_k=mean_obs_prec,
        mean_evidence_recovery_at_k=mean_ev_rec,
        mean_chunk_recall_at_k=mean_chunk_rec,
        mean_doc_recall_at_k=mean_doc_rec,
        mean_mrr=mean_mrr,
        mean_ndcg_at_k=mean_ndcg,
        distributions=distributions,
        negative_controls=neg_controls,
    )
