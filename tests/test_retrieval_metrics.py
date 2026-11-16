import math
import unittest

from evaluation.retrieval_evaluator import (
    aggregate_retrieval_metrics,
    calculate_chunk_recall,
    calculate_document_recall,
    calculate_evidence_recovery,
    calculate_mrr,
    calculate_ndcg,
    calculate_observed_precision,
    calculate_standard_precision,
    compute_chunk_relevance_grade,
    evaluate_query_retrieval,
)
from evaluation.schemas import (
    EvaluationQuestion,
    GroundTruthAnnotation,
    ProvenanceRecord,
    RetrievalChunk,
)


class TestRetrievalMetrics(unittest.TestCase):
    """
    Exhaustive unit tests for deterministic retrieval metrics (B3.2).
    Includes manually verifiable test vectors and edge cases.
    """

    def test_standard_precision_vs_observed_precision_under_k(self):
        """
        Scenario: Only 2 chunks returned for K=5 cutoff, both are relevant.
        Manual Calculation:
          Standard P@5: 2 relevant / 5 fixed slots = 0.400
          Observed P@5: 2 relevant / 2 returned chunks = 1.000
        """
        relevances = [True, True]
        k = 5

        std_p = calculate_standard_precision(relevances, k)
        obs_p = calculate_observed_precision(relevances, k)

        self.assertAlmostEqual(std_p, 0.400, places=4)
        self.assertAlmostEqual(obs_p, 1.000, places=4)

    def test_standard_precision_with_non_relevant_chunks(self):
        """
        Scenario: 3 chunks returned for K=5 cutoff, 1 is relevant.
        Manual Calculation:
          Standard P@5: 1 / 5 = 0.200
          Observed P@5: 1 / 3 = 0.3333...
        """
        relevances = [True, False, False]
        k = 5

        std_p = calculate_standard_precision(relevances, k)
        obs_p = calculate_observed_precision(relevances, k)

        self.assertAlmostEqual(std_p, 0.200, places=4)
        self.assertAlmostEqual(obs_p, 1.0 / 3.0, places=4)

    def test_relevant_evidence_recovery_at_k_single_evidence(self):
        """
        Scenario: Single-evidence question (|R_chunks| = 1).
        5 chunks returned, rank 1 is relevant, ranks 2-5 are not.
        Manual Calculation:
          Denominator: min(K=5, |R|=1) = 1
          RelevantEvidenceRecovery@5: 1 / 1 = 1.000
          Standard Precision@5: 1 / 5 = 0.200
          Recall@5: 1 / 1 = 1.000
        """
        relevances = [True, False, False, False, False]
        total_rel_in_corpus = 1
        k = 5

        ev_rec = calculate_evidence_recovery(relevances, total_rel_in_corpus, k)
        std_p = calculate_standard_precision(relevances, k)
        rec = calculate_chunk_recall(relevances, total_rel_in_corpus, k)

        self.assertAlmostEqual(ev_rec, 1.000, places=4)
        self.assertAlmostEqual(std_p, 0.200, places=4)
        self.assertAlmostEqual(rec, 1.000, places=4)

    def test_relevant_evidence_recovery_at_k_multi_evidence(self):
        """
        Scenario: Multi-evidence question (|R_chunks| = 4 in corpus).
        At cutoff K=3, 2 relevant chunks are retrieved.
        Manual Calculation:
          Denominator: min(K=3, |R|=4) = 3
          RelevantEvidenceRecovery@3: 2 / 3 = 0.6667
          Standard Precision@3: 2 / 3 = 0.6667
          Chunk Recall@3: 2 / 4 = 0.5000
        """
        relevances = [True, True, False]
        total_rel_in_corpus = 4
        k = 3

        ev_rec = calculate_evidence_recovery(relevances, total_rel_in_corpus, k)
        std_p = calculate_standard_precision(relevances, k)
        rec = calculate_chunk_recall(relevances, total_rel_in_corpus, k)

        self.assertAlmostEqual(ev_rec, 2.0 / 3.0, places=4)
        self.assertAlmostEqual(std_p, 2.0 / 3.0, places=4)
        self.assertAlmostEqual(rec, 0.500, places=4)

    def test_mean_reciprocal_rank_calculation(self):
        """
        Scenario:
          Query 1 hit at rank 1 -> 1 / 1 = 1.000
          Query 2 hit at rank 2 -> 1 / 2 = 0.500
          Query 3 hit at rank 3 -> 1 / 3 = 0.3333
          Query 4 no hit in top 5 -> 0.000
        """
        mrr_1 = calculate_mrr([True, False, False], k=3)
        mrr_2 = calculate_mrr([False, True, False], k=3)
        mrr_3 = calculate_mrr([False, False, True], k=3)
        mrr_4 = calculate_mrr([False, False, False], k=3)

        self.assertAlmostEqual(mrr_1, 1.000, places=4)
        self.assertAlmostEqual(mrr_2, 0.500, places=4)
        self.assertAlmostEqual(mrr_3, 1.0 / 3.0, places=4)
        self.assertAlmostEqual(mrr_4, 0.000, places=4)

    def test_graded_ndcg_manual_calculation(self):
        """
        Scenario: Graded relevance calculation at K=3.
          Retrieved grades: [2, 0, 1]
          Ideal grades:     [2, 1, 0]
        Manual Calculation:
          DCG@3:
            rank 1: (2^2 - 1) / log2(1 + 1) = 3 / 1 = 3.0
            rank 2: (2^0 - 1) / log2(2 + 1) = 0 / 1.585 = 0.0
            rank 3: (2^1 - 1) / log2(3 + 1) = 1 / 2 = 0.5
            DCG@3 = 3.0 + 0.0 + 0.5 = 3.5

          IDCG@3:
            rank 1: (2^2 - 1) / log2(2) = 3 / 1 = 3.0
            rank 2: (2^1 - 1) / log2(3) = 1 / 1.584962500721156 = 0.6309297535714573
            rank 3: (2^0 - 1) / log2(4) = 0 / 2 = 0.0
            IDCG@3 = 3.0 + 0.6309297535714573 = 3.6309297535714573

          nDCG@3 = 3.5 / 3.6309297535714573 = 0.9639404...
        """
        grades = [2, 0, 1]
        ideal_grades = [2, 1, 0]
        k = 3

        expected_idcg = 3.0 + (1.0 / math.log2(3))
        expected_ndcg = 3.5 / expected_idcg

        computed_ndcg = calculate_ndcg(grades, ideal_grades, k)
        self.assertAlmostEqual(computed_ndcg, expected_ndcg, places=4)
        self.assertAlmostEqual(computed_ndcg, 0.9639, places=3)

    def test_graded_ndcg_perfect_and_zero_ranking(self):
        """Verifies boundary cases for nDCG."""
        # Perfect
        self.assertAlmostEqual(calculate_ndcg([2, 1, 0], [2, 1, 0], k=3), 1.000, places=4)
        # All zero retrieved
        self.assertAlmostEqual(calculate_ndcg([0, 0, 0], [2, 1, 0], k=3), 0.000, places=4)
        # Both ideal and actual are empty / zero -> undefined (None)
        self.assertIsNone(calculate_ndcg([0, 0, 0], [0, 0, 0], k=3))

    def test_unanswerable_query_metrics_are_undefined(self):
        """
        Recall, evidence recovery, doc recall, and nDCG are mathematically undefined
        when |R| = 0 (unanswerable / negative control questions).
        """
        self.assertIsNone(calculate_chunk_recall([False, False], total_relevant_in_corpus=0, k=3))
        self.assertIsNone(calculate_evidence_recovery([False, False], total_relevant_in_corpus=0, k=3))
        self.assertIsNone(calculate_document_recall(["Doc1.pdf"], relevant_docs=[], k=3))
        self.assertIsNone(calculate_ndcg([0, 0], ideal_grades=[], k=3))

    def test_empty_retrieval_for_answerable_and_unanswerable(self):
        """
        Verifies behavior of empty retrieval (|C| = 0):
        - For answerable queries: precision, recall, MRR, nDCG are 0.0 (penalized).
        - For unanswerable queries: standard retrieval metrics are None, but tracked as True Negative.
        """
        gt_ans = GroundTruthAnnotation(
            is_answerable=True,
            expected_answer="answer",
            relevant_documents=["Policy.pdf"],
            evidence_passages=["passage"],
        )
        gt_unans = GroundTruthAnnotation(
            is_answerable=False,
            expected_answer=None,
            relevant_documents=[],
            evidence_passages=[],
        )
        prov = ProvenanceRecord(source_file="test.json", source_id="Q-01")

        q_ans = EvaluationQuestion(
            id="Q-ANS", split="test", question="ans", normalized_question="ans",
            ground_truth=gt_ans, provenance=prov
        )
        q_unans = EvaluationQuestion(
            id="Q-UNANS", split="test", question="unans", normalized_question="unans",
            ground_truth=gt_unans, provenance=prov
        )

        m_ans = evaluate_query_retrieval(q_ans, retrieved_chunks=[], total_relevant_in_corpus=1, k_cutoffs=[3])
        self.assertEqual(m_ans.standard_precision_at_k[3], 0.0)
        self.assertEqual(m_ans.observed_precision_at_k[3], 0.0)
        self.assertEqual(m_ans.chunk_recall_at_k[3], 0.0)
        self.assertEqual(m_ans.mrr, 0.0)
        self.assertEqual(m_ans.ndcg_at_k[3], 0.0)

        m_unans = evaluate_query_retrieval(q_unans, retrieved_chunks=[], total_relevant_in_corpus=0, k_cutoffs=[3])
        self.assertIsNone(m_unans.standard_precision_at_k[3])
        self.assertIsNone(m_unans.chunk_recall_at_k[3])
        self.assertIsNone(m_unans.mrr)
        self.assertIsNone(m_unans.ndcg_at_k[3])

    def test_negative_controls_aggregation(self):
        """
        Verifies that unanswerable queries are segregated from answerable aggregates
        and properly reported under NegativeControlMetrics.
        """
        gt_ans = GroundTruthAnnotation(
            is_answerable=True,
            expected_answer="answer",
            relevant_documents=["Doc.pdf"],
            evidence_passages=["fact"],
        )
        gt_unans = GroundTruthAnnotation(
            is_answerable=False,
            expected_answer=None,
            relevant_documents=[],
            evidence_passages=[],
        )
        prov = ProvenanceRecord(source_file="test.json", source_id="T")

        q1 = EvaluationQuestion(id="Q1", split="test", question="q1", normalized_question="q1", ground_truth=gt_ans, provenance=prov)
        q2 = EvaluationQuestion(id="Q2", split="test", question="q2", normalized_question="q2", ground_truth=gt_ans, provenance=prov)
        q_neg1 = EvaluationQuestion(id="Q-NEG1", split="test", question="qn1", normalized_question="qn1", ground_truth=gt_unans, provenance=prov)
        q_neg2 = EvaluationQuestion(id="Q-NEG2", split="test", question="qn2", normalized_question="qn2", ground_truth=gt_unans, provenance=prov)

        c_rel = RetrievalChunk(document="Doc.pdf", text="contains fact text")
        c_irrel = RetrievalChunk(document="Random.pdf", text="random noise")

        # Q1: retrieved rel chunk -> P@3 = 1/3, Rec@3 = 1/1 = 1.0
        m1 = evaluate_query_retrieval(q1, [c_rel], total_relevant_in_corpus=1, k_cutoffs=[3])
        # Q2: retrieved rel chunk -> P@3 = 1/3, Rec@3 = 1/1 = 1.0
        m2 = evaluate_query_retrieval(q2, [c_rel], total_relevant_in_corpus=1, k_cutoffs=[3])
        # Q_NEG1: empty retrieval -> True Negative (0 chunks retrieved)
        m_neg1 = evaluate_query_retrieval(q_neg1, [], total_relevant_in_corpus=0, k_cutoffs=[3])
        # Q_NEG2: returned 1 irrelevant chunk -> False Positive at retrieval level
        m_neg2 = evaluate_query_retrieval(q_neg2, [c_irrel], total_relevant_in_corpus=0, k_cutoffs=[3])

        aggregate = aggregate_retrieval_metrics([m1, m2, m_neg1, m_neg2], k_cutoffs=[3])

        # Answerable queries = 2, Unanswerable = 2, Total = 4
        self.assertEqual(aggregate.total_queries, 4)
        self.assertEqual(aggregate.answerable_queries, 2)
        self.assertEqual(aggregate.unanswerable_queries, 2)

        # Primary metrics are strictly over the 2 answerable queries (NOT diluted by the 2 unanswerables)
        self.assertAlmostEqual(aggregate.mean_standard_precision_at_k[3], 1.0 / 3.0, places=3)
        self.assertAlmostEqual(aggregate.mean_chunk_recall_at_k[3], 1.0, places=3)

        # Negative controls
        self.assertIsNotNone(aggregate.negative_controls)
        neg = aggregate.negative_controls
        self.assertEqual(neg.total_unanswerable_queries, 2)
        self.assertEqual(neg.empty_retrieval_count, 1)
        self.assertAlmostEqual(neg.empty_retrieval_rate, 0.500, places=3)
        self.assertAlmostEqual(neg.retrieval_false_positive_rate_at_k[3], 0.500, places=3)
        self.assertAlmostEqual(neg.mean_retrieved_chunks_per_unanswerable_query, 0.500, places=3)

    def test_chunk_relevance_grade_assignment(self):
        """Verifies chunk relevance grade assignment (2, 1, 0)."""
        gt = GroundTruthAnnotation(
            is_answerable=True,
            expected_answer="6 days of sick leave",
            relevant_documents=["LeavePolicy.pdf"],
            relevant_locations=["Page 2"],
            evidence_passages=["06 days", "Sick Leave"],
        )

        # Chunk with doc match and evidence passage -> Grade 2
        chunk_grade2 = RetrievalChunk(
            document="LeavePolicy.pdf",
            text="Employees are entitled to Sick Leave of 06 days per annum.",
        )
        self.assertEqual(compute_chunk_relevance_grade(chunk_grade2, gt), 2)

        # Chunk with doc match but lacking verbatim evidence -> Grade 1
        chunk_grade1 = RetrievalChunk(
            document="LeavePolicy.pdf",
            text="General guidelines regarding annual work schedule.",
        )
        self.assertEqual(compute_chunk_relevance_grade(chunk_grade1, gt), 1)

        # Chunk with different document -> Grade 0
        chunk_grade0 = RetrievalChunk(
            document="FinanceSOP.pdf",
            text="Sick Leave is handled by HR department.",
        )
        self.assertEqual(compute_chunk_relevance_grade(chunk_grade0, gt), 0)

    def test_empty_retrieval_edge_case(self):
        """When 0 chunks are returned, all precision and ranking metrics must be 0."""
        empty_list = []
        k = 5
        self.assertEqual(calculate_standard_precision(empty_list, k), 0.0)
        self.assertEqual(calculate_observed_precision(empty_list, k), 0.0)
        self.assertEqual(calculate_mrr(empty_list, k), 0.0)
        self.assertEqual(calculate_ndcg([], [2, 1], k), 0.0)

    def test_document_recall_calculation(self):
        """Verifies multi-document recall."""
        relevant_docs = ["PolicyA.pdf", "PolicyB.docx"]
        retrieved_docs = ["PolicyA.pdf", "Other.txt", "Irrelevant.pdf"]

        # Only PolicyA found -> 1 / 2 = 0.500
        doc_rec = calculate_document_recall(retrieved_docs, relevant_docs, k=3)
        self.assertAlmostEqual(doc_rec, 0.500, places=4)

        # Both found
        retrieved_both = ["PolicyA.pdf", "PolicyB.docx", "Other.txt"]
        self.assertAlmostEqual(calculate_document_recall(retrieved_both, relevant_docs, k=3), 1.000, places=4)

    def test_macro_aggregation_calculation(self):
        """
        Verifies macro-aggregation over multiple queries.
        Query 1: P@3 = 3/3 = 1.000, MRR = 1.000
        Query 2: P@3 = 2/3 = 0.6667, MRR = 0.500
        Query 3: P@3 = 1/3 = 0.3333, MRR = 0.3333
        Expected Macro Mean P@3: (1.0 + 0.6667 + 0.3333) / 3 = 0.6667
        Expected Macro Median P@3: 0.6667
        Expected Macro Mean MRR: (1.0 + 0.5 + 0.3333) / 3 = 0.6111
        """
        gt = GroundTruthAnnotation(
            is_answerable=True,
            relevant_documents=["Doc1.pdf"],
            evidence_passages=["evidence"],
        )
        prov = ProvenanceRecord(source_file="test.json", source_id="T-01")

        q1 = EvaluationQuestion(
            id="T-01", split="test", question="q1", normalized_question="q1",
            ground_truth=gt, provenance=prov
        )
        q2 = EvaluationQuestion(
            id="T-02", split="test", question="q2", normalized_question="q2",
            ground_truth=gt, provenance=prov
        )
        q3 = EvaluationQuestion(
            id="T-03", split="test", question="q3", normalized_question="q3",
            ground_truth=gt, provenance=prov
        )

        c_rel = RetrievalChunk(document="Doc1.pdf", text="contains evidence text")
        c_irrel = RetrievalChunk(document="Other.pdf", text="irrelevant")

        m1 = evaluate_query_retrieval(q1, [c_rel, c_rel, c_rel], total_relevant_in_corpus=3, k_cutoffs=[3])
        m2 = evaluate_query_retrieval(q2, [c_irrel, c_rel, c_rel], total_relevant_in_corpus=3, k_cutoffs=[3])
        m3 = evaluate_query_retrieval(q3, [c_irrel, c_irrel, c_rel], total_relevant_in_corpus=3, k_cutoffs=[3])

        aggregate = aggregate_retrieval_metrics([m1, m2, m3], k_cutoffs=[3])

        self.assertEqual(aggregate.total_queries, 3)
        self.assertAlmostEqual(aggregate.mean_standard_precision_at_k[3], 2.0 / 3.0, places=3)
        self.assertAlmostEqual(aggregate.distributions["standard_precision@3"].median, 2.0 / 3.0, places=3)
        self.assertAlmostEqual(aggregate.mean_mrr, (1.0 + 0.5 + (1.0 / 3.0)) / 3.0, places=3)


if __name__ == "__main__":
    unittest.main()
