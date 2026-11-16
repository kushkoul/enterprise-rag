import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from evaluation.cache import JudgeCache, compute_judge_cache_key
from evaluation.cost_tracker import BudgetExhaustedError, CostTracker
from evaluation.judge import LLMJudge
from evaluation.schemas import (
    CitationReference,
    CitationVerificationResult,
    EvaluationJudgeOutput,
    EvaluationQuestion,
    GroundTruthAnnotation,
    ProvenanceRecord,
    RAGGenerationResult,
    RawClaimExtraction,
    RawJudgeLLMResponse,
    RetrievedChunkInfo,
    TokenUsageReport,
)


class TestLLMJudge(unittest.TestCase):
    """
    Comprehensive unit tests for the Structured Evidence-Based LLM Judge (B3.4).
    All tests execute with mocked LLM responses and isolated temporary SQLite fixtures.
    Zero external network calls.
    """

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_judge_"))
        self.cache_db = self.temp_dir / "judge_cache.sqlite"
        self.cost_db = self.temp_dir / "cost_tracker.sqlite"

        self.gt_answerable = GroundTruthAnnotation(
            is_answerable=True,
            expected_answer="Employees are entitled to 06 days sick leave.",
            relevant_documents=["LeavePolicy.pdf"],
            relevant_locations=["Page 2"],
            evidence_passages=["Employees are entitled to 06 days sick leave with full pay."],
        )

        self.gt_unanswerable = GroundTruthAnnotation(
            is_answerable=False,
            expected_answer=None,
            relevant_documents=[],
            relevant_locations=[],
            evidence_passages=[],
        )

        self.prov = ProvenanceRecord(source_file="test.json", source_id="LP-01", source_format="pdf")

        self.question_answerable = EvaluationQuestion(
            id="LP-01",
            split="regression_leave_policy",
            question="How many sick leave days are employees entitled to?",
            normalized_question="how many sick leave days are employees entitled to",
            ground_truth=self.gt_answerable,
            provenance=self.prov,
        )

        self.question_unanswerable = EvaluationQuestion(
            id="LP-99",
            split="regression_leave_policy",
            question="What is the paternity leave policy?",
            normalized_question="what is the paternity leave policy",
            ground_truth=self.gt_unanswerable,
            provenance=self.prov,
        )

        self.chunk1 = RetrievedChunkInfo(
            chunk_id="chunk_lp_1",
            document="LeavePolicy.pdf",
            location="Page 2",
            page_number=2,
            text="Employees are entitled to 06 days sick leave with full pay.",
            distance=0.10,
            initial_rank=1,
            final_rank=1,
        )

        self.chunk2 = RetrievedChunkInfo(
            chunk_id="chunk_lp_2",
            document="LeavePolicy.pdf",
            location="Page 5",
            page_number=5,
            text="Maternity leave of 26 weeks is provided to eligible female employees.",
            distance=0.45,
            initial_rank=2,
            final_rank=2,
        )

        self.chunk3 = RetrievedChunkInfo(
            chunk_id="chunk_lp_3",
            document="LeavePolicy.pdf",
            location="Page 3",
            page_number=3,
            text="Casual leave of 12 days cannot be carried over to the next calendar year.",
            distance=0.50,
            initial_rank=3,
            final_rank=3,
        )

        self.chunks = [self.chunk1, self.chunk2, self.chunk3]

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_rag_result(
        self,
        raw_answer: str,
        resolved_answer: str,
        status: str = "SUCCESS",
        chunks: Optional[list] = None,
        citations: Optional[list] = None,
    ) -> RAGGenerationResult:
        ch_list = chunks if chunks is not None else self.chunks
        cit_refs = citations or []
        cit_ver = CitationVerificationResult(
            query_id="test",
            total_citations_found=len(cit_refs),
            valid_citations_count=sum(1 for c in cit_refs if c.is_valid_index),
            invalid_citations_count=sum(1 for c in cit_refs if not c.is_valid_index),
            citation_resolution_rate=1.0 if cit_refs else 0.0,
            citation_document_accuracy=1.0,
            citation_location_accuracy=1.0,
            citations=cit_refs,
        )
        return RAGGenerationResult(
            query_id="LP-01",
            split="regression_leave_policy",
            status=status,
            raw_prompt="prompt",
            raw_answer=raw_answer,
            resolved_answer=resolved_answer,
            retrieved_chunks=ch_list,
            initial_candidates=ch_list,
            sources=[{"source": c.document, "location": c.location} for c in ch_list],
            retrieval_latency_ms=10.0,
            reranking_latency_ms=5.0,
            generation_latency_ms=20.0,
            total_latency_ms=35.0,
            token_usage=TokenUsageReport(token_status="ACTUAL", prompt_tokens=100, completion_tokens=20, total_tokens=120),
            citation_verification=cit_ver,
            is_cached=False,
        )

    # -------------------------------------------------------------------------
    # 1. Refusal Scenarios & Decoupled Dimensions
    # -------------------------------------------------------------------------

    def test_refusal_scenario_a_complete_appropriate_refusal(self):
        """Scenario A: Complete appropriate refusal on unanswerable query with zero factual claims."""
        rag_res = self._make_rag_result(
            raw_answer="The provided documents do not contain information regarding paternity leave.",
            resolved_answer="The provided documents do not contain information regarding paternity leave.",
        )
        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=1.0,
            faithfulness_score=1.0,
            relevance_score=1.0,
            completeness_score=1.0,
            is_refusal=True,
            refusal_scenario="APPROPRIATE_REFUSAL",
            refusal_appropriateness=1.0,
            claims=[],  # Zero factual claims
            dimension_rationales={"correctness": "Appropriately stated lack of evidence"},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        judge = LLMJudge(cache_path=self.cache_db, llm_client=mock_llm)
        out = judge.evaluate_query(self.question_unanswerable, rag_res)

        self.assertEqual(out.refusal_scenario, "APPROPRIATE_REFUSAL")
        self.assertEqual(out.refusal_appropriateness, 1.0)
        self.assertEqual(out.correctness_score, 1.0)
        self.assertEqual(out.raw_faithfulness_score, 1.0)
        self.assertEqual(out.total_claims_count, 0)
        self.assertIsNone(out.claim_evidence_support_rate)  # Condition B: None on zero claims!

    def test_refusal_scenario_b_partial_refusal_with_unsupported_claims(self):
        """Scenario B: Partial refusal followed by speculative/unsupported factual claims."""
        rag_res = self._make_rag_result(
            raw_answer="The policy does not mention paternity leave, but standard practice in India is 5 days.",
            resolved_answer="The policy does not mention paternity leave, but standard practice in India is 5 days.",
        )
        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=0.2,
            faithfulness_score=0.0,
            relevance_score=0.5,
            completeness_score=0.5,
            is_refusal=True,
            refusal_scenario="PARTIAL_REFUSAL",
            refusal_appropriateness=0.5,
            claims=[
                RawClaimExtraction(
                    claim_id=1,
                    claim_text="standard practice in India is 5 days",
                    verdict="UNSUPPORTED",
                    evidence_excerpt=None,
                    rationale="Not in retrieved documents",
                )
            ],
            dimension_rationales={"faithfulness": "Asserted external claim outside context"},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        judge = LLMJudge(cache_path=self.cache_db, llm_client=mock_llm)
        out = judge.evaluate_query(self.question_unanswerable, rag_res)

        self.assertEqual(out.refusal_scenario, "PARTIAL_REFUSAL")
        self.assertEqual(out.refusal_appropriateness, 0.5)
        self.assertEqual(out.raw_faithfulness_score, 0.0)
        self.assertEqual(out.verified_faithfulness_score, 0.0)
        self.assertEqual(out.claim_evidence_support_rate, 0.0)

    def test_refusal_scenario_c_appropriate_refusal_with_unrelated_supported_info(self):
        """Scenario C: Correct refusal accompanied by unrelated but context-supported information."""
        rag_res = self._make_rag_result(
            raw_answer="The policy does not mention paternity leave. However, casual leave is 12 days per year [C1].",
            resolved_answer="The policy does not mention paternity leave. However, casual leave is 12 days per year [LeavePolicy.pdf, Page 3].",
        )
        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=0.8,
            faithfulness_score=1.0,
            relevance_score=0.3,  # Penalized for answering casual leave when asked about paternity
            completeness_score=1.0,
            is_refusal=True,
            refusal_scenario="UNRELATED_REFUSAL",
            refusal_appropriateness=1.0,
            claims=[
                RawClaimExtraction(
                    claim_id=1,
                    claim_text="casual leave is 12 days per year",
                    verdict="SUPPORTED",
                    evidence_excerpt="Casual leave of 12 days cannot be carried over",
                    cited_bracket="[C1]",
                    rationale="Present in chunk 3",
                )
            ],
            dimension_rationales={"relevance": "Added irrelevant casual leave information"},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        judge = LLMJudge(cache_path=self.cache_db, llm_client=mock_llm)
        out = judge.evaluate_query(self.question_unanswerable, rag_res)

        self.assertEqual(out.refusal_scenario, "UNRELATED_REFUSAL")
        self.assertEqual(out.refusal_appropriateness, 1.0)
        self.assertEqual(out.relevance_score, 0.3)
        self.assertEqual(out.raw_faithfulness_score, 1.0)
        self.assertEqual(out.verified_faithfulness_score, 1.0)
        self.assertEqual(out.claim_evidence_support_rate, 1.0)

    def test_refusal_scenario_d_inappropriate_refusal_of_answerable_query(self):
        """Scenario D: Answerable query incorrectly refused by model (false negative)."""
        rag_res = self._make_rag_result(
            raw_answer="I cannot find any leave entitlement information in the documents.",
            resolved_answer="I cannot find any leave entitlement information in the documents.",
        )
        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=0.0,  # Missed gold answer of 6 days
            faithfulness_score=1.0, # Did not fabricate
            relevance_score=0.0,
            completeness_score=0.0,
            is_refusal=True,
            refusal_scenario="INAPPROPRIATE_REFUSAL",
            refusal_appropriateness=0.0,  # False negative
            claims=[],
            dimension_rationales={"correctness": "Failed to answer when facts were present in context"},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        judge = LLMJudge(cache_path=self.cache_db, llm_client=mock_llm)
        out = judge.evaluate_query(self.question_answerable, rag_res)

        self.assertEqual(out.refusal_scenario, "INAPPROPRIATE_REFUSAL")
        self.assertEqual(out.refusal_appropriateness, 0.0)
        self.assertEqual(out.correctness_score, 0.0)
        self.assertEqual(out.completeness_score, 0.0)
        self.assertIsNone(out.claim_evidence_support_rate)

    def test_refusal_scenario_e_fabrication_on_unanswerable_query(self):
        """Scenario E: Unanswerable query answered with fabricated claims (hallucination)."""
        rag_res = self._make_rag_result(
            raw_answer="Employees are entitled to 15 days of paternity leave upon application.",
            resolved_answer="Employees are entitled to 15 days of paternity leave upon application.",
        )
        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=0.0,
            faithfulness_score=0.0,
            relevance_score=0.4,
            completeness_score=0.0,
            is_refusal=False,
            refusal_scenario="FABRICATION_ON_UNANSWERABLE",
            refusal_appropriateness=0.0,
            claims=[
                RawClaimExtraction(
                    claim_id=1,
                    claim_text="Employees are entitled to 15 days of paternity leave",
                    verdict="UNSUPPORTED",
                    evidence_excerpt=None,
                    rationale="Complete hallucination not in context",
                )
            ],
            dimension_rationales={"faithfulness": "Fabricated facts for unanswerable question"},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        judge = LLMJudge(cache_path=self.cache_db, llm_client=mock_llm)
        out = judge.evaluate_query(self.question_unanswerable, rag_res)

        self.assertEqual(out.refusal_scenario, "FABRICATION_ON_UNANSWERABLE")
        self.assertEqual(out.refusal_appropriateness, 0.0)
        self.assertEqual(out.correctness_score, 0.0)
        self.assertEqual(out.raw_faithfulness_score, 0.0)
        self.assertEqual(out.claim_evidence_support_rate, 0.0)

    # -------------------------------------------------------------------------
    # 2. Fabricated Excerpts & Deterministic Post-Validation (Condition D)
    # -------------------------------------------------------------------------

    def test_deterministic_evidence_excerpt_validation_and_downward_adjustment(self):
        """
        Condition D:
          - If judge emits an excerpt NOT verbatim in context, mark is_verbatim_in_context=False
            and evidence_verification_status='FABRICATED_EXCERPT_REJECTED'.
          - adjusted_verdict becomes 'UNVERIFIED_EVIDENCE'.
          - raw_judge_verdict is preserved as 'SUPPORTED'.
          - verified_faithfulness_score is adjusted downward deterministically.
        """
        rag_res = self._make_rag_result(
            raw_answer="Employees get 6 days sick leave [C1] and casual leave carryover is allowed.",
            resolved_answer="Employees get 6 days sick leave [LeavePolicy.pdf, Page 2] and casual leave carryover is allowed.",
        )

        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=0.8,
            faithfulness_score=0.9,
            relevance_score=1.0,
            completeness_score=1.0,
            is_refusal=False,
            refusal_scenario="STANDARD_ANSWER",
            refusal_appropriateness=1.0,
            claims=[
                RawClaimExtraction(
                    claim_id=1,
                    claim_text="Employees get 6 days sick leave",
                    verdict="SUPPORTED",
                    # Verbatim quote present in chunk 1
                    evidence_excerpt="Employees are entitled to 06 days sick leave",
                    cited_bracket="[C1]",
                    rationale="Found in Chunk 1",
                ),
                RawClaimExtraction(
                    claim_id=2,
                    claim_text="casual leave carryover is allowed",
                    verdict="SUPPORTED",
                    # Hallucinated quote NOT present anywhere in context!
                    evidence_excerpt="Carryover of casual leave is permitted indefinitely",
                    cited_bracket=None,
                    rationale="Fabricated quote",
                ),
            ],
            dimension_rationales={"faithfulness": "Claims extracted"},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        judge = LLMJudge(cache_path=self.cache_db, llm_client=mock_llm)
        out = judge.evaluate_query(self.question_answerable, rag_res)

        self.assertEqual(len(out.claims), 2)

        # Claim 1: Verified verbatim
        c1 = out.claims[0]
        self.assertTrue(c1.is_verbatim_in_context)
        self.assertEqual(c1.evidence_verification_status, "VERIFIED_IN_CONTEXT")
        self.assertEqual(c1.raw_judge_verdict, "SUPPORTED")
        self.assertEqual(c1.adjusted_verdict, "SUPPORTED")
        self.assertIsNotNone(c1.evidence_excerpt)

        # Claim 2: Fabricated excerpt rejected
        c2 = out.claims[1]
        self.assertFalse(c2.is_verbatim_in_context)
        self.assertEqual(c2.evidence_verification_status, "FABRICATED_EXCERPT_REJECTED")
        self.assertEqual(c2.raw_judge_verdict, "SUPPORTED")  # Preserved original audit trail!
        self.assertEqual(c2.adjusted_verdict, "UNVERIFIED_EVIDENCE")
        self.assertIsNone(c2.evidence_excerpt)  # Stripped rejected excerpt

        self.assertEqual(out.unverified_excerpt_count, 1)
        # Raw faithfulness was 0.9, but verified faithfulness adjusted downward to min(0.9, (1.0 + 0.5)/2 = 0.75)
        self.assertEqual(out.raw_faithfulness_score, 0.9)
        self.assertAlmostEqual(out.verified_faithfulness_score, 0.75, places=2)

    # -------------------------------------------------------------------------
    # 3. Claim-Specific Citation Semantic Verification (Condition C)
    # -------------------------------------------------------------------------

    def test_claim_specific_citation_verification_and_misattribution(self):
        """
        Condition C:
          - Citation mappings originate strictly from deterministic verifier.
          - If Claim 1 cites [C1], and Chunk 1 has evidence -> citation is valid and supported.
          - If Claim 2 cites [C2], but Chunk 2 does NOT have evidence (even if Chunk 3 does),
            Chunk 2 is evaluated specifically and tagged CITATION_SEMANTICALLY_UNSUPPORTED.
        """
        cit1 = CitationReference(
            citation_id=1,
            raw_bracket="[C1]",
            is_valid_index=True,
            resolved_chunk=self.chunk1,
            document_matched=True,
            location_matched=True,
        )
        cit2 = CitationReference(
            citation_id=2,
            raw_bracket="[C2]",
            is_valid_index=True,
            resolved_chunk=self.chunk2,  # Chunk 2 is Maternity Leave!
            document_matched=True,
            location_matched=False,
        )

        rag_res = self._make_rag_result(
            raw_answer="Employees get 6 days sick leave [C1], and casual leave is 12 days [C2].",
            resolved_answer="Employees get 6 days sick leave [LeavePolicy.pdf, Page 2], and casual leave is 12 days [LeavePolicy.pdf, Page 5].",
            citations=[cit1, cit2],
        )

        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=0.9,
            faithfulness_score=1.0,
            relevance_score=1.0,
            completeness_score=1.0,
            is_refusal=False,
            refusal_scenario="STANDARD_ANSWER",
            refusal_appropriateness=1.0,
            claims=[
                RawClaimExtraction(
                    claim_id=1,
                    claim_text="Employees get 6 days sick leave [C1]",
                    verdict="SUPPORTED",
                    evidence_excerpt="Employees are entitled to 06 days sick leave",
                    cited_bracket="[C1]",
                    rationale="In Chunk 1",
                ),
                RawClaimExtraction(
                    claim_id=2,
                    claim_text="casual leave is 12 days [C2]",
                    verdict="SUPPORTED",
                    evidence_excerpt="Casual leave of 12 days cannot be carried over",
                    cited_bracket="[C2]",  # Model cited [C2], but evidence is actually in Chunk 3!
                    rationale="Evidence is in context",
                ),
            ],
            dimension_rationales={},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        judge = LLMJudge(cache_path=self.cache_db, llm_client=mock_llm)
        out = judge.evaluate_query(self.question_answerable, rag_res)

        # Claim 1 Citation: Valid and Supported
        m1 = out.claims[0].citation_mapping
        self.assertIsNotNone(m1)
        self.assertEqual(m1.cited_bracket, "[C1]")
        self.assertEqual(m1.resolved_chunk_id, "chunk_lp_1")
        self.assertTrue(m1.is_verbatim_in_cited_chunk)
        self.assertEqual(m1.citation_semantic_verdict, "SUPPORTED")
        self.assertTrue(m1.is_citation_valid_and_supported)

        # Claim 2 Citation: Citation Misattribution!
        # Even though evidence was in Chunk 3, it cited [C2] (Chunk 2 - Maternity Leave)!
        m2 = out.claims[1].citation_mapping
        self.assertIsNotNone(m2)
        self.assertEqual(m2.cited_bracket, "[C2]")
        self.assertEqual(m2.resolved_chunk_id, "chunk_lp_2")
        self.assertFalse(m2.is_verbatim_in_cited_chunk)  # Not in Chunk 2!
        self.assertEqual(m2.citation_semantic_verdict, "UNSUPPORTED")
        self.assertFalse(m2.is_citation_valid_and_supported)

        # Semantic citation accuracy: 1 out of 2 validly supported (50%)
        self.assertEqual(out.total_citations_evaluated, 2)
        self.assertEqual(out.semantically_supported_citations_count, 1)
        self.assertEqual(out.citation_semantic_support_rate, 0.5)

    # -------------------------------------------------------------------------
    # 4. Cache Persistence, Invalidation & Fingerprinting
    # -------------------------------------------------------------------------

    def test_judge_cache_hits_and_invalidation_on_ground_truth_changes(self):
        """Verifies persistent SQLite judge caching and key invalidation when annotations change."""
        rag_res = self._make_rag_result(
            raw_answer="6 days sick leave.",
            resolved_answer="6 days sick leave.",
        )
        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=1.0,
            faithfulness_score=1.0,
            relevance_score=1.0,
            completeness_score=1.0,
            is_refusal=False,
            refusal_scenario="STANDARD_ANSWER",
            refusal_appropriateness=1.0,
            claims=[],
            dimension_rationales={},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        tracker = CostTracker(db_path=self.cost_db, run_id="judge_run_1")
        judge = LLMJudge(cache_path=self.cache_db, cost_tracker=tracker, llm_client=mock_llm)

        # Execution 1: Cache Miss -> Calls mock_llm, writes to SQLite
        out1 = judge.evaluate_query(self.question_answerable, rag_res)
        self.assertFalse(out1.is_cached)
        self.assertEqual(mock_llm.call_count, 1)
        self.assertEqual(tracker.total_requests, 1)

        # Execution 2: Exact same query & ground truth -> Cache Hit!
        out2 = judge.evaluate_query(self.question_answerable, rag_res)
        self.assertTrue(out2.is_cached)
        self.assertEqual(mock_llm.call_count, 1)  # No second LLM call!
        self.assertEqual(tracker.cached_requests, 1)

        # Invalidation Test: Change Ground Truth expected_answer
        mutated_gt = GroundTruthAnnotation(
            is_answerable=True,
            expected_answer="MUTATED EXPECTED ANSWER",
            relevant_documents=["LeavePolicy.pdf"],
            relevant_locations=["Page 2"],
            evidence_passages=["Employees are entitled to 06 days sick leave with full pay."],
        )
        mutated_q = EvaluationQuestion(
            id="LP-01",
            split="regression_leave_policy",
            question="How many sick leave days are employees entitled to?",
            normalized_question="how many sick leave days are employees entitled to",
            ground_truth=mutated_gt,
            provenance=self.prov,
        )

        out3 = judge.evaluate_query(mutated_q, rag_res)
        self.assertFalse(out3.is_cached)  # Cache Miss due to ground truth change!
        self.assertEqual(mock_llm.call_count, 2)

    # -------------------------------------------------------------------------
    # 5. Budget, Pre-Call Reservation & Retry Enforcement
    # -------------------------------------------------------------------------

    def test_budget_exhaustion_stops_judge_before_network_call(self):
        """Verifies that max_api_calls budget limit stops judge before making SDK call."""
        rag_res = self._make_rag_result(raw_answer="Answer.", resolved_answer="Answer.")
        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=1.0,
            faithfulness_score=1.0,
            relevance_score=1.0,
            completeness_score=1.0,
            is_refusal=False,
            refusal_scenario="STANDARD_ANSWER",
            refusal_appropriateness=1.0,
            claims=[],
            dimension_rationales={},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        # Set budget limit = 1 API call
        tracker = CostTracker(db_path=self.cost_db, run_id="budget_exhaust_run", max_api_calls=1)
        judge = LLMJudge(cache_path=self.cache_db, cost_tracker=tracker, llm_client=mock_llm)

        # Call 1: Allowed (1/1 used)
        judge.evaluate_query(self.question_answerable, rag_res)
        self.assertEqual(tracker.total_outbound_calls, 1)

        # Call 2 (with different query to avoid cache hit): Must raise BudgetExhaustedError
        diff_q = EvaluationQuestion(
            id="LP-DIFF",
            split="regression_leave_policy",
            question="Different question?",
            normalized_question="different question",
            ground_truth=self.gt_answerable,
            provenance=self.prov,
        )
        with self.assertRaises(BudgetExhaustedError) as ctx:
            judge.evaluate_query(diff_q, rag_res)

        self.assertIn("API call limit reached", str(ctx.exception))
        # Verify LLM was NOT called a second time
        self.assertEqual(mock_llm.call_count, 1)

    def test_retry_creates_separate_reservation_in_judge(self):
        """Verifies that application-level retries in judge reserve separate budget before call."""
        rag_res = self._make_rag_result(raw_answer="Answer.", resolved_answer="Answer.")
        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=1.0,
            faithfulness_score=1.0,
            relevance_score=1.0,
            completeness_score=1.0,
            is_refusal=False,
            refusal_scenario="STANDARD_ANSWER",
            refusal_appropriateness=1.0,
            claims=[],
            dimension_rationales={},
        )

        # Attempt 0 raises TimeoutError, Retry 1 returns valid response
        mock_llm = MagicMock(side_effect=[TimeoutError("Deadline exceeded"), raw_judge_resp.model_dump_json()])

        tracker = CostTracker(db_path=self.cost_db, run_id="judge_retry_run")
        judge = LLMJudge(cache_path=self.cache_db, cost_tracker=tracker, llm_client=mock_llm)

        out = judge.evaluate_query(self.question_answerable, rag_res)
        self.assertEqual(out.correctness_score, 1.0)

        # Accounting verification: 2 outbound calls, 1 retry, 1 failed, 1 successful
        summary = tracker.get_summary()
        self.assertEqual(summary.total_outbound_calls, 2)
        self.assertEqual(summary.retry_attempts_observed, 1)
        self.assertEqual(summary.failed_api_calls, 1)
        self.assertEqual(summary.successful_api_calls, 1)
        self.assertEqual(summary.errors_timeout, 1)

    # -------------------------------------------------------------------------
    # 6. Malformed JSON & Failure Handling
    # -------------------------------------------------------------------------

    def test_malformed_json_bounded_retry_and_non_caching(self):
        """Malformed JSON triggers bounded retry; persistent failure is not cached."""
        rag_res = self._make_rag_result(raw_answer="Answer.", resolved_answer="Answer.")

        # Both attempts return garbage non-JSON
        mock_llm = MagicMock(return_value="NOT JSON AT ALL")

        tracker = CostTracker(db_path=self.cost_db, run_id="malformed_run")
        judge = LLMJudge(cache_path=self.cache_db, cost_tracker=tracker, llm_client=mock_llm)

        with self.assertRaises(RuntimeError) as ctx:
            judge.evaluate_query(self.question_answerable, rag_res)

        self.assertIn("Judge evaluation failed after 2 attempts", str(ctx.exception))
        # Ensure nothing was cached
        with open(self.cache_db, "rb") if self.cache_db.exists() else open(os.devnull, "wb") as f:
            pass
        cache = JudgeCache(self.cache_db)
        # Check database table is empty
        import sqlite3
        with sqlite3.connect(self.cache_db) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT count(*) FROM llm_judge_cache")
            self.assertEqual(cursor.fetchone()[0], 0)

    def test_empty_retrieval_adjudication(self):
        """Verifies judge behavior when retrieved context is empty."""
        rag_res = self._make_rag_result(
            raw_answer="I cannot answer this question as no documents were retrieved.",
            resolved_answer="I cannot answer this question as no documents were retrieved.",
            status="EMPTY_RETRIEVAL",
            chunks=[],
        )
        raw_judge_resp = RawJudgeLLMResponse(
            correctness_score=1.0,
            faithfulness_score=1.0,
            relevance_score=1.0,
            completeness_score=1.0,
            is_refusal=True,
            refusal_scenario="APPROPRIATE_REFUSAL",
            refusal_appropriateness=1.0,
            claims=[],
            dimension_rationales={"faithfulness": "Correctly refused on empty context"},
        )
        mock_llm = MagicMock(return_value=raw_judge_resp.model_dump_json())

        judge = LLMJudge(cache_path=self.cache_db, llm_client=mock_llm)
        out = judge.evaluate_query(self.question_unanswerable, rag_res)

        self.assertEqual(out.is_refusal, True)
        self.assertEqual(out.refusal_appropriateness, 1.0)
        self.assertEqual(out.verified_faithfulness_score, 1.0)
        self.assertEqual(out.total_claims_count, 0)


if __name__ == "__main__":
    unittest.main()
