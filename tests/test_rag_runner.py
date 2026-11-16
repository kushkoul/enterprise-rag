import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from app.rag_service import RAGService
from evaluation.cost_tracker import BudgetExhaustedError, CostTracker
from evaluation.rag_runner import RAGEvaluationRunner
from evaluation.schemas import (
    EvaluationQuestion,
    GroundTruthAnnotation,
    ProvenanceRecord,
)
from evaluation.storage_isolation import create_isolated_chroma_store


class TestRAGRunner(unittest.TestCase):
    """
    Unit tests for RAGEvaluationRunner instrumentation, outcome classification,
    caching, and budget controls using mocked pipeline responses (B3.3).
    """

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_rag_runner_"))
        self.cache_db = self.temp_dir / "test_generation_cache.sqlite"
        self.chroma_dir = self.temp_dir / "chroma"
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        self.isolated_store = create_isolated_chroma_store(
            eval_dir=self.chroma_dir,
            collection_name="test_runner_collection",
        )

        with patch("app.rag_service.Embedder"), patch("app.rag_service.GeminiLLM"):
            self.service = RAGService(
                similarity_threshold=0.95,
                use_reranker=False,
                vector_store=self.isolated_store,
            )
            self.service.llm.model = "mock-gemini"

        self.gt = GroundTruthAnnotation(
            is_answerable=True,
            expected_answer="6 days sick leave",
            relevant_documents=["LeavePolicy.pdf"],
            relevant_locations=["Page 2"],
            evidence_passages=["06 days"],
        )
        self.question = EvaluationQuestion(
            id="Q-TEST-01",
            split="test_split",
            question="How many sick leave days are employees entitled to?",
            normalized_question="how many sick leave days are employees entitled to",
            ground_truth=self.gt,
            provenance=ProvenanceRecord(source_file="test.json", source_id="T-01"),
        )

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_success_outcome_and_both_citation_representations(self):
        """
        Verifies SUCCESS outcome, raw bracket answer retention, resolved answer,
        and complete chunk telemetry without duplicate retrieval.
        """
        self.service.hybrid_retriever.search = MagicMock(return_value={
            "documents": [["Employees are entitled to 06 days sick leave."]],
            "metadatas": [[{
                "chunk_id": "chunk_lp_1",
                "source": "LeavePolicy.pdf",
                "location": "Page 2",
                "page_number": 2,
            }]],
            "distances": [[0.12]],
        })

        self.service.llm.generate = MagicMock(
            return_value="Employees are entitled to 6 days [C1]."
        )

        runner = RAGEvaluationRunner(
            rag_service=self.service,
            cache_path=self.cache_db,
            cost_tracker=CostTracker(),
        )

        result = runner.run_query(self.question)

        self.assertEqual(result.status, "SUCCESS")
        self.assertFalse(result.is_cached)

        # Both citation representations verified
        self.assertEqual(result.raw_answer, "Employees are entitled to 6 days [C1].")
        self.assertEqual(
            result.resolved_answer,
            "Employees are entitled to 6 days [LeavePolicy.pdf, Page 2].",
        )

        # Chunk telemetry captured
        self.assertEqual(len(result.retrieved_chunks), 1)
        self.assertEqual(result.retrieved_chunks[0].chunk_id, "chunk_lp_1")
        self.assertEqual(result.retrieved_chunks[0].document, "LeavePolicy.pdf")
        self.assertEqual(result.retrieved_chunks[0].location, "Page 2")
        self.assertAlmostEqual(result.retrieved_chunks[0].distance, 0.12, places=2)

        # Citation verification attached
        self.assertIsNotNone(result.citation_verification)
        self.assertEqual(result.citation_verification.valid_citations_count, 1)

    def test_reranking_telemetry_capture(self):
        """Verifies that reranking captures initial vs final reranked candidate order."""
        self.service.use_reranker = True
        self.service.reranker = MagicMock()

        self.service.hybrid_retriever.search = MagicMock(return_value={
            "documents": [["Doc B text", "Doc A text"]],
            "metadatas": [[{"chunk_id": "b", "source": "B.pdf"}, {"chunk_id": "a", "source": "A.pdf"}]],
            "distances": [[0.30, 0.40]],
        })

        # Reranker inverts order
        self.service.reranker.rerank = MagicMock(return_value={
            "documents": [["Doc A text", "Doc B text"]],
            "metadatas": [[{"chunk_id": "a", "source": "A.pdf"}, {"chunk_id": "b", "source": "B.pdf"}]],
            "distances": [[0.10, 0.25]],
        })

        self.service.llm.generate = MagicMock(return_value="Answer [C1].")

        runner = RAGEvaluationRunner(
            rag_service=self.service,
            cache_path=self.cache_db,
        )

        result = runner.run_query(self.question)
        self.assertEqual(result.status, "SUCCESS")
        self.assertEqual(len(result.retrieved_chunks), 2)
        # Reranked top is A
        self.assertEqual(result.retrieved_chunks[0].chunk_id, "a")
        # Initial candidates top was B
        self.assertEqual(result.initial_candidates[0].chunk_id, "b")

    def test_threshold_refusal_outcome(self):
        """
        Verifies THRESHOLD_REFUSAL when minimum distance exceeds similarity_threshold (0.95).
        LLM must not be called.
        """
        self.service.hybrid_retriever.search = MagicMock(return_value={
            "documents": [["Low similarity text."]],
            "metadatas": [[{"chunk_id": "c1", "source": "Random.pdf"}]],
            "distances": [[1.45]],  # > 0.95
        })
        self.service.llm.generate = MagicMock()

        runner = RAGEvaluationRunner(
            rag_service=self.service,
            cache_path=self.cache_db,
        )

        result = runner.run_query(self.question)

        self.assertEqual(result.status, "THRESHOLD_REFUSAL")
        self.assertIn("could not find this information", result.resolved_answer)
        self.service.llm.generate.assert_not_called()

    def test_empty_retrieval_outcome(self):
        """
        Verifies EMPTY_RETRIEVAL when retriever returns 0 documents.
        LLM must not be called.
        """
        self.service.hybrid_retriever.search = MagicMock(return_value={
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        })
        self.service.llm.generate = MagicMock()

        runner = RAGEvaluationRunner(
            rag_service=self.service,
            cache_path=self.cache_db,
        )

        result = runner.run_query(self.question)

        self.assertEqual(result.status, "EMPTY_RETRIEVAL")
        self.assertIn("could not find this information", result.resolved_answer)
        self.service.llm.generate.assert_not_called()

    def test_api_failure_is_not_cached(self):
        """
        Verifies that transient API failures produce API_FAILURE status
        and are NEVER cached.
        """
        self.service.hybrid_retriever.search = MagicMock(return_value={
            "documents": [["Good text."]],
            "metadatas": [[{"chunk_id": "c1", "source": "Doc.pdf"}]],
            "distances": [[0.20]],
        })
        self.service.llm.generate = MagicMock(side_effect=RuntimeError("503 Service Unavailable"))

        runner = RAGEvaluationRunner(
            rag_service=self.service,
            cache_path=self.cache_db,
        )

        result = runner.run_query(self.question)

        self.assertEqual(result.status, "API_FAILURE")
        self.assertIn("503 Service Unavailable", result.error_message)

        # Ensure not stored in SQLite cache
        self.service.llm.generate = MagicMock(return_value="Recovered answer [C1].")
        second_result = runner.run_query(self.question)
        self.assertEqual(second_result.status, "SUCCESS")

    def test_caching_and_budget_guards(self):
        """
        Verifies that second invocation returns cached response without calling pipeline,
        and that cost tracker records a cache hit.
        """
        self.service.hybrid_retriever.search = MagicMock(return_value={
            "documents": [["Evidence chunk."]],
            "metadatas": [[{"chunk_id": "c1", "source": "LeavePolicy.pdf", "location": "Page 2"}]],
            "distances": [[0.10]],
        })
        self.service.llm.generate = MagicMock(return_value="Answer [C1].")

        tracker = CostTracker(max_api_calls=1)
        runner = RAGEvaluationRunner(
            rag_service=self.service,
            cache_path=self.cache_db,
            cost_tracker=tracker,
        )

        # Run 1: Fresh execution
        res1 = runner.run_query(self.question)
        self.assertEqual(res1.status, "SUCCESS")
        self.assertFalse(res1.is_cached)
        self.assertEqual(tracker.actual_api_calls, 1)

        # Run 2: Cache hit (must not call search or generate, and must not breach budget of 1 call)
        self.service.hybrid_retriever.search.reset_mock()
        self.service.llm.generate.reset_mock()

        res2 = runner.run_query(self.question)
        self.assertEqual(res2.status, "SUCCESS")
        self.assertTrue(res2.is_cached)
        self.service.hybrid_retriever.search.assert_not_called()
        self.service.llm.generate.assert_not_called()
        self.assertEqual(tracker.cached_requests, 1)

    def test_telemetry_capture_exception_cleanup(self):
        """
        Verifies that original RAGService methods are restored cleanly
        even if an unhandled exception is raised during pipeline execution.
        """
        from evaluation.rag_runner import EvaluationTelemetryCapture

        orig_search = self.service.hybrid_retriever.search
        orig_generate = self.service.llm.generate

        try:
            with EvaluationTelemetryCapture(self.service):
                self.assertTrue(getattr(self.service, "_evaluation_telemetry_active", False))
                # Intercepted functions are active
                self.assertNotEqual(self.service.hybrid_retriever.search, orig_search)
                raise RuntimeError("Simulated pipeline crash inside telemetry block")
        except RuntimeError:
            pass

        # Verifies that original methods were restored and active flag was reset
        self.assertEqual(self.service.hybrid_retriever.search, orig_search)
        self.assertEqual(self.service.llm.generate, orig_generate)
        self.assertFalse(getattr(self.service, "_evaluation_telemetry_active", False))

    def test_telemetry_capture_reentrancy_protection(self):
        """Verifies that nested or concurrent telemetry capture contexts are rejected."""
        from evaluation.rag_runner import EvaluationTelemetryCapture

        with EvaluationTelemetryCapture(self.service):
            # Attempting to nest another capture on same service must raise RuntimeError
            with self.assertRaises(RuntimeError) as ctx:
                with EvaluationTelemetryCapture(self.service):
                    pass
            self.assertIn("Concurrent or nested EvaluationTelemetryCapture context detected", str(ctx.exception))

    def test_repeated_sequential_queries_no_leakage(self):
        """
        Verifies that repeated sequential evaluation queries on the same runner
        cleanly capture distinct telemetry on each iteration without state leakage.
        """
        runner = RAGEvaluationRunner(rag_service=self.service)

        for i in range(1, 4):
            self.service.hybrid_retriever.search = MagicMock(return_value={
                "documents": [[f"Chunk text {i}"]],
                "metadatas": [[{"chunk_id": f"c_{i}", "source": f"Doc{i}.pdf"}]],
                "distances": [[0.10 * i]],
            })
            self.service.llm.generate = MagicMock(return_value=f"Answer {i} [C1].")

            q = EvaluationQuestion(
                id=f"Q-SEQ-{i}",
                split="test",
                question=f"Question {i}?",
                normalized_question=f"question {i}",
                ground_truth=self.gt,
                provenance=ProvenanceRecord(source_file="test.json", source_id=f"T-{i}"),
            )

            res = runner.run_query(q)
            self.assertEqual(res.status, "SUCCESS")
            self.assertEqual(res.retrieved_chunks[0].chunk_id, f"c_{i}")
            self.assertEqual(res.raw_answer, f"Answer {i} [C1].")
            self.assertFalse(getattr(self.service, "_evaluation_telemetry_active", False))

    def test_retry_creates_separate_reservation_and_retains_failed_reservation(self):
        """
        Verifies:
          1. Initial outbound call creates and persists a reservation.
          2. Application retry creates and persists a separate reservation before SDK call.
          3. Failed/timed-out attempt reservation is retained in SQLite even after retry succeeds.
          4. Retry does not overwrite or release previous request's reservation.
        """
        db_path = self.temp_dir / "retry_test.sqlite"
        pricing = {
            "mock-gemini": {
                "input_cost_per_million_tokens": 0.10,
                "output_cost_per_million_tokens": 0.40,
            }
        }
        tracker = CostTracker(
            run_id="retry_eval_run",
            db_path=db_path,
            pricing_config=pricing,
            conservative_tokens_per_call=4000,
        )

        self.service.llm.max_retries = 1
        self.service.hybrid_retriever.search = MagicMock(return_value={
            "documents": [["Evidence passage"]],
            "metadatas": [[{"chunk_id": "c1", "source": "Doc.pdf"}]],
            "distances": [[0.10]],
        })

        # Attempt 0 times out, Attempt 1 (Retry 1) succeeds with confirmed usage metadata
        mock_success = MagicMock()
        mock_success.text = "Recovered answer [C1]."
        mock_success.usage_metadata = MagicMock(
            prompt_token_count=1000,
            candidates_token_count=500,
            total_token_count=1500,
        )
        self.service.llm.generate = MagicMock(
            side_effect=[TimeoutError("Deadline exceeded"), mock_success]
        )

        runner = RAGEvaluationRunner(
            rag_service=self.service,
            cache_path=self.cache_db,
            cost_tracker=tracker,
        )

        result = runner.run_query(self.question)
        self.assertEqual(result.status, "SUCCESS")
        self.assertEqual(result.raw_answer, "Recovered answer [C1].")

        # Telemetry verification:
        summary = tracker.get_summary()
        self.assertEqual(summary.total_outbound_calls, 2)
        self.assertEqual(summary.retry_attempts_observed, 1)
        self.assertEqual(summary.failed_api_calls, 1)
        self.assertEqual(summary.successful_api_calls, 1)
        self.assertEqual(summary.errors_timeout, 1)

        # Single reservation cost = 4000 * 0.40 / 1e6 = $0.0016
        # Attempt 0 reserved $0.0016. Retry 1 reserved $0.0016 (total $0.0032).
        # On success, Retry 1's reservation was reconciled.
        # Attempt 0's reservation MUST REMAIN in reserved_cost_usd!
        self.assertAlmostEqual(summary.reserved_cost_usd, 0.0016, places=6)
        self.assertGreater(summary.effective_cost_usd, 0.0016)

    def test_retry_stops_when_outbound_call_budget_exhausted(self):
        """
        Verifies that when max_api_calls limit is reached by the initial call,
        an application-level retry is stopped by BudgetExhaustedError BEFORE making the SDK call.
        """
        tracker = CostTracker(max_api_calls=1)
        self.service.llm.max_retries = 2
        self.service.hybrid_retriever.search = MagicMock(return_value={
            "documents": [["Evidence passage"]],
            "metadatas": [[{"chunk_id": "c1", "source": "Doc.pdf"}]],
            "distances": [[0.10]],
        })
        self.service.llm.generate = MagicMock(side_effect=TimeoutError("Deadline exceeded"))

        runner = RAGEvaluationRunner(
            rag_service=self.service,
            cache_path=self.cache_db,
            cost_tracker=tracker,
        )

        with self.assertRaises(BudgetExhaustedError) as ctx:
            runner.run_query(self.question)

        self.assertIn("API call limit reached during retry", str(ctx.exception))
        # Initial call was made, retry was blocked before outbound invocation:
        self.assertEqual(tracker.total_outbound_calls, 1)
        self.assertEqual(tracker.retry_attempts_observed, 0)
        self.assertTrue(tracker.is_budget_exhausted)

    def test_retry_stops_when_combined_cost_budget_exhausted(self):
        """
        Verifies that combined outstanding reservation and committed cost prevent
        a retry from exceeding the configured cost ceiling.
        """
        pricing = {
            "mock-gemini": {
                "input_cost_per_million_tokens": 0.10,
                "output_cost_per_million_tokens": 0.40,
            }
        }
        # Budget allows only 1 reservation ($0.0016), limit set to $0.0020
        tracker = CostTracker(
            pricing_config=pricing,
            max_cost_usd=0.0020,
            conservative_tokens_per_call=4000,
        )
        self.service.llm.max_retries = 2
        self.service.hybrid_retriever.search = MagicMock(return_value={
            "documents": [["Evidence passage"]],
            "metadatas": [[{"chunk_id": "c1", "source": "Doc.pdf"}]],
            "distances": [[0.10]],
        })
        self.service.llm.generate = MagicMock(side_effect=TimeoutError("Deadline exceeded"))

        runner = RAGEvaluationRunner(
            rag_service=self.service,
            cache_path=self.cache_db,
            cost_tracker=tracker,
        )

        with self.assertRaises(BudgetExhaustedError) as ctx:
            runner.run_query(self.question)

        self.assertIn("Cost budget limit reached during retry", str(ctx.exception))
        # Initial call was made and reserved $0.0016; retry was blocked before second reservation:
        self.assertEqual(tracker.total_outbound_calls, 1)
        self.assertAlmostEqual(tracker.reserved_cost_usd, 0.0016, places=6)
        self.assertTrue(tracker.is_budget_exhausted)


if __name__ == "__main__":
    unittest.main()
