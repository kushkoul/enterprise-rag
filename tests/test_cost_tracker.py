from dataclasses import dataclass
import shutil
import tempfile
import unittest
from pathlib import Path

from evaluation.cost_tracker import BudgetExhaustedError, CostTracker


@dataclass
class MockUsageMetadata:
    prompt_token_count: int
    candidates_token_count: int
    total_token_count: int


class TestCostTracker(unittest.TestCase):
    """
    Tests conservative pre-call reservation, reconciliation, crash-safety,
    and budget guards for API calls and retries (B3.3).
    """

    def setUp(self):
        self.pricing = {
            "gemini-2.5-flash": {
                "input_cost_per_million_tokens": 0.10,
                "output_cost_per_million_tokens": 0.40,
            }
        }

    def test_pre_call_reservation_limits_api_calls(self):
        """Verifies that max_api_calls limit is strictly enforced before call execution."""
        tracker = CostTracker(max_api_calls=2)

        # Call 1: Allowed
        tracker.pre_call_reservation("gemini-2.5-flash")
        tracker.record_success("gemini-2.5-flash", None)

        # Call 2: Allowed
        tracker.pre_call_reservation("gemini-2.5-flash")
        tracker.record_success("gemini-2.5-flash", None)

        # Call 3: Exceeds limit -> Must raise BudgetExhaustedError
        with self.assertRaises(BudgetExhaustedError) as ctx:
            tracker.pre_call_reservation("gemini-2.5-flash")

        self.assertIn("API call limit reached", str(ctx.exception))
        self.assertTrue(tracker.is_budget_exhausted)

    def test_pre_call_reservation_limits_dollar_budget(self):
        """Verifies that conservative dollar ceiling stops execution before breach."""
        # Very low budget: $0.0001 (less than reservation cost of 4000 * 0.40 / 1e6 = $0.0016)
        tracker = CostTracker(
            pricing_config=self.pricing,
            max_cost_usd=0.0001,
            conservative_tokens_per_call=4000,
        )

        with self.assertRaises(BudgetExhaustedError) as ctx:
            tracker.pre_call_reservation("gemini-2.5-flash")

        self.assertIn("Cost budget limit reached", str(ctx.exception))
        self.assertTrue(tracker.is_budget_exhausted)

    def test_actual_token_reconciliation_and_accounting(self):
        """Verifies exact cost calculation from actual usage metadata and reservation release."""
        tracker = CostTracker(pricing_config=self.pricing)

        tracker.pre_call_reservation("gemini-2.5-flash")
        usage = MockUsageMetadata(prompt_token_count=1000, candidates_token_count=500, total_token_count=1500)
        report = tracker.record_success("gemini-2.5-flash", usage)

        self.assertEqual(report.token_status, "ACTUAL")
        self.assertEqual(report.prompt_tokens, 1000)
        self.assertEqual(report.completion_tokens, 500)

        # Manual math: (1000 / 1e6) * 0.10 + (500 / 1e6) * 0.40 = 0.00010 + 0.00020 = $0.00030
        self.assertAlmostEqual(report.cost_usd, 0.00030, places=6)
        self.assertEqual(report.cost_status, "ACTUAL")

        summary = tracker.get_summary()
        self.assertEqual(summary.actual_api_calls, 1)
        self.assertEqual(summary.total_outbound_calls, 1)
        self.assertEqual(summary.successful_api_calls, 1)
        self.assertEqual(summary.failed_api_calls, 0)
        self.assertEqual(summary.total_prompt_tokens, 1000)
        self.assertEqual(summary.total_completion_tokens, 500)
        self.assertAlmostEqual(summary.committed_cost_usd, 0.00030, places=6)
        # Reservation was released upon reconciliation to actual
        self.assertAlmostEqual(summary.reserved_cost_usd, 0.0, places=6)
        self.assertAlmostEqual(summary.effective_cost_usd, 0.00030, places=6)

    def test_missing_usage_metadata_handling_and_budget_protection(self):
        """
        Missing usage metadata must:
          - Mark actual usage and cost as UNAVAILABLE (no fabricated numbers).
          - Preserve the pre-call reservation to prevent budget leakage.
          - Enforce budget ceiling against unmeasured calls.
        """
        # Conservative reservation is 4000 tokens * 0.40 / 1e6 = $0.0016
        # Allow budget for exactly 1 call reservation: $0.0020
        tracker = CostTracker(
            pricing_config=self.pricing,
            max_cost_usd=0.0020,
            conservative_tokens_per_call=4000,
        )

        tracker.pre_call_reservation("gemini-2.5-flash")
        # Gemini returns response without usage metadata
        report = tracker.record_success("gemini-2.5-flash", None)

        self.assertEqual(report.token_status, "UNAVAILABLE")
        self.assertIsNone(report.prompt_tokens)
        self.assertIsNone(report.cost_usd)
        self.assertEqual(report.cost_status, "UNAVAILABLE")
        self.assertAlmostEqual(report.reserved_cost_usd, 0.0016, places=6)

        summary = tracker.get_summary()
        self.assertEqual(summary.unmeasured_calls, 1)
        self.assertAlmostEqual(summary.committed_cost_usd, 0.0, places=6)
        # Reservation MUST NOT be released when metadata is missing!
        self.assertAlmostEqual(summary.reserved_cost_usd, 0.0016, places=6)
        self.assertAlmostEqual(summary.effective_cost_usd, 0.0016, places=6)

        # Attempting a second call requires another $0.0016:
        # Effective spend ($0.0016) + next reservation ($0.0016) = $0.0032 > limit ($0.0020)
        with self.assertRaises(BudgetExhaustedError) as ctx:
            tracker.pre_call_reservation("gemini-2.5-flash")

        self.assertIn("Cost budget limit reached", str(ctx.exception))
        self.assertTrue(tracker.is_budget_exhausted)

    def test_crash_safe_reservation_persistence_across_process_restart(self):
        """
        Simulates process crash between pre_call_reservation() and reconcile_post_call().
        Verifies:
          - Outstanding reservations are persisted in SQLite before outbound network call.
          - Resuming the same run_id restores the pending reservation.
          - An interrupted request cannot release its reservation and allow the resumed
            run to exceed its original cost ceiling.
        """
        temp_dir = Path(tempfile.mkdtemp(prefix="test_crash_safe_"))
        db_path = temp_dir / "crash_test.sqlite"

        try:
            run_id = "crash_run_001"
            # Limit = $0.0025. Each reservation = $0.0016.
            tracker1 = CostTracker(
                run_id=run_id,
                db_path=db_path,
                pricing_config=self.pricing,
                max_cost_usd=0.0025,
                conservative_tokens_per_call=4000,
            )

            # Pre-call reservation made: $0.0016 reserved
            tracker1.pre_call_reservation("gemini-2.5-flash")
            self.assertAlmostEqual(tracker1.reserved_cost_usd, 0.0016, places=6)
            self.assertEqual(tracker1.total_outbound_calls, 1)

            # PROCESS CRASH SIMULATION:
            # The process crashes here before record_success() or reconcile_post_call() is called.
            del tracker1

            # Resume process with the same run_id and db_path:
            tracker2 = CostTracker(
                run_id=run_id,
                db_path=db_path,
                pricing_config=self.pricing,
                max_cost_usd=0.0025,
                conservative_tokens_per_call=4000,
            )

            # Verifies that outstanding reservation was restored from SQLite
            summary2 = tracker2.get_summary()
            self.assertEqual(summary2.total_outbound_calls, 1)
            self.assertAlmostEqual(summary2.committed_cost_usd, 0.0, places=6)
            self.assertAlmostEqual(summary2.reserved_cost_usd, 0.0016, places=6)
            self.assertAlmostEqual(summary2.effective_cost_usd, 0.0016, places=6)

            # Attempting another call in the resumed run:
            # Projected cost: $0.0016 (restored reservation) + $0.0016 = $0.0032 > $0.0025 limit!
            with self.assertRaises(BudgetExhaustedError) as ctx:
                tracker2.pre_call_reservation("gemini-2.5-flash")

            self.assertIn("Cost budget limit reached", str(ctx.exception))
            self.assertTrue(tracker2.is_budget_exhausted)

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_failed_requests_and_retries_consume_budget_and_stop_at_limit(self):
        """
        Verifies that:
          - Failed generation requests and retries consume outbound API-call slots.
          - Logical requests, outbound calls, observable retries, successes, and failures
            are clearly distinguished.
          - Repeated failures/retries cannot bypass --max-api-calls.
          - Retries are stopped immediately when the budget ceiling is reached.
        """
        tracker = CostTracker(max_api_calls=3)

        # Logical Request 1
        tracker.pre_call_reservation("gemini-2.5-flash")  # Outbound call 1
        self.assertEqual(tracker.total_generation_requests, 1)
        self.assertEqual(tracker.total_outbound_calls, 1)

        # Call 1 fails with 503
        tracker.record_failure(RuntimeError("503 Service Unavailable"))
        self.assertEqual(tracker.failed_api_calls, 1)

        # Retry 1 (application-level retry)
        tracker.record_retry_attempt("gemini-2.5-flash")   # Outbound call 2
        self.assertEqual(tracker.total_outbound_calls, 2)
        self.assertEqual(tracker.retry_attempts_observed, 1)

        # Retry 1 fails with Timeout
        tracker.record_failure(TimeoutError("Deadline exceeded"))
        self.assertEqual(tracker.failed_api_calls, 2)

        # Retry 2
        tracker.record_retry_attempt("gemini-2.5-flash")   # Outbound call 3 (Limit reached!)
        self.assertEqual(tracker.total_outbound_calls, 3)
        self.assertEqual(tracker.retry_attempts_observed, 2)

        # Retry 2 fails with 429
        tracker.record_failure(RuntimeError("429 ResourceExhausted"))
        self.assertEqual(tracker.failed_api_calls, 3)

        # Retry 3: Budget of 3 calls is now exhausted -> Must raise BudgetExhaustedError
        with self.assertRaises(BudgetExhaustedError) as ctx:
            tracker.record_retry_attempt("gemini-2.5-flash")

        self.assertIn("API call limit reached during retry", str(ctx.exception))
        self.assertTrue(tracker.is_budget_exhausted)

        # Verify summary distinguishes all categories cleanly:
        summary = tracker.get_summary()
        self.assertEqual(summary.total_generation_requests, 1)
        self.assertEqual(summary.total_outbound_calls, 3)
        self.assertEqual(summary.actual_api_calls, 3)
        self.assertEqual(summary.retry_attempts_observed, 2)
        self.assertEqual(summary.successful_api_calls, 0)
        self.assertEqual(summary.failed_api_calls, 3)
        self.assertEqual(summary.errors_5xx, 1)
        self.assertEqual(summary.errors_timeout, 1)
        self.assertEqual(summary.errors_429, 1)
        self.assertTrue(summary.is_budget_exhausted)

    def test_cache_hits_do_not_consume_api_call_slots(self):
        """Cache hits increment total requests and cached requests without consuming API call slots."""
        tracker = CostTracker(max_api_calls=1)

        tracker.record_cache_hit()
        tracker.record_cache_hit()

        # Should still be able to make 1 actual API call
        tracker.pre_call_reservation("gemini-2.5-flash")
        tracker.record_success("gemini-2.5-flash", None)

        summary = tracker.get_summary()
        self.assertEqual(summary.total_requests, 3)
        self.assertEqual(summary.cached_requests, 2)
        self.assertEqual(summary.actual_api_calls, 1)
        self.assertEqual(summary.total_outbound_calls, 1)

    def test_error_classification_accounting(self):
        """Verifies specific categorization of 429 rate limits, timeouts, and 5xx errors."""
        tracker = CostTracker()

        tracker.record_failure(RuntimeError("429 ResourceExhausted: rate limit exceeded"))
        tracker.record_failure(TimeoutError("Client timed out after 30 seconds"))
        tracker.record_failure(RuntimeError("503 ServerError: Service Unavailable"))
        tracker.record_failure(ValueError("Malformed parameter"))

        summary = tracker.get_summary()
        self.assertEqual(summary.failed_api_calls, 4)
        self.assertEqual(summary.errors_429, 1)
        self.assertEqual(summary.errors_timeout, 1)
        self.assertEqual(summary.errors_5xx, 1)
        self.assertEqual(summary.errors_other, 1)


if __name__ == "__main__":
    unittest.main()
