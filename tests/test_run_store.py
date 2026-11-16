import os
import tempfile
import time
import unittest
from pathlib import Path

from evaluation.run_store import (
    DuplicateReservationAttemptError,
    RunLockAcquisitionError,
    RunStore,
    StaleOwnerLockLostError,
    TerminalRunStateError,
)
from evaluation.schemas import ReservationStatus, RunStatus


class TestRunStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self.temp_dir.name) / "test_runs.db"
        self.store = RunStore(self.db_path)

    def tearDown(self):
        import gc
        gc.collect()
        self.temp_dir.cleanup()

    def test_atomic_initial_claim(self):
        """Tests that an unowned run can be initialized and claimed atomically."""
        run = self.store.init_run(
            run_id="run_01",
            mode="full",
            benchmark_split="combined",
            total_queries=5,
            config={"k": 5},
            config_fingerprint="cfg_01",
            dataset_fingerprint="ds_01",
        )
        self.assertEqual(run["status"], RunStatus.INITIALIZED.value)

        # Acquire lease
        acquired = self.store.acquire_or_takeover_lease(
            run_id="run_01",
            owner_token="token_abc",
            owner_pid=12345,
            owner_host="host_01",
            lease_duration=60.0,
        )
        self.assertTrue(acquired)

        updated_run = self.store.get_run("run_01")
        self.assertEqual(updated_run["status"], RunStatus.RUNNING.value)
        self.assertEqual(updated_run["owner_token"], "token_abc")
        self.assertEqual(updated_run["owner_pid"], 12345)
        self.assertGreater(updated_run["lease_expires_at"], time.time())

    def test_heartbeat_renewal_active_owner(self):
        """Tests that active owner renews lease with unexpired timestamp."""
        self.store.init_run("run_02", "full", "combined", 5, {}, "c", "d")
        self.store.acquire_or_takeover_lease("run_02", "token_1", 100, "host", 60.0)

        r1 = self.store.get_run("run_02")
        time.sleep(0.05)
        self.store.renew_lease_heartbeat("run_02", "token_1", lease_duration=60.0)
        r2 = self.store.get_run("run_02")

        self.assertGreaterEqual(r2["lease_expires_at"], r1["lease_expires_at"])
        self.assertNotEqual(r2["heartbeat_at"], r1["heartbeat_at"])

    def test_heartbeat_preserves_longer_pre_call_lease(self):
        """
        Critical invariant: Heartbeat renewal must NEVER shorten an existing longer lease.
        Simulates: Pre-call extension sets lease to now + 180s.
        A subsequent periodic heartbeat sets now + 60s.
        Lease expiry must remain the maximum (now + 180s) and not decrease!
        """
        self.store.init_run("run_03", "full", "combined", 5, {}, "c", "d")
        self.store.acquire_or_takeover_lease("run_03", "token_1", 100, "host", 60.0)

        # Pre-call extension for a 120s timeout call + 60s buffer
        self.store.extend_lease_for_request("run_03", "token_1", timeout_seconds=120.0, buffer_seconds=60.0)
        extended_run = self.store.get_run("run_03")
        target_expiry = extended_run["lease_expires_at"]

        # Periodic heartbeat wakes up with shorter 60s duration
        self.store.renew_lease_heartbeat("run_03", "token_1", lease_duration=60.0)
        after_heartbeat_run = self.store.get_run("run_03")

        # Expiration must remain at least target_expiry (monotonic non-decreasing)
        self.assertGreaterEqual(after_heartbeat_run["lease_expires_at"], target_expiry)

    def test_expired_owner_cannot_renew_without_takeover(self):
        """Tests that an owner whose lease expired cannot renew via heartbeat."""
        self.store.init_run("run_04", "full", "combined", 5, {}, "c", "d")
        # Lease duration set to negative so it is already expired
        self.store.acquire_or_takeover_lease("run_04", "token_stale", 100, "host", lease_duration=-5.0)

        # Attempting heartbeat renewal on expired lease must fail
        with self.assertRaises(StaleOwnerLockLostError):
            self.store.renew_lease_heartbeat("run_04", "token_stale", lease_duration=60.0)

    def test_terminal_state_takeover_rejection(self):
        """Tests that COMPLETED, FAILED, and BUDGET_EXHAUSTED runs cannot be acquired or taken over."""
        for status in [RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.BUDGET_EXHAUSTED]:
            run_id = f"run_term_{status.value}"
            self.store.init_run(run_id, "full", "combined", 5, {}, "c", "d")
            self.store.acquire_or_takeover_lease(run_id, "tok1", 100, "host", 60.0)
            self.store.update_run_status(run_id, status.value, "tok1")

            with self.assertRaises(TerminalRunStateError):
                self.store.acquire_or_takeover_lease(run_id, "tok2", 200, "host", 60.0)

    def test_fenced_writes_reject_stale_owner(self):
        """Tests that checkpoint updates by a stale owner are rejected."""
        self.store.init_run("run_05", "full", "combined", 1, {}, "c", "d")
        self.store.init_query_checkpoints("run_05", ["Q01"])
        self.store.acquire_or_takeover_lease("run_05", "tok_valid", 100, "host", 60.0)

        # Fenced write with wrong token raises StaleOwnerLockLostError
        with self.assertRaises(StaleOwnerLockLostError):
            self.store.update_retrieval_checkpoint("run_05", "Q01", {"score": 1.0}, owner_token="tok_stale")

        # Fenced write with valid token succeeds
        self.store.update_retrieval_checkpoint("run_05", "Q01", {"score": 1.0}, owner_token="tok_valid")
        cp = self.store.get_checkpoint("run_05", "Q01")
        self.assertEqual(cp["stage_retrieval_completed"], 1)

    def test_two_phase_reservation_lifecycle(self):
        """Tests CLAIMED -> BUDGET_RESERVED -> CALL_STARTED -> COMMITTED."""
        self.store.init_run("run_06", "full", "combined", 1, {}, "c", "d")
        self.store.acquire_or_takeover_lease("run_06", "tok_1", 100, "host", 60.0)

        key = self.store.claim_reservation(
            run_id="run_06",
            query_id="Q01",
            stage="generation",
            attempt_number=0,
            model_name="gemini-2.5-flash",
            reserved_cost_usd=0.0016,
            owner_token="tok_1",
        )
        self.assertEqual(key, "run_06:Q01:generation:0")

        # Duplicate reservation attempt raises DuplicateReservationAttemptError
        with self.assertRaises(DuplicateReservationAttemptError):
            self.store.claim_reservation(
                run_id="run_06",
                query_id="Q01",
                stage="generation",
                attempt_number=0,
                model_name="gemini-2.5-flash",
                reserved_cost_usd=0.0016,
                owner_token="tok_1",
            )

        # Advance state
        self.store.mark_reservation_budget_reserved(key, "tok_1")
        self.store.mark_reservation_call_started(key, "tok_1")
        self.store.reconcile_reservation(key, ReservationStatus.COMMITTED.value, "tok_1")

        res_list = self.store.get_reservations("run_06")
        self.assertEqual(len(res_list), 1)
        self.assertEqual(res_list[0]["status"], ReservationStatus.COMMITTED.value)

    def test_conservative_crash_recovery(self):
        """Tests that uncompleted reservations are safely transitioned to FAILED_RETAINED on resume."""
        self.store.init_run("run_07", "full", "combined", 2, {}, "c", "d")
        self.store.acquire_or_takeover_lease("run_07", "tok_crashed", 100, "host", 60.0)

        k1 = self.store.claim_reservation("run_07", "Q01", "generation", 0, "model", 0.0016, "tok_crashed")
        k2 = self.store.claim_reservation("run_07", "Q02", "generation", 0, "model", 0.0016, "tok_crashed")
        self.store.mark_reservation_budget_reserved(k2, "tok_crashed")

        recovered = self.store.recover_unreconciled_reservations("run_07")
        self.assertEqual(recovered, 2)

        res_list = self.store.get_reservations("run_07")
        for r in res_list:
            self.assertEqual(r["status"], ReservationStatus.FAILED_RETAINED.value)


if __name__ == "__main__":
    unittest.main()
