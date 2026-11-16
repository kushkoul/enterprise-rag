import json
import logging
import os
import platform
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evaluation.schemas import (
    FailureCategory,
    ReservationStatus,
    RunStatus,
)

logger = logging.getLogger(__name__)


class RunStoreError(Exception):
    """Base exception for RunStore errors."""
    pass


class TerminalRunStateError(RunStoreError):
    """Raised when attempting to acquire a lease or modify a terminal run."""
    pass


class StaleOwnerLockLostError(RunStoreError):
    """Raised when a fenced write fails because lease expired or was taken over."""
    pass


class DuplicateReservationAttemptError(RunStoreError):
    """Raised when an attempt key has already been reserved."""
    pass


class RunLockAcquisitionError(RunStoreError):
    """Raised when an active lease cannot be acquired or taken over."""
    pass


class FingerprintMismatchError(RunStoreError):
    """Raised when resuming a run with mismatched configuration or dataset."""
    pass


def _is_pid_alive(pid: int) -> bool:
    """Checks whether a process is running without third-party dependencies."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if h:
                ctypes.windll.kernel32.CloseHandle(h)
                return True
            return False
        except Exception:
            return True  # Fallback to conservative: assume alive
    else:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunStore:
    """
    SQLite WAL-backed run registry, stage checkpoint store, and reservation ledger.
    Provides CAS leases, monotonic heartbeats, terminal state immutability, and fenced writes.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    run_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    benchmark_split TEXT NOT NULL,
                    status TEXT NOT NULL,
                    configuration_fingerprint TEXT NOT NULL,
                    dataset_fingerprint TEXT NOT NULL,
                    owner_token TEXT,
                    owner_pid INTEGER,
                    owner_host TEXT,
                    lease_expires_at REAL,
                    heartbeat_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    total_queries INTEGER NOT NULL,
                    completed_queries INTEGER NOT NULL DEFAULT 0,
                    config_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_query_checkpoints (
                    run_id TEXT NOT NULL,
                    query_id TEXT NOT NULL,
                    stage_retrieval_completed INTEGER NOT NULL DEFAULT 0,
                    retrieval_data_json TEXT,
                    stage_generation_completed INTEGER NOT NULL DEFAULT 0,
                    generation_attempt_count INTEGER NOT NULL DEFAULT 0,
                    generation_retry_eligibility INTEGER NOT NULL DEFAULT 1,
                    generation_failure_category TEXT,
                    generation_data_json TEXT,
                    stage_judge_completed INTEGER NOT NULL DEFAULT 0,
                    judge_attempt_count INTEGER NOT NULL DEFAULT 0,
                    judge_retry_eligibility INTEGER NOT NULL DEFAULT 1,
                    judge_failure_category TEXT,
                    judge_data_json TEXT,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, query_id),
                    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id)
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_reservations (
                    reservation_key TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    query_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reserved_cost_usd REAL NOT NULL,
                    reserved_at TEXT NOT NULL,
                    reconciled_at TEXT,
                    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id)
                );
                """
            )
            conn.commit()

    def init_run(
        self,
        run_id: str,
        mode: str,
        benchmark_split: str,
        total_queries: int,
        config: Dict[str, Any],
        config_fingerprint: str,
        dataset_fingerprint: str,
    ) -> Dict[str, Any]:
        """Initializes a run or verifies fingerprints if already existing."""
        now = _now_iso()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM evaluation_runs WHERE run_id = ?", (run_id,))
            row = cursor.fetchone()
            if row:
                # Existing run: verify integrity fingerprints
                if row["configuration_fingerprint"] != config_fingerprint:
                    raise FingerprintMismatchError(
                        f"Cannot resume run '{run_id}': configuration fingerprint mismatch."
                    )
                if row["dataset_fingerprint"] != dataset_fingerprint:
                    raise FingerprintMismatchError(
                        f"Cannot resume run '{run_id}': dataset fingerprint mismatch."
                    )
                return dict(row)

            # Insert new run
            cursor.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id, mode, benchmark_split, status,
                    configuration_fingerprint, dataset_fingerprint,
                    created_at, updated_at, total_queries, completed_queries, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?);
                """,
                (
                    run_id,
                    mode,
                    benchmark_split,
                    RunStatus.INITIALIZED.value,
                    config_fingerprint,
                    dataset_fingerprint,
                    now,
                    now,
                    total_queries,
                    json.dumps(config),
                ),
            )
            conn.commit()
            cursor.execute("SELECT * FROM evaluation_runs WHERE run_id = ?", (run_id,))
            return dict(cursor.fetchone())

    def init_query_checkpoints(self, run_id: str, query_ids: List[str]) -> None:
        """Initializes checkpoint rows for a set of query IDs if not present."""
        now = _now_iso()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            for qid in query_ids:
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO evaluation_query_checkpoints (
                        run_id, query_id, status, updated_at
                    ) VALUES (?, ?, 'PENDING', ?);
                    """,
                    (run_id, qid, now),
                )
            conn.commit()

    def acquire_or_takeover_lease(
        self,
        run_id: str,
        owner_token: str,
        owner_pid: int,
        owner_host: str,
        lease_duration: float = 60.0,
    ) -> bool:
        """
        Executes Operation B (CAS): Initial claim or takeover of an expired lease.
        Enforces terminal-state immutability and host liveness checks.
        """
        now_ts = time.time()
        new_expiry = now_ts + lease_duration
        now_iso = _now_iso()

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM evaluation_runs WHERE run_id = ?", (run_id,))
            row = cursor.fetchone()
            if not row:
                raise RunStoreError(f"Run '{run_id}' not found.")

            status = row["status"]
            if status in (RunStatus.COMPLETED.value, RunStatus.FAILED.value, RunStatus.BUDGET_EXHAUSTED.value):
                raise TerminalRunStateError(
                    f"Cannot acquire lease: Run '{run_id}' is in terminal state '{status}'."
                )

            # Check if active owner on the same host is still alive
            curr_owner = row["owner_token"]
            curr_pid = row["owner_pid"]
            curr_host = row["owner_host"]
            curr_expiry = row["lease_expires_at"] or 0.0

            if curr_owner and curr_owner != owner_token:
                if curr_host == owner_host and curr_pid and _is_pid_alive(curr_pid):
                    if curr_expiry >= now_ts:
                        raise RunLockAcquisitionError(
                            f"Run '{run_id}' is actively owned by live process PID {curr_pid} on {curr_host}."
                        )

            # Atomic CAS Update
            cursor.execute(
                """
                UPDATE evaluation_runs
                SET owner_token = ?,
                    owner_pid = ?,
                    owner_host = ?,
                    lease_expires_at = ?,
                    heartbeat_at = ?,
                    updated_at = ?,
                    status = ?
                WHERE run_id = ?
                  AND status IN ('INITIALIZED', 'RUNNING', 'INTERRUPTED')
                  AND (
                      owner_token IS NULL
                      OR lease_expires_at < ?
                  );
                """,
                (
                    owner_token,
                    owner_pid,
                    owner_host,
                    new_expiry,
                    now_iso,
                    now_iso,
                    RunStatus.RUNNING.value,
                    run_id,
                    now_ts,
                ),
            )
            conn.commit()
            if cursor.rowcount == 1:
                return True
            else:
                raise RunLockAcquisitionError(
                    f"Failed to acquire lease for run '{run_id}': lock state conflict."
                )

    def renew_lease_heartbeat(
        self,
        run_id: str,
        owner_token: str,
        lease_duration: float = 60.0,
    ) -> None:
        """
        Executes Operation A: Fenced heartbeat renewal.
        Uses MAX(lease_expires_at, :new_expiry) to guarantee that an extended
        pre-call lease is never shortened by a periodic heartbeat.
        """
        now_ts = time.time()
        new_expiry = now_ts + lease_duration
        now_iso = _now_iso()

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE evaluation_runs
                SET lease_expires_at = MAX(lease_expires_at, ?),
                    heartbeat_at = ?,
                    updated_at = ?
                WHERE run_id = ?
                  AND owner_token = ?
                  AND lease_expires_at >= ?
                  AND status = ?;
                """,
                (
                    new_expiry,
                    now_iso,
                    now_iso,
                    run_id,
                    owner_token,
                    now_ts,
                    RunStatus.RUNNING.value,
                ),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise StaleOwnerLockLostError(
                    f"Heartbeat failed for run '{run_id}': lease expired or ownership lost."
                )

    def extend_lease_for_request(
        self,
        run_id: str,
        owner_token: str,
        timeout_seconds: float = 120.0,
        buffer_seconds: float = 60.0,
    ) -> None:
        """Extends lease duration prior to initiating an outbound network request."""
        total_duration = timeout_seconds + buffer_seconds
        self.renew_lease_heartbeat(run_id, owner_token, lease_duration=total_duration)

    def start_heartbeat_thread(
        self,
        run_id: str,
        owner_token: str,
        interval: float = 15.0,
        lease_duration: float = 60.0,
    ) -> Tuple[threading.Event, threading.Thread]:
        """Launches a daemon heartbeat thread that pulses fenced lease extensions."""
        stop_event = threading.Event()

        def _heartbeat_worker():
            while not stop_event.is_set():
                if stop_event.wait(timeout=interval):
                    break
                try:
                    self.renew_lease_heartbeat(run_id, owner_token, lease_duration=lease_duration)
                except Exception as e:
                    logger.warning("Background heartbeat failed: %s", e)
                    break

        t = threading.Thread(target=_heartbeat_worker, daemon=True)
        t.start()
        return stop_event, t

    # --------------------------------------------------------------------------
    # Two-Phase Reservation Protocol
    # --------------------------------------------------------------------------

    def claim_reservation(
        self,
        run_id: str,
        query_id: str,
        stage: str,
        attempt_number: int,
        model_name: str,
        reserved_cost_usd: float,
        owner_token: str,
    ) -> str:
        """
        Claims a reservation slot. Inserts a row into evaluation_reservations
        with status 'CLAIMED'. Raises DuplicateReservationAttemptError if duplicate.
        """
        reservation_key = f"{run_id}:{query_id}:{stage}:{attempt_number}"
        now_iso = _now_iso()
        now_ts = time.time()

        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Fenced check: verify owner
            cursor.execute(
                """
                SELECT 1 FROM evaluation_runs
                WHERE run_id = ? AND owner_token = ? AND lease_expires_at >= ? AND status = ?;
                """,
                (run_id, owner_token, now_ts, RunStatus.RUNNING.value),
            )
            if not cursor.fetchone():
                raise StaleOwnerLockLostError("Cannot claim reservation: ownership lost or lease expired.")

            try:
                cursor.execute(
                    """
                    INSERT INTO evaluation_reservations (
                        reservation_key, run_id, query_id, stage, attempt_number,
                        model_name, status, reserved_cost_usd, reserved_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        reservation_key,
                        run_id,
                        query_id,
                        stage,
                        attempt_number,
                        model_name,
                        ReservationStatus.CLAIMED.value,
                        reserved_cost_usd,
                        now_iso,
                    ),
                )
                conn.commit()
                return reservation_key
            except sqlite3.IntegrityError:
                raise DuplicateReservationAttemptError(
                    f"Reservation key '{reservation_key}' already exists."
                )

    def mark_reservation_budget_reserved(self, reservation_key: str, owner_token: str) -> None:
        """Transitions reservation to 'BUDGET_RESERVED' after CostTracker commit."""
        self._update_reservation_status(
            reservation_key,
            ReservationStatus.BUDGET_RESERVED.value,
            owner_token,
        )

    def mark_reservation_call_started(self, reservation_key: str, owner_token: str) -> None:
        """Transitions reservation to 'CALL_STARTED' immediately before SDK call."""
        self._update_reservation_status(
            reservation_key,
            ReservationStatus.CALL_STARTED.value,
            owner_token,
        )

    def reconcile_reservation(
        self,
        reservation_key: str,
        status: str,
        owner_token: str,
    ) -> None:
        """Transitions reservation to 'COMMITTED', 'FAILED_RETAINED', or 'RELEASED'."""
        now_iso = _now_iso()
        now_ts = time.time()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE evaluation_reservations
                SET status = ?,
                    reconciled_at = ?
                WHERE reservation_key = ?
                  AND EXISTS (
                      SELECT 1 FROM evaluation_runs
                      WHERE evaluation_runs.run_id = evaluation_reservations.run_id
                        AND owner_token = ?
                        AND lease_expires_at >= ?
                  );
                """,
                (status, now_iso, reservation_key, owner_token, now_ts),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise StaleOwnerLockLostError(
                    f"Failed to reconcile reservation '{reservation_key}': lock lost or expired."
                )

    def _update_reservation_status(
        self,
        reservation_key: str,
        new_status: str,
        owner_token: str,
    ) -> None:
        now_ts = time.time()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE evaluation_reservations
                SET status = ?
                WHERE reservation_key = ?
                  AND EXISTS (
                      SELECT 1 FROM evaluation_runs
                      WHERE evaluation_runs.run_id = evaluation_reservations.run_id
                        AND owner_token = ?
                        AND lease_expires_at >= ?
                  );
                """,
                (new_status, reservation_key, owner_token, now_ts),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise StaleOwnerLockLostError(
                    f"Failed to update reservation '{reservation_key}': lock lost or expired."
                )

    def recover_unreconciled_reservations(self, run_id: str) -> int:
        """
        Conservative recovery: scans for uncompleted reservations ('CLAIMED',
        'BUDGET_RESERVED', 'CALL_STARTED') from dead or previous sessions and
        marks them 'FAILED_RETAINED' to prevent overspend.
        """
        now_iso = _now_iso()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE evaluation_reservations
                SET status = ?,
                    reconciled_at = ?
                WHERE run_id = ?
                  AND status IN ('CLAIMED', 'BUDGET_RESERVED', 'CALL_STARTED');
                """,
                (ReservationStatus.FAILED_RETAINED.value, now_iso, run_id),
            )
            conn.commit()
            return cursor.rowcount

    # --------------------------------------------------------------------------
    # Fenced Query Checkpoints
    # --------------------------------------------------------------------------

    def update_retrieval_checkpoint(
        self,
        run_id: str,
        query_id: str,
        retrieval_data: Dict[str, Any],
        owner_token: str,
    ) -> None:
        """Records Stage 1 retrieval completion under owner fencing."""
        now_iso = _now_iso()
        now_ts = time.time()
        data_str = json.dumps(retrieval_data)
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE evaluation_query_checkpoints
                SET stage_retrieval_completed = 1,
                    retrieval_data_json = ?,
                    updated_at = ?
                WHERE run_id = ?
                  AND query_id = ?
                  AND EXISTS (
                      SELECT 1 FROM evaluation_runs
                      WHERE run_id = ? AND owner_token = ? AND lease_expires_at >= ?
                  );
                """,
                (data_str, now_iso, run_id, query_id, run_id, owner_token, now_ts),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise StaleOwnerLockLostError(
                    f"Checkpoint update rejected for query '{query_id}': lock lost or expired."
                )

    def update_generation_checkpoint(
        self,
        run_id: str,
        query_id: str,
        generation_data: Optional[Dict[str, Any]],
        attempt_count: int,
        failure_category: Optional[str],
        retry_eligibility: bool,
        owner_token: str,
    ) -> None:
        """Records Stage 2 generation completion under owner fencing."""
        now_iso = _now_iso()
        now_ts = time.time()
        data_str = json.dumps(generation_data) if generation_data else None
        completed = 1 if generation_data is not None else 0
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE evaluation_query_checkpoints
                SET stage_generation_completed = ?,
                    generation_attempt_count = ?,
                    generation_failure_category = ?,
                    generation_retry_eligibility = ?,
                    generation_data_json = ?,
                    updated_at = ?
                WHERE run_id = ?
                  AND query_id = ?
                  AND EXISTS (
                      SELECT 1 FROM evaluation_runs
                      WHERE run_id = ? AND owner_token = ? AND lease_expires_at >= ?
                  );
                """,
                (
                    completed,
                    attempt_count,
                    failure_category,
                    1 if retry_eligibility else 0,
                    data_str,
                    now_iso,
                    run_id,
                    query_id,
                    run_id,
                    owner_token,
                    now_ts,
                ),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise StaleOwnerLockLostError(
                    f"Generation checkpoint update rejected for query '{query_id}': lock lost or expired."
                )

    def update_judge_checkpoint(
        self,
        run_id: str,
        query_id: str,
        judge_data: Optional[Dict[str, Any]],
        attempt_count: int,
        failure_category: Optional[str],
        retry_eligibility: bool,
        owner_token: str,
    ) -> None:
        """Records Stage 3 judge completion under owner fencing."""
        now_iso = _now_iso()
        now_ts = time.time()
        data_str = json.dumps(judge_data) if judge_data else None
        completed = 1 if judge_data is not None else 0
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE evaluation_query_checkpoints
                SET stage_judge_completed = ?,
                    judge_attempt_count = ?,
                    judge_failure_category = ?,
                    judge_retry_eligibility = ?,
                    judge_data_json = ?,
                    updated_at = ?
                WHERE run_id = ?
                  AND query_id = ?
                  AND EXISTS (
                      SELECT 1 FROM evaluation_runs
                      WHERE run_id = ? AND owner_token = ? AND lease_expires_at >= ?
                  );
                """,
                (
                    completed,
                    attempt_count,
                    failure_category,
                    1 if retry_eligibility else 0,
                    data_str,
                    now_iso,
                    run_id,
                    query_id,
                    run_id,
                    owner_token,
                    now_ts,
                ),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise StaleOwnerLockLostError(
                    f"Judge checkpoint update rejected for query '{query_id}': lock lost or expired."
                )

    def update_query_status(
        self,
        run_id: str,
        query_id: str,
        status: str,
        error_message: Optional[str],
        owner_token: str,
    ) -> None:
        """Updates overall query status and updates completed_queries counter."""
        now_iso = _now_iso()
        now_ts = time.time()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE evaluation_query_checkpoints
                SET status = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE run_id = ?
                  AND query_id = ?
                  AND EXISTS (
                      SELECT 1 FROM evaluation_runs
                      WHERE run_id = ? AND owner_token = ? AND lease_expires_at >= ?
                  );
                """,
                (status, error_message, now_iso, run_id, query_id, run_id, owner_token, now_ts),
            )
            if cursor.rowcount == 0:
                raise StaleOwnerLockLostError(
                    f"Query status update rejected for '{query_id}': lock lost or expired."
                )

            # Update completed_queries count on run
            cursor.execute(
                """
                UPDATE evaluation_runs
                SET completed_queries = (
                    SELECT COUNT(*) FROM evaluation_query_checkpoints
                    WHERE run_id = ? AND status IN ('COMPLETED', 'SKIPPED')
                ),
                updated_at = ?
                WHERE run_id = ? AND owner_token = ?;
                """,
                (run_id, now_iso, run_id, owner_token),
            )
            conn.commit()

    def update_run_status(self, run_id: str, status: str, owner_token: str) -> None:
        """Transitions overall run status (COMPLETED, BUDGET_EXHAUSTED, INTERRUPTED, FAILED)."""
        now_iso = _now_iso()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE evaluation_runs
                SET status = ?,
                    updated_at = ?
                WHERE run_id = ? AND owner_token = ?;
                """,
                (status, now_iso, run_id, owner_token),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise StaleOwnerLockLostError(
                    f"Run status update rejected for '{run_id}': owner token mismatch."
                )

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM evaluation_runs WHERE run_id = ?", (run_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_checkpoints(self, run_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM evaluation_query_checkpoints WHERE run_id = ? ORDER BY query_id",
                (run_id,),
            )
            return [dict(r) for r in cursor.fetchall()]

    def get_checkpoint(self, run_id: str, query_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM evaluation_query_checkpoints WHERE run_id = ? AND query_id = ?",
                (run_id, query_id),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_reservations(self, run_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM evaluation_reservations WHERE run_id = ? ORDER BY reserved_at",
                (run_id,),
            )
            return [dict(r) for r in cursor.fetchall()]
