import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

from evaluation.schemas import CostTrackingSummary, TokenUsageReport


class BudgetExhaustedError(RuntimeError):
    """Raised when the session exceeds configured API calls or dollar budget limits."""
    pass


class CostTracker:
    """
    Session and run-level persistent accounting for API calls, token telemetry, and financial spend.
    Enforces pre-call reservations and post-response reconciliation against explicit limits.
    Persists spending and outstanding reservations across process restarts so resumed runs
    cannot reset budgets or exceed cost ceilings.
    """

    def __init__(
        self,
        pricing_config: Optional[Dict[str, Dict[str, float]]] = None,
        max_api_calls: Optional[int] = None,
        max_cost_usd: Optional[float] = None,
        conservative_tokens_per_call: int = 4000,
        run_id: Optional[str] = None,
        db_path: Optional[Path] = None,
    ):
        self.pricing_config = pricing_config or {
            "gemini-2.5-flash": {
                "input_cost_per_million_tokens": 0.075,
                "output_cost_per_million_tokens": 0.300,
            },
            "gemini-3.1-flash-lite": {
                "input_cost_per_million_tokens": 0.050,
                "output_cost_per_million_tokens": 0.200,
            },
        }
        self.max_api_calls = max_api_calls
        self.max_cost_usd = max_cost_usd
        self.conservative_tokens = conservative_tokens_per_call
        self.run_id = run_id
        self.db_path = Path(db_path) if db_path else None

        # Request & Invocation Telemetry
        self.total_generation_requests = 0  # Logical generation requests
        self.total_requests = 0             # Total evaluation requests (alias)
        self.cached_requests = 0            # Served from SQLite cache without network
        self.total_outbound_calls = 0       # Total outbound SDK calls initiated (initial + retries)
        self.actual_api_calls = 0           # Alias to total_outbound_calls for backward compatibility
        self.successful_api_calls = 0       # Invocations returning valid response
        self.failed_api_calls = 0           # Invocations raising exception
        self.unmeasured_calls = 0           # Successful calls with missing/incomplete usage metadata

        # Observable Network and Retries (Application Layer)
        self.network_attempts_observed = 0  # Application-level network attempts
        self.retry_attempts_observed = 0    # Observable application-level retries

        # Error Categorization
        self.errors_429 = 0
        self.errors_timeout = 0
        self.errors_5xx = 0
        self.errors_other = 0

        # Token Telemetry (Actual confirmed tokens only)
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0

        # Financial Accounting (USD)
        self.committed_cost_usd = 0.0  # Reconciled actual spend from confirmed usage metadata
        self.reserved_cost_usd = 0.0   # Active in-flight + uncertain (crashed / missing metadata) reservations

        self.is_budget_exhausted = False
        self.exhaustion_reason: Optional[str] = None

        if self.db_path and self.run_id:
            self._init_and_restore_db()

    def _init_and_restore_db(self) -> None:
        """Initializes SQLite schema and restores run state from persistent storage."""
        if not self.db_path or not self.run_id:
            return

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_run_sessions (
                    run_id TEXT PRIMARY KEY,
                    max_api_calls INTEGER,
                    max_cost_usd REAL,
                    total_requests INTEGER,
                    total_generation_requests INTEGER DEFAULT 0,
                    cached_requests INTEGER,
                    actual_api_calls INTEGER,
                    total_outbound_calls INTEGER DEFAULT 0,
                    successful_api_calls INTEGER,
                    failed_api_calls INTEGER,
                    unmeasured_calls INTEGER DEFAULT 0,
                    network_attempts_observed INTEGER,
                    retry_attempts_observed INTEGER,
                    errors_429 INTEGER,
                    errors_timeout INTEGER,
                    errors_5xx INTEGER,
                    errors_other INTEGER,
                    total_prompt_tokens INTEGER,
                    total_completion_tokens INTEGER,
                    total_tokens INTEGER,
                    committed_cost_usd REAL,
                    reserved_cost_usd REAL DEFAULT 0.0,
                    is_budget_exhausted INTEGER,
                    exhaustion_reason TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            # Ensure columns exist if table was created with an earlier version
            for col, col_type in [
                ("total_generation_requests", "INTEGER DEFAULT 0"),
                ("total_outbound_calls", "INTEGER DEFAULT 0"),
                ("unmeasured_calls", "INTEGER DEFAULT 0"),
                ("reserved_cost_usd", "REAL DEFAULT 0.0"),
            ]:
                try:
                    conn.execute(f"ALTER TABLE evaluation_run_sessions ADD COLUMN {col} {col_type}")
                except sqlite3.OperationalError:
                    pass
            conn.commit()

            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT
                    max_api_calls, max_cost_usd, total_requests, total_generation_requests,
                    cached_requests, actual_api_calls, total_outbound_calls,
                    successful_api_calls, failed_api_calls, unmeasured_calls,
                    network_attempts_observed, retry_attempts_observed,
                    errors_429, errors_timeout, errors_5xx, errors_other,
                    total_prompt_tokens, total_completion_tokens, total_tokens,
                    committed_cost_usd, reserved_cost_usd, is_budget_exhausted, exhaustion_reason
                FROM evaluation_run_sessions
                WHERE run_id = ?
                """,
                (self.run_id,),
            )
            row = cursor.fetchone()

            if row:
                # Restore persisted state from previous run session
                (
                    orig_max_calls, orig_max_cost, tot_reqs, tot_gen_reqs,
                    cached_reqs, act_calls, out_calls,
                    succ_calls, fail_calls, unmeas_calls,
                    net_att, ret_att,
                    e429, etimeout, e5xx, eother,
                    p_toks, c_toks, t_toks,
                    cost_val, res_cost_val, is_exh, exh_reason,
                ) = row

                # Maintain original configured ceilings from the existing run session
                if orig_max_calls is not None:
                    self.max_api_calls = orig_max_calls
                if orig_max_cost is not None:
                    self.max_cost_usd = orig_max_cost

                self.total_requests = tot_reqs or 0
                self.total_generation_requests = tot_gen_reqs or 0
                self.cached_requests = cached_reqs or 0
                self.total_outbound_calls = out_calls or act_calls or 0
                self.actual_api_calls = self.total_outbound_calls
                self.successful_api_calls = succ_calls or 0
                self.failed_api_calls = fail_calls or 0
                self.unmeasured_calls = unmeas_calls or 0

                self.network_attempts_observed = net_att or 0
                self.retry_attempts_observed = ret_att or 0
                self.errors_429 = e429 or 0
                self.errors_timeout = etimeout or 0
                self.errors_5xx = e5xx or 0
                self.errors_other = eother or 0

                self.total_prompt_tokens = p_toks or 0
                self.total_completion_tokens = c_toks or 0
                self.total_tokens = t_toks or 0
                self.committed_cost_usd = cost_val or 0.0
                self.reserved_cost_usd = res_cost_val or 0.0

                self.is_budget_exhausted = bool(is_exh)
                self.exhaustion_reason = exh_reason

                # Check if restored state is already at or above budget
                effective_spend = self.committed_cost_usd + self.reserved_cost_usd
                if self.max_api_calls is not None and self.total_outbound_calls >= self.max_api_calls:
                    self.is_budget_exhausted = True
                    self.exhaustion_reason = (
                        f"Run '{self.run_id}' resumed with exhausted call budget "
                        f"({self.total_outbound_calls}/{self.max_api_calls} outbound calls used)"
                    )
                elif self.max_cost_usd is not None and effective_spend >= self.max_cost_usd:
                    self.is_budget_exhausted = True
                    self.exhaustion_reason = (
                        f"Run '{self.run_id}' resumed with exhausted cost budget "
                        f"(${effective_spend:.4f} >= ${self.max_cost_usd:.4f})"
                    )
            else:
                # Insert initial session row
                self._persist_state()

    def _persist_state(self) -> None:
        """Flushes the current accounting state to SQLite."""
        if not self.db_path or not self.run_id:
            return

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluation_run_sessions (
                    run_id, max_api_calls, max_cost_usd, total_requests, total_generation_requests,
                    cached_requests, actual_api_calls, total_outbound_calls,
                    successful_api_calls, failed_api_calls, unmeasured_calls,
                    network_attempts_observed, retry_attempts_observed,
                    errors_429, errors_timeout, errors_5xx, errors_other,
                    total_prompt_tokens, total_completion_tokens, total_tokens,
                    committed_cost_usd, reserved_cost_usd, is_budget_exhausted, exhaustion_reason,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    self.run_id,
                    self.max_api_calls,
                    self.max_cost_usd,
                    self.total_requests,
                    self.total_generation_requests,
                    self.cached_requests,
                    self.actual_api_calls,
                    self.total_outbound_calls,
                    self.successful_api_calls,
                    self.failed_api_calls,
                    self.unmeasured_calls,
                    self.network_attempts_observed,
                    self.retry_attempts_observed,
                    self.errors_429,
                    self.errors_timeout,
                    self.errors_5xx,
                    self.errors_other,
                    self.total_prompt_tokens,
                    self.total_completion_tokens,
                    self.total_tokens,
                    self.committed_cost_usd,
                    self.reserved_cost_usd,
                    1 if self.is_budget_exhausted else 0,
                    self.exhaustion_reason,
                ),
            )
            conn.commit()

    def record_cache_hit(self) -> None:
        """Records a request served entirely from the SQLite cache without API calls."""
        self.total_requests += 1
        self.cached_requests += 1
        self._persist_state()

    def pre_call_reservation(self, model_name: str) -> None:
        """
        Validates that an upcoming outbound API call will not exceed configured limits.
        Computes a conservative cost reservation before allowing the call.
        Fails closed by raising BudgetExhaustedError if limits are breached.
        Persists outstanding reservation to SQLite before network execution so crashes
        cannot reset budget ceilings.
        """
        self.total_generation_requests += 1
        self.total_requests += 1

        # 1. Check API Call Limit on total outbound calls (initial + retries)
        if self.max_api_calls is not None:
            if (self.total_outbound_calls + 1) > self.max_api_calls:
                self.is_budget_exhausted = True
                self.exhaustion_reason = (
                    f"API call limit reached ({self.total_outbound_calls}/{self.max_api_calls})"
                )
                self._persist_state()
                raise BudgetExhaustedError(self.exhaustion_reason)

        # 2. Check Cost Limit (committed actual cost + outstanding reservations + this reservation)
        rates = self._get_model_rates(model_name)
        input_rate = rates.get("input_cost_per_million_tokens", 0.075)
        output_rate = rates.get("output_cost_per_million_tokens", 0.300)
        max_rate = max(input_rate, output_rate)
        reserved_call_cost = (self.conservative_tokens / 1_000_000.0) * max_rate

        effective_spend = self.committed_cost_usd + self.reserved_cost_usd
        projected_cost = effective_spend + reserved_call_cost

        if self.max_cost_usd is not None and projected_cost > self.max_cost_usd:
            self.is_budget_exhausted = True
            self.exhaustion_reason = (
                f"Cost budget limit reached: projected ${projected_cost:.4f} "
                f"exceeds limit ${self.max_cost_usd:.4f}"
            )
            self._persist_state()
            raise BudgetExhaustedError(self.exhaustion_reason)

        # Reserve the call slot and financial amount before initiating outbound SDK call
        self.total_outbound_calls += 1
        self.actual_api_calls = self.total_outbound_calls
        self.network_attempts_observed = self.total_outbound_calls
        self.reserved_cost_usd += reserved_call_cost
        self._persist_state()

    def record_retry_attempt(self, model_name: Optional[str] = None) -> None:
        """
        Records an observable application-level retry attempt.
        Every retry constitutes an outbound SDK invocation and must be guarded by
        the configured call and cost budgets.
        """
        # Enforce API Call Limit on retries
        if self.max_api_calls is not None:
            if (self.total_outbound_calls + 1) > self.max_api_calls:
                self.is_budget_exhausted = True
                self.exhaustion_reason = (
                    f"API call limit reached during retry ({self.total_outbound_calls}/{self.max_api_calls})"
                )
                self._persist_state()
                raise BudgetExhaustedError(self.exhaustion_reason)

        # Enforce Cost Limit on retries
        target_model = model_name or "gemini-2.5-flash"
        rates = self._get_model_rates(target_model)
        input_rate = rates.get("input_cost_per_million_tokens", 0.075)
        output_rate = rates.get("output_cost_per_million_tokens", 0.300)
        max_rate = max(input_rate, output_rate)
        reserved_call_cost = (self.conservative_tokens / 1_000_000.0) * max_rate

        effective_spend = self.committed_cost_usd + self.reserved_cost_usd
        projected_cost = effective_spend + reserved_call_cost

        if self.max_cost_usd is not None and projected_cost > self.max_cost_usd:
            self.is_budget_exhausted = True
            self.exhaustion_reason = (
                f"Cost budget limit reached during retry: projected ${projected_cost:.4f} "
                f"exceeds limit ${self.max_cost_usd:.4f}"
            )
            self._persist_state()
            raise BudgetExhaustedError(self.exhaustion_reason)

        self.total_outbound_calls += 1
        self.actual_api_calls = self.total_outbound_calls
        self.network_attempts_observed = self.total_outbound_calls
        self.retry_attempts_observed += 1
        self.reserved_cost_usd += reserved_call_cost
        self._persist_state()

    def record_success(
        self,
        model_name: str,
        usage_metadata: Optional[Any],
    ) -> TokenUsageReport:
        """
        Reconciles actual token usage and commits real financial cost.
        Never fabricates estimates as actual values.
        When metadata is missing/incomplete, marks actual cost as UNAVAILABLE and preserves
        the pre-call reservation to prevent budget overflow.
        """
        self.successful_api_calls += 1

        prompt_tokens = getattr(usage_metadata, "prompt_token_count", None) if usage_metadata else None
        completion_tokens = getattr(usage_metadata, "candidates_token_count", None) if usage_metadata else None
        total_toks = getattr(usage_metadata, "total_token_count", None) if usage_metadata else None

        rates = self._get_model_rates(model_name)
        input_rate = rates.get("input_cost_per_million_tokens", 0.075)
        output_rate = rates.get("output_cost_per_million_tokens", 0.300)
        max_rate = max(input_rate, output_rate)
        reserved_call_cost = (self.conservative_tokens / 1_000_000.0) * max_rate

        if (
            isinstance(prompt_tokens, (int, float))
            and isinstance(completion_tokens, (int, float))
            and not hasattr(prompt_tokens, "_mock_name")
            and not hasattr(completion_tokens, "_mock_name")
        ):
            prompt_tokens = int(prompt_tokens)
            completion_tokens = int(completion_tokens)
            total_toks = int(total_toks) if isinstance(total_toks, (int, float)) else (prompt_tokens + completion_tokens)
            token_status = "ACTUAL"
            cost_status = "ACTUAL"
            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens
            self.total_tokens += (total_toks or (prompt_tokens + completion_tokens))

            # Calculate actual cost
            call_cost = (
                (prompt_tokens / 1_000_000.0) * input_rate
                + (completion_tokens / 1_000_000.0) * output_rate
            )
            self.committed_cost_usd += call_cost
            cost_val = round(call_cost, 6)

            # Reconcile: Release the pre-call reservation as actual cost is now committed
            self.reserved_cost_usd = max(0.0, self.reserved_cost_usd - reserved_call_cost)
        else:
            token_status = "UNAVAILABLE"
            cost_status = "UNAVAILABLE"
            cost_val = None
            prompt_tokens = None
            completion_tokens = None
            total_toks = None
            self.unmeasured_calls += 1

            # POLICY: Preserve the pre-call reservation for budget protection!
            # Do NOT release reserved_cost_usd because the true spend is uncertain.

        self._persist_state()

        return TokenUsageReport(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_toks,
            token_status=token_status,
            cost_usd=cost_val,
            cost_status=cost_status,
            reserved_cost_usd=round(reserved_call_cost, 6),
        )

    # Alias for explicit post-response reconciliation
    reconcile_post_call = record_success

    def record_failure(
        self,
        error: Optional[Exception] = None,
        model_name: Optional[str] = None,
    ) -> None:
        """
        Records a failed API request and categorizes error types:
        429 rate limits, timeouts, 5xx server errors, or other client errors.
        For uncertain failures (timeouts, server errors, crashes), the cost reservation
        is preserved to prevent budget leakage.
        """
        self.failed_api_calls += 1

        if error:
            err_str = str(error).lower()
            err_type = type(error).__name__.lower()
            if "429" in err_str or "resource_exhausted" in err_str or "rate" in err_str:
                self.errors_429 += 1
            elif "timeout" in err_str or "deadline" in err_str or "timed out" in err_str:
                self.errors_timeout += 1
            elif "500" in err_str or "503" in err_str or "502" in err_str or "server" in err_str or "servererror" in err_type:
                self.errors_5xx += 1
            else:
                self.errors_other += 1
        else:
            self.errors_other += 1

        self._persist_state()

    def get_summary(self) -> CostTrackingSummary:
        """Returns the current session cost and token summary."""
        effective_spend = self.committed_cost_usd + self.reserved_cost_usd
        return CostTrackingSummary(
            total_requests=self.total_requests,
            total_generation_requests=self.total_generation_requests,
            cached_requests=self.cached_requests,
            actual_api_calls=self.actual_api_calls,
            total_outbound_calls=self.total_outbound_calls,
            successful_api_calls=self.successful_api_calls,
            failed_api_calls=self.failed_api_calls,
            unmeasured_calls=self.unmeasured_calls,
            network_attempts_observed=self.network_attempts_observed,
            retry_attempts_observed=self.retry_attempts_observed,
            errors_429=self.errors_429,
            errors_timeout=self.errors_timeout,
            errors_5xx=self.errors_5xx,
            errors_other=self.errors_other,
            total_prompt_tokens=self.total_prompt_tokens,
            total_completion_tokens=self.total_completion_tokens,
            total_tokens=self.total_tokens,
            committed_cost_usd=round(self.committed_cost_usd, 6),
            reserved_cost_usd=round(self.reserved_cost_usd, 6),
            effective_cost_usd=round(effective_spend, 6),
            is_budget_exhausted=self.is_budget_exhausted,
            exhaustion_reason=self.exhaustion_reason,
        )

    def _get_model_rates(self, model_name: str) -> Dict[str, float]:
        for key, rates in self.pricing_config.items():
            if key in model_name or model_name in key:
                return rates
        # Fallback rates
        return {
            "input_cost_per_million_tokens": 0.075,
            "output_cost_per_million_tokens": 0.300,
        }
