import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.generation.llm import GeminiLLM
from app.rag_service import RAGService
from evaluation.cache import GenerationCache, compute_generation_cache_key
from evaluation.citation_verifier import CitationVerifier
from evaluation.cost_tracker import BudgetExhaustedError, CostTracker
from evaluation.schemas import (
    EvaluationQuestion,
    RAGGenerationResult,
    RetrievedChunkInfo,
    TokenUsageReport,
)

logger = logging.getLogger(__name__)


class EvaluationTelemetryCapture:
    """
    Non-invasive instrumentation context that intercepts the actual
    HybridRetriever.search() and CrossEncoderReranker.rerank() execution
    paths to capture full chunk telemetry without duplicating retrieval logic.
    """

    def __init__(
        self,
        service: RAGService,
        cost_tracker: Optional[CostTracker] = None,
        model_name: str = "default_model",
        max_retries: Optional[int] = None,
        retry_backoff: float = 0.01,
    ):
        self.service = service
        self.cost_tracker = cost_tracker
        self.model_name = model_name
        raw_retries = getattr(service.llm, "max_retries", 0)
        self.max_retries = (
            max_retries if max_retries is not None
            else (raw_retries if isinstance(raw_retries, int) else 0)
        )
        self.retry_backoff = retry_backoff
        self.initial_candidates: List[RetrievedChunkInfo] = []
        self.final_reranked_chunks: List[RetrievedChunkInfo] = []
        self.raw_prompt: str = ""
        self.raw_llm_answer: str = ""
        self.raw_usage_metadata: Optional[Any] = None
        self.retrieval_latency_ms: float = 0.0
        self.reranking_latency_ms: float = 0.0
        self.generation_latency_ms: float = 0.0
        self._llm_failure_recorded: bool = False

        self._orig_retriever_search: Optional[Callable] = None
        self._orig_reranker_rerank: Optional[Callable] = None
        self._orig_llm_generate: Optional[Callable] = None

    def __enter__(self):
        if getattr(self.service, "_evaluation_telemetry_active", False):
            raise RuntimeError(
                "Concurrent or nested EvaluationTelemetryCapture context detected on this "
                "RAGService instance. Reentrancy is forbidden."
            )
        self.service._evaluation_telemetry_active = True

        # 1. Wrap hybrid_retriever.search
        self._orig_retriever_search = self.service.hybrid_retriever.search

        def intercepted_search(
            question: str,
            top_k: int = 5,
            where: Optional[Dict[str, Any]] = None,
            **kwargs,
        ) -> dict:
            t0 = time.perf_counter()
            result = self._orig_retriever_search(question=question, top_k=top_k, where=where, **kwargs)
            self.retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0

            docs = result.get("documents", [[]])[0]
            metas = result.get("metadatas", [[]])[0]
            dists = result.get("distances", [[]])[0]

            self.initial_candidates = []
            for rank, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
                chunk_id = meta.get("chunk_id", f"chunk_{rank}")
                source = meta.get("source", "Unknown")
                loc = meta.get("location")
                page = meta.get("page_number")
                self.initial_candidates.append(
                    RetrievedChunkInfo(
                        chunk_id=chunk_id,
                        document=source,
                        text=doc,
                        location=loc,
                        page_number=page,
                        distance=float(dist) if dist is not None else 0.0,
                        initial_rank=rank,
                        final_rank=rank,
                        metadata=meta,
                    )
                )
            return result

        self.service.hybrid_retriever.search = intercepted_search

        # 2. Wrap reranker.rerank if present
        if self.service.use_reranker and self.service.reranker:
            self._orig_reranker_rerank = self.service.reranker.rerank

            def intercepted_rerank(
                query: str,
                documents: List[str],
                metadatas: List[Dict[str, Any]],
                distances: List[float],
                top_k: int = 3,
            ) -> dict:
                t0 = time.perf_counter()
                rerank_result = self._orig_reranker_rerank(
                    query=query,
                    documents=documents,
                    metadatas=metadatas,
                    distances=distances,
                    top_k=top_k,
                )
                self.reranking_latency_ms = (time.perf_counter() - t0) * 1000.0

                r_docs = rerank_result.get("documents", [[]])[0]
                r_metas = rerank_result.get("metadatas", [[]])[0]
                r_dists = rerank_result.get("distances", [[]])[0]

                self.final_reranked_chunks = []
                for rank, (doc, meta, dist) in enumerate(zip(r_docs, r_metas, r_dists), start=1):
                    chunk_id = meta.get("chunk_id", f"chunk_{rank}")
                    source = meta.get("source", "Unknown")
                    loc = meta.get("location")
                    page = meta.get("page_number")
                    self.final_reranked_chunks.append(
                        RetrievedChunkInfo(
                            chunk_id=chunk_id,
                            document=source,
                            text=doc,
                            location=loc,
                            page_number=page,
                            distance=float(dist) if dist is not None else 0.0,
                            initial_rank=0,  # Updated later from initial candidates
                            final_rank=rank,
                            metadata=meta,
                        )
                    )
                return rerank_result

            self.service.reranker.rerank = intercepted_rerank

        # 3. Wrap llm.generate
        self._orig_llm_generate = self.service.llm.generate

        def _is_retriable_error(exc: Exception) -> bool:
            if isinstance(exc, BudgetExhaustedError):
                return False
            err_str = str(exc).lower()
            err_type = type(exc).__name__.lower()
            keywords = [
                "500", "502", "503", "504", "server", "timeout", "timed out",
                "deadline", "resource_exhausted", "429", "unavailable", "rate"
            ]
            return any(k in err_str or k in err_type for k in keywords)

        def intercepted_generate(prompt: str) -> str:
            self.raw_prompt = prompt
            t0 = time.perf_counter()
            max_retries = self.max_retries

            # If the underlying LLM object has a real client (not a mock), inspect usage metadata
            use_real_client = (
                not hasattr(self.service.llm, "_mock_name")
                and hasattr(self.service.llm, "client")
                and hasattr(self.service.llm.client, "models")
                and not hasattr(self.service.llm.client, "_mock_name")
            )

            last_exc = None
            for attempt in range(max_retries + 1):
                # 1. Enforce pre-call reservation before EVERY outbound invocation (initial or retry)
                if attempt == 0:
                    if self.cost_tracker:
                        self.cost_tracker.pre_call_reservation(self.model_name)
                else:
                    if self.cost_tracker:
                        self.cost_tracker.record_retry_attempt(self.model_name)

                # 2. Execute outbound SDK invocation
                try:
                    if use_real_client:
                        response = self.service.llm.client.models.generate_content(
                            model=self.service.llm.model,
                            contents=prompt,
                        )
                        self.generation_latency_ms = (time.perf_counter() - t0) * 1000.0
                        self.raw_usage_metadata = getattr(response, "usage_metadata", None)
                        raw_text = response.text or ""
                        self.raw_llm_answer = raw_text
                        return raw_text
                    else:
                        raw_result = self._orig_llm_generate(prompt)
                        self.generation_latency_ms = (time.perf_counter() - t0) * 1000.0
                        if hasattr(raw_result, "usage_metadata"):
                            self.raw_usage_metadata = getattr(raw_result, "usage_metadata", None)
                            raw_str = getattr(raw_result, "text", str(raw_result))
                        else:
                            raw_str = str(raw_result) if not isinstance(raw_result, str) else raw_result
                        self.raw_llm_answer = raw_str
                        return raw_str
                except BudgetExhaustedError:
                    self._llm_failure_recorded = True
                    raise
                except Exception as exc:
                    last_exc = exc
                    if self.cost_tracker:
                        self.cost_tracker.record_failure(error=exc, model_name=self.model_name)

                    if attempt < max_retries and _is_retriable_error(exc):
                        if self.retry_backoff > 0:
                            time.sleep(self.retry_backoff * (2 ** attempt))
                        continue

                    self.generation_latency_ms = (time.perf_counter() - t0) * 1000.0
                    self._llm_failure_recorded = True
                    raise exc

            if last_exc:
                self._llm_failure_recorded = True
                raise last_exc
            raise RuntimeError("LLM generation loop terminated unexpectedly")

        self.service.llm.generate = intercepted_generate
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore original functions cleanly in a fail-safe finally block
        try:
            if self._orig_retriever_search:
                self.service.hybrid_retriever.search = self._orig_retriever_search
            if self._orig_reranker_rerank and self.service.reranker:
                self.service.reranker.rerank = self._orig_reranker_rerank
            if self._orig_llm_generate:
                self.service.llm.generate = self._orig_llm_generate
        finally:
            self.service._evaluation_telemetry_active = False


class RAGEvaluationRunner:
    """
    Orchestrates RAG generation execution for evaluation:
      - Uses non-invasive instrumentation around the real RAGService pipeline.
      - Implements generation caching and persistent run-level budget reservation.
      - Disambiguates SUCCESS, EMPTY_RETRIEVAL, THRESHOLD_REFUSAL, and API_FAILURE.
      - Preserves both raw bracket answer and resolved answer representations.
    """

    def __init__(
        self,
        rag_service: RAGService,
        cache_path: Optional[Path] = None,
        cost_tracker: Optional[CostTracker] = None,
        corpus_fingerprint: str = "corpus_v1",
        run_id: str = "default_eval_run",
    ):
        self.service = rag_service
        self.cache = GenerationCache(cache_path) if cache_path else None
        self.run_id = run_id
        if cost_tracker is not None:
            self.cost_tracker = cost_tracker
        else:
            db_p = cache_path if cache_path else None
            self.cost_tracker = CostTracker(run_id=run_id, db_path=db_p)
        self.corpus_fingerprint = corpus_fingerprint

    def run_query(
        self,
        question: EvaluationQuestion,
        top_k: int = 3,
        split_hash: str = "split_v1",
    ) -> RAGGenerationResult:
        """
        Executes an individual evaluation question with caching, budget reservation,
        and outcome state classification.
        """
        # 1. Compute Cache Key
        prompt_hash = hashlib.sha256(b"production_rag_prompt_v1").hexdigest()[:16]
        raw_model = getattr(self.service.llm, "model", "default_model")
        model_name = raw_model if isinstance(raw_model, str) else "mock_model"
        reranker_cfg = {
            "use_reranker": self.service.use_reranker,
            "top_k": top_k,
        }
        retrieval_cfg = {
            "similarity_threshold": self.service.similarity_threshold,
        }

        cache_key = compute_generation_cache_key(
            split_hash=split_hash,
            corpus_fingerprint=self.corpus_fingerprint,
            query=question.question,
            prompt_template_hash=prompt_hash,
            model_id=model_name,
            temperature=0.0,
            embedder_id="all-MiniLM-L6-v2",
            reranker_config=reranker_cfg,
            retrieval_config=retrieval_cfg,
            similarity_threshold=self.service.similarity_threshold,
        )

        # 2. Check Cache
        if self.cache:
            cached_result = self.cache.get(cache_key)
            if cached_result:
                self.cost_tracker.record_cache_hit()
                return cached_result

        # 3. Pre-call budget reservation check
        # Note: We reserve only if the question actually triggers an LLM call.
        # But we verify upfront whether the session has already exhausted its budget.
        if self.cost_tracker.is_budget_exhausted:
            raise BudgetExhaustedError(
                f"Cannot execute query: {self.cost_tracker.exhaustion_reason}"
            )

        # 4. Instrument and execute RAGService.query()
        t_start = time.perf_counter()
        telemetry = EvaluationTelemetryCapture(
            service=self.service,
            cost_tracker=self.cost_tracker,
            model_name=model_name,
        )

        try:
            with telemetry:
                query_response = self.service.query(question=question.question, top_k=top_k)
                total_latency_ms = (time.perf_counter() - t_start) * 1000.0

            resolved_answer = query_response.get("answer", "")
            sources = query_response.get("sources", [])

            # Determine chunks passed to prompt
            final_chunks = (
                telemetry.final_reranked_chunks
                if telemetry.final_reranked_chunks
                else telemetry.initial_candidates[:top_k]
            )

            # Classify outcome state
            if len(telemetry.initial_candidates) == 0:
                status = "EMPTY_RETRIEVAL"
                token_report = TokenUsageReport(token_status="UNAVAILABLE", cost_status="UNAVAILABLE")
            elif min(c.distance for c in telemetry.initial_candidates) > self.service.similarity_threshold:
                status = "THRESHOLD_REFUSAL"
                token_report = TokenUsageReport(token_status="UNAVAILABLE", cost_status="UNAVAILABLE")
            else:
                status = "SUCCESS"
                # Record successful API call and reconcile cost
                token_report = self.cost_tracker.record_success(
                    model_name=model_name,
                    usage_metadata=telemetry.raw_usage_metadata,
                )

            # Decomposed citation verification
            cit_result = CitationVerifier.verify_citations(
                question=question,
                raw_answer=telemetry.raw_llm_answer,
                resolved_answer=resolved_answer,
                retrieved_chunks=final_chunks,
            )

            gen_result = RAGGenerationResult(
                query_id=question.id,
                split=question.split,
                status=status,
                raw_prompt=telemetry.raw_prompt,
                raw_answer=telemetry.raw_llm_answer,
                resolved_answer=resolved_answer,
                retrieved_chunks=final_chunks,
                initial_candidates=telemetry.initial_candidates,
                sources=sources,
                retrieval_latency_ms=telemetry.retrieval_latency_ms,
                reranking_latency_ms=telemetry.reranking_latency_ms,
                generation_latency_ms=telemetry.generation_latency_ms,
                total_latency_ms=total_latency_ms,
                token_usage=token_report,
                citation_verification=cit_result,
                is_cached=False,
            )

            # 5. Commit to Cache (if successful RAG state)
            if self.cache and status in ("SUCCESS", "EMPTY_RETRIEVAL", "THRESHOLD_REFUSAL"):
                self.cache.set(cache_key, gen_result)

            return gen_result

        except BudgetExhaustedError:
            raise
        except Exception as exc:
            if not getattr(telemetry, "_llm_failure_recorded", False) and self.cost_tracker:
                self.cost_tracker.record_failure(error=exc, model_name=model_name)
            total_latency_ms = (time.perf_counter() - t_start) * 1000.0
            logger.error("RAG execution failed for query '%s': %s", question.id, exc)

            return RAGGenerationResult(
                query_id=question.id,
                split=question.split,
                status="API_FAILURE",
                raw_prompt=telemetry.raw_prompt,
                raw_answer="",
                resolved_answer="",
                retrieved_chunks=[],
                initial_candidates=telemetry.initial_candidates,
                sources=[],
                retrieval_latency_ms=telemetry.retrieval_latency_ms,
                reranking_latency_ms=telemetry.reranking_latency_ms,
                generation_latency_ms=telemetry.generation_latency_ms,
                total_latency_ms=total_latency_ms,
                token_usage=TokenUsageReport(token_status="UNAVAILABLE", cost_status="UNAVAILABLE"),
                citation_verification=None,
                is_cached=False,
                error_message=str(exc),
            )
