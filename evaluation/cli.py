import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Enforce offline mode for embedding models during offline evaluation
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pydantic

from evaluation.cache import (
    GenerationCache,
    JudgeCache,
    compute_generation_cache_key,
    compute_judge_cache_key,
)
from evaluation.citation_verifier import CitationVerifier
from evaluation.cost_tracker import BudgetExhaustedError, CostTracker
from evaluation.dataset_loader import UnifiedDatasetLoader
from evaluation.reporter import (
    build_split_summary,
    generate_markdown_scorecard,
    publish_final_manifest,
    save_manifest_checkpoint,
)
from evaluation.retrieval_evaluator import (
    evaluate_query_retrieval,
)
from evaluation.run_store import (
    DuplicateReservationAttemptError,
    RunLockAcquisitionError,
    RunStore,
    StaleOwnerLockLostError,
    TerminalRunStateError,
)
from evaluation.schemas import (
    CostTrackingSummary,
    EnvironmentMetadata,
    EvaluationQuestion,
    EvaluationRunManifest,
    FailureCategory,
    PipelineConfiguration,
    QueryEvaluationRecord,
    RetrievalChunk,
    RunStatus,
    SplitEvaluationSummary,
)

logger = logging.getLogger("evaluation.cli")

PILOT_QUERY_IDS = ["Q01", "Q09", "Q13", "Q18", "Q25"]


class LiveAPINotAuthorizedError(RuntimeError):
    """Raised when an outbound API call is attempted without explicit --allow-live-api authorization."""
    pass


def compute_config_fingerprint(config: Dict[str, Any]) -> str:
    """Computes a deterministic SHA-256 fingerprint for a pipeline configuration."""
    canonical_json = json.dumps(config, sort_keys=True)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16]


def compute_dataset_fingerprint(questions: List[EvaluationQuestion]) -> str:
    """Computes a deterministic SHA-256 fingerprint for the evaluated questions."""
    q_data = [{"id": q.id, "q": q.normalized_question, "split": q.split} for q in questions]
    canonical_json = json.dumps(q_data, sort_keys=True)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16]


def get_environment_metadata() -> EnvironmentMetadata:
    """Captures runtime environment versions."""
    py_ver = platform.python_version()
    plat = platform.platform()
    pydantic_ver = getattr(pydantic, "__version__", None)

    google_genai_ver = None
    try:
        import google.genai as genai
        google_genai_ver = getattr(genai, "__version__", "unknown")
    except ImportError:
        pass

    chromadb_ver = None
    try:
        import chromadb
        chromadb_ver = getattr(chromadb, "__version__", "unknown")
    except ImportError:
        pass

    return EnvironmentMetadata(
        python_version=py_ver,
        google_genai_version=google_genai_ver,
        chromadb_version=chromadb_ver,
        pydantic_version=pydantic_ver,
        platform=plat,
    )


def filter_dataset(
    questions: List[EvaluationQuestion],
    split: str,
    pilot: bool,
) -> List[EvaluationQuestion]:
    """Filters the dataset according to split and pilot mode settings."""
    filtered = questions

    # Split filter
    if split == "leave_policy":
        filtered = [q for q in filtered if "leave_policy" in q.split.lower()]
    elif split == "multi_format":
        filtered = [q for q in filtered if "multiformat" in q.split.lower()]
    elif split == "combined":
        pass  # Keep all 50 questions
    else:
        raise ValueError(f"Unknown split: '{split}'. Expected 'leave_policy', 'multi_format', or 'combined'.")

    # Pilot filter
    if pilot:
        q_map = {q.id: q for q in filtered}
        pilot_questions = []
        for pid in PILOT_QUERY_IDS:
            if pid in q_map:
                pilot_questions.append(q_map[pid])
            else:
                # Find in full questions if not in filtered split
                global_match = next((q for q in questions if q.id == pid), None)
                if global_match:
                    pilot_questions.append(global_match)
        filtered = pilot_questions

    return filtered


def run_evaluation(
    run_id: str,
    mode: str = "full",
    benchmark_split: str = "combined",
    pilot: bool = False,
    resume: bool = False,
    allow_live_api: bool = False,
    max_api_calls: Optional[int] = None,
    max_cost_usd: Optional[float] = None,
    generation_model: str = "gemini-2.5-flash",
    judge_model: str = "gemini-2.5-flash",
    retrieval_k: int = 5,
    db_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
    manifests_dir: Optional[Path] = None,
    rag_service: Optional[Any] = None,
    llm_client: Optional[Any] = None,
    eval_storage_dir: Optional[Union[str, Path]] = None,
    eval_collection_name: Optional[str] = None,
) -> EvaluationRunManifest:
    """
    Core evaluation orchestrator managing run lifecycle, SQLite checkpointing,
    conservative reservation recovery, stage execution, manifest publication,
    and scorecard generation.
    """
    root_dir = Path("experiments")
    db_path = (db_dir or root_dir / "evaluation_runs.db")
    reports_output_dir = (reports_dir or root_dir / "reports")
    manifests_output_dir = (manifests_dir or root_dir / "manifests")

    reports_output_dir.mkdir(parents=True, exist_ok=True)
    manifests_output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Dataset
    loader = UnifiedDatasetLoader()
    loader.load()
    all_questions = loader.get_all_questions()
    selected_questions = filter_dataset(all_questions, benchmark_split, pilot)

    if not selected_questions:
        raise RuntimeError("No questions matched the selected dataset filters.")

    # 2. Config & Fingerprints
    config_dict = {
        "mode": mode,
        "benchmark_split": benchmark_split,
        "pilot": pilot,
        "retrieval_k": retrieval_k,
        "generation_model": generation_model,
        "judge_model": judge_model,
        "max_api_calls": max_api_calls,
        "max_cost_usd": max_cost_usd,
        "allow_live_api": allow_live_api,
    }
    config_fingerprint = compute_config_fingerprint(config_dict)
    dataset_fingerprint = compute_dataset_fingerprint(selected_questions)

    # 3. Initialize Run Store & Acquire Lease
    run_store = RunStore(db_path)
    run_record = run_store.init_run(
        run_id=run_id,
        mode=mode,
        benchmark_split=benchmark_split,
        total_queries=len(selected_questions),
        config=config_dict,
        config_fingerprint=config_fingerprint,
        dataset_fingerprint=dataset_fingerprint,
    )

    owner_token = uuid.uuid4().hex
    owner_pid = os.getpid()
    owner_host = platform.node()

    run_store.acquire_or_takeover_lease(
        run_id=run_id,
        owner_token=owner_token,
        owner_pid=owner_pid,
        owner_host=owner_host,
        lease_duration=60.0,
    )

    query_ids = [q.id for q in selected_questions]
    run_store.init_query_checkpoints(run_id, query_ids)

    # Conservative crash recovery of any uncompleted reservations
    recovered_count = run_store.recover_unreconciled_reservations(run_id)
    if recovered_count > 0:
        logger.info("Conservative recovery: marked %d uncompleted reservations as FAILED_RETAINED", recovered_count)

    # Start periodic background heartbeat thread (fenced with monotonic lease extension)
    stop_heartbeat, heartbeat_thread = run_store.start_heartbeat_thread(
        run_id=run_id,
        owner_token=owner_token,
        interval=15.0,
        lease_duration=60.0,
    )

    # 4. Initialize Cost Tracker & Pipeline Services
    cost_tracker = CostTracker(
        run_id=run_id,
        max_api_calls=max_api_calls,
        max_cost_usd=max_cost_usd,
        db_path=db_path,
    )

    gen_cache_path = db_path.parent / "generation_cache.db"
    judge_cache_path = db_path.parent / "judge_cache.db"
    gen_cache = GenerationCache(gen_cache_path)
    judge_cache = JudgeCache(judge_cache_path)

    # Check if run resumed with already exhausted budget
    if cost_tracker.is_budget_exhausted:
        run_store.update_run_status(run_id, RunStatus.BUDGET_EXHAUSTED.value, owner_token)
        stop_heartbeat.set()
        raise BudgetExhaustedError(
            f"Run '{run_id}' cannot resume: budget ceiling already exhausted ({cost_tracker.exhaustion_reason})."
        )

    # Initialize RAG Service if not provided (defaulting to verified isolated benchmark storage)
    if rag_service is None:
        try:
            from app.rag_service import RAGService
            from app.vectorstore.chroma_store import ChromaVectorStore
            from evaluation.storage_isolation import assert_storage_isolation, assert_collection_isolation

            target_storage_dir = Path(eval_storage_dir or "experiments/storage/exp_baseline_800_120")
            target_col = eval_collection_name or "exp_baseline_800_120"

            if target_storage_dir.exists():
                assert_storage_isolation(target_storage_dir, target_storage_dir.parent)
                assert_collection_isolation(target_col)
                isolated_store = ChromaVectorStore(
                    persist_directory=target_storage_dir,
                    collection_name=target_col,
                )
                rag_service = RAGService(vector_store=isolated_store)
            else:
                rag_service = RAGService()
        except Exception as e:
            logger.warning("Could not initialize default isolated RAGService: %s", e)

    # Build services if full mode
    rag_runner = None
    judge = None
    if mode == "full":
        from evaluation.judge import LLMJudge
        from evaluation.rag_runner import RAGEvaluationRunner

        if rag_service is not None:
            rag_runner = RAGEvaluationRunner(
                rag_service=rag_service,
                cache_path=gen_cache_path,
                cost_tracker=cost_tracker,
                run_id=run_id,
            )
        judge = LLMJudge(
            judge_model=judge_model,
            cache_path=judge_cache_path,
            cost_tracker=cost_tracker,
            llm_client=llm_client,
        )

    # 5. Execution Loop over Queries
    query_records: List[QueryEvaluationRecord] = []

    try:
        for idx, q in enumerate(selected_questions, start=1):
            # Check existing checkpoint
            cp = run_store.get_checkpoint(run_id, q.id)
            if cp and cp["status"] == "COMPLETED" and resume:
                # Already completed in a previous session; load from checkpoint
                logger.info("Query [%d/%d] %s already completed; skipping.", idx, len(selected_questions), q.id)
                retrieval_data = json.loads(cp["retrieval_data_json"]) if cp["retrieval_data_json"] else None
                gen_data = json.loads(cp["generation_data_json"]) if cp["generation_data_json"] else None
                judge_data = json.loads(cp["judge_data_json"]) if cp["judge_data_json"] else None

                record = QueryEvaluationRecord(
                    query_id=q.id,
                    question=q.question,
                    split=q.split,
                    is_answerable=q.ground_truth.is_answerable,
                    status="COMPLETED",
                    retrieval_metrics=retrieval_data.get("metrics") if retrieval_data else None,
                    generation_result=gen_data if gen_data else None,
                    judge_output=judge_data if judge_data else None,
                    generation_attempt_count=cp.get("generation_attempt_count", 0),
                    judge_attempt_count=cp.get("judge_attempt_count", 0),
                )
                query_records.append(record)
                continue

            logger.info("Executing Query [%d/%d]: %s (%s)", idx, len(selected_questions), q.id, q.split)

            rec = QueryEvaluationRecord(
                query_id=q.id,
                question=q.question,
                split=q.split,
                is_answerable=q.ground_truth.is_answerable,
                status="PENDING",
            )

            # Stage 1: Retrieval Evaluation
            retrieved_chunks = []
            if rag_service is not None and hasattr(rag_service, "hybrid_retriever"):
                search_res = rag_service.hybrid_retriever.search(question=q.question, top_k=retrieval_k)
                docs = search_res.get("documents", [[]])[0]
                metas = search_res.get("metadatas", [[]])[0]
                dists = search_res.get("distances", [[]])[0]
                for rank, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
                    retrieved_chunks.append(
                        RetrievalChunk(
                            chunk_id=meta.get("chunk_id", f"c_{rank}"),
                            document=meta.get("source", "unknown"),
                            text=doc,
                            rank=rank,
                            score=1.0 - float(dist) if dist is not None else 1.0,
                            location=meta.get("location"),
                        )
                    )

            ret_metrics = evaluate_query_retrieval(
                question=q,
                retrieved_chunks=retrieved_chunks,
                k_cutoffs=[retrieval_k],
            )
            rec.retrieval_metrics = ret_metrics
            run_store.update_retrieval_checkpoint(
                run_id=run_id,
                query_id=q.id,
                retrieval_data={"metrics": ret_metrics.model_dump()},
                owner_token=owner_token,
            )

            # If Tier 1 (retrieval_only), mark completed and continue
            if mode == "retrieval_only":
                rec.status = "COMPLETED"
                run_store.update_query_status(run_id, q.id, "COMPLETED", None, owner_token)
                query_records.append(rec)
                continue

            # Stage 2: RAG Generation
            gen_attempt = cp.get("generation_attempt_count", 0) if cp else 0
            gen_result = None

            if rag_runner is not None:
                # Check Generation Cache first
                prompt_hash = hashlib.sha256(b"production_rag_prompt_v1").hexdigest()[:16]
                gen_cache_key = compute_generation_cache_key(
                    split_hash=q.split,
                    corpus_fingerprint="corpus_v1",
                    query=q.question,
                    prompt_template_hash=prompt_hash,
                    model_id=generation_model,
                    temperature=0.0,
                    embedder_id="all-MiniLM-L6-v2",
                    reranker_config={"use_reranker": False, "top_k": retrieval_k},
                    retrieval_config={"similarity_threshold": 0.0},
                    similarity_threshold=0.0,
                )
                cached_gen = gen_cache.get(gen_cache_key)

                if cached_gen:
                    gen_result = cached_gen
                    cost_tracker.record_cache_hit()
                    rec.llm_sdk_latency_ms = None  # Strict null for cache hit
                else:
                    # Cache miss: verify live API safety
                    if not allow_live_api:
                        raise LiveAPINotAuthorizedError(
                            "Outbound generation call blocked: --allow-live-api flag was not provided. "
                            "Execution halted to protect live Gemini API."
                        )

                    # Two-Phase Reservation for Generation
                    res_key = run_store.claim_reservation(
                        run_id=run_id,
                        query_id=q.id,
                        stage="generation",
                        attempt_number=gen_attempt,
                        model_name=generation_model,
                        reserved_cost_usd=0.0016,  # Conservative per-call estimate
                        owner_token=owner_token,
                    )
                    cost_tracker.pre_call_reservation(generation_model)
                    run_store.mark_reservation_budget_reserved(res_key, owner_token)

                    # Extend lease before outbound call
                    run_store.extend_lease_for_request(run_id, owner_token, timeout_seconds=60, buffer_seconds=60)
                    run_store.mark_reservation_call_started(res_key, owner_token)

                    try:
                        gen_result = rag_runner.run_query(q, top_k=retrieval_k, split_hash=q.split)
                        run_store.reconcile_reservation(res_key, "COMMITTED", owner_token)
                        rec.llm_sdk_latency_ms = getattr(gen_result, "generation_latency_ms", None)
                    except Exception as e:
                        run_store.reconcile_reservation(res_key, "FAILED_RETAINED", owner_token)
                        raise

            rec.generation_result = gen_result
            rec.generation_attempt_count = gen_attempt + 1

            # Citation Verification
            if gen_result:
                retrieved_chunk_infos = getattr(gen_result, "retrieved_chunks", [])
                raw_ans = getattr(gen_result, "raw_answer", "") or ""
                res_ans = getattr(gen_result, "resolved_answer", "") or ""
                cit_res = CitationVerifier.verify_citations(
                    question=q,
                    raw_answer=raw_ans,
                    resolved_answer=res_ans,
                    retrieved_chunks=retrieved_chunk_infos,
                )
                rec.citation_verification = cit_res

            run_store.update_generation_checkpoint(
                run_id=run_id,
                query_id=q.id,
                generation_data=gen_result.model_dump() if gen_result else None,
                attempt_count=rec.generation_attempt_count,
                failure_category=None,
                retry_eligibility=True,
                owner_token=owner_token,
            )

            # Stage 3: LLM Judge
            judge_attempt = cp.get("judge_attempt_count", 0) if cp else 0
            judge_res = None

            if judge is not None and gen_result is not None:
                # Enforce live API authorization guard on judge execution
                if not allow_live_api and not callable(judge.client):
                    from evaluation.cache import compute_judge_cache_key

                    gt = q.ground_truth
                    retrieved_dict = [c.model_dump() for c in gen_result.retrieved_chunks]
                    citations_dict = (
                        [c.model_dump() for c in gen_result.citation_verification.citations]
                        if gen_result.citation_verification
                        else []
                    )
                    j_key = compute_judge_cache_key(
                        query_id=q.id,
                        query_text=q.question,
                        split_id=q.split,
                        provenance_record=q.provenance.model_dump(),
                        is_answerable=gt.is_answerable,
                        expected_answer=gt.expected_answer,
                        relevant_documents=gt.relevant_documents,
                        relevant_locations=gt.relevant_locations,
                        evidence_passages=gt.evidence_passages,
                        raw_answer=gen_result.raw_answer,
                        resolved_answer=gen_result.resolved_answer,
                        retrieved_chunks=retrieved_dict,
                        citation_verifications=citations_dict,
                        judge_model_id=judge.judge_model,
                        judge_prompt_version=judge.prompt_version,
                        schema_version=judge.schema_version,
                        temperature=judge.temperature,
                    )
                    if not (judge.cache and judge.cache.get(j_key)):
                        raise LiveAPINotAuthorizedError(
                            "Outbound judge call blocked: --allow-live-api flag was not provided. "
                            "Execution halted to protect live Gemini API."
                        )

                # Two-Phase Reservation for Judge
                res_key_judge = run_store.claim_reservation(
                    run_id=run_id,
                    query_id=q.id,
                    stage="judge",
                    attempt_number=judge_attempt,
                    model_name=judge_model,
                    reserved_cost_usd=0.0016,
                    owner_token=owner_token,
                )
                run_store.extend_lease_for_request(run_id, owner_token, timeout_seconds=60, buffer_seconds=60)
                run_store.mark_reservation_call_started(res_key_judge, owner_token)

                try:
                    judge_res = judge.evaluate_query(q, gen_result)
                    run_store.reconcile_reservation(res_key_judge, "COMMITTED", owner_token)
                    if getattr(judge_res, "is_cached", False):
                        rec.judge_sdk_latency_ms = None
                except Exception as e:
                    run_store.reconcile_reservation(res_key_judge, "FAILED_RETAINED", owner_token)
                    raise

            rec.judge_output = judge_res
            rec.judge_attempt_count = judge_attempt + 1

            run_store.update_judge_checkpoint(
                run_id=run_id,
                query_id=q.id,
                judge_data=judge_res.model_dump() if judge_res else None,
                attempt_count=rec.judge_attempt_count,
                failure_category=None,
                retry_eligibility=True,
                owner_token=owner_token,
            )

            rec.status = "COMPLETED"
            run_store.update_query_status(run_id, q.id, "COMPLETED", None, owner_token)
            query_records.append(rec)

        # Mark Run Completed
        run_store.update_run_status(run_id, RunStatus.COMPLETED.value, owner_token)

    except BudgetExhaustedError as e:
        logger.warning("Run '%s' halted: %s", run_id, e)
        run_store.update_run_status(run_id, RunStatus.BUDGET_EXHAUSTED.value, owner_token)
        raise
    except Exception as e:
        logger.error("Run '%s' encountered error: %s", run_id, e)
        run_store.update_run_status(run_id, RunStatus.FAILED.value, owner_token)
        raise
    finally:
        # Stop background heartbeat thread cleanly
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=2.0)

    # 6. Build Manifest & Split Summaries
    now_iso = datetime.now(timezone.utc).isoformat()
    raw_summary = cost_tracker.get_summary()

    # Partition records by benchmark split
    split_records: Dict[str, List[QueryEvaluationRecord]] = {}
    for r in query_records:
        s_key = "leave_policy" if "leave_policy" in r.split.lower() else "multi_format"
        split_records.setdefault(s_key, []).append(r)

    split_summaries: Dict[str, SplitEvaluationSummary] = {}
    for s_name, s_recs in split_records.items():
        split_summaries[s_name] = build_split_summary(s_name, s_recs, k=retrieval_k)

    # If combined split requested and we have both, add combined summary
    if len(split_records) > 1:
        split_summaries["combined"] = build_split_summary("combined", query_records, k=retrieval_k)

    pipeline_cfg = PipelineConfiguration(
        mode=mode,
        benchmark_split=benchmark_split,
        chunk_size=800,
        chunk_overlap=120,
        retrieval_k=retrieval_k,
        generation_model=generation_model,
        judge_model=judge_model,
        max_api_calls=max_api_calls,
        max_cost_usd=max_cost_usd,
        allow_live_api=allow_live_api,
    )

    manifest = EvaluationRunManifest(
        run_id=run_id,
        status=RunStatus.COMPLETED.value,
        configuration_fingerprint=config_fingerprint,
        dataset_fingerprint=dataset_fingerprint,
        created_at=run_record["created_at"],
        completed_at=now_iso,
        environment=get_environment_metadata(),
        configuration=pipeline_cfg,
        accounting=raw_summary,
        split_summaries=split_summaries,
        query_records=query_records,
    )

    # 7. Publish Manifest & Scorecard
    publish_final_manifest(manifest, manifests_output_dir)
    generate_markdown_scorecard(manifest, reports_output_dir)

    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    """CLI Entry point for running and reporting evaluations."""
    parser = argparse.ArgumentParser(
        description="Enterprise RAG Evaluation CLI & Reporting Framework (Phase B3.5)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tier1-retrieval-only",
        action="store_true",
        help="Execute Stage 1 retrieval evaluation only (no LLM generation or judge).",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Execute representative 5-question pilot (Q01, Q09, Q13, Q18, Q25).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Execute full 3-stage evaluation (retrieval, generation, judge).",
    )
    parser.add_argument(
        "--split",
        choices=["combined", "leave_policy", "multi_format"],
        default="combined",
        help="Benchmark split to evaluate.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Unique identifier for the evaluation run session.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from existing checkpoints.",
    )
    parser.add_argument(
        "--allow-live-api",
        action="store_true",
        help="Explicit local opt-in to allow outbound Gemini API network requests.",
    )
    parser.add_argument(
        "--max-api-calls",
        type=int,
        default=None,
        help="Maximum outbound API call ceiling for this run session.",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Maximum cost budget in USD for this run session.",
    )
    parser.add_argument(
        "--generation-model",
        type=str,
        default="gemini-2.5-flash",
        help="Model name for RAG answer generation.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gemini-2.5-flash",
        help="Model name for LLM judge evaluation.",
    )
    parser.add_argument(
        "--retrieval-k",
        type=int,
        default=5,
        help="Top-K cutoff for retrieval evaluation.",
    )
    parser.add_argument(
        "--eval-storage-dir",
        type=str,
        default="experiments/storage/exp_baseline_800_120",
        help="Path to isolated evaluation ChromaDB storage directory.",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default="exp_baseline_800_120",
        help="Isolated evaluation ChromaDB collection name.",
    )

    args = parser.parse_args(argv)

    run_id = args.run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    mode = "retrieval_only" if args.tier1_retrieval_only else "full"

    print("=" * 70)
    print(" Enterprise RAG Platform — Evaluation Framework (Phase B3.5)")
    print("=" * 70)
    print(f" Run ID:          {run_id}")
    print(f" Mode:            {mode}")
    print(f" Split:           {args.split}")
    print(f" Pilot Mode:      {'Enabled (5 queries)' if args.pilot else 'Disabled'}")
    print(f" Resume:          {args.resume}")
    print(f" Allow Live API:  {args.allow_live_api}")
    print(f" Max API Calls:   {args.max_api_calls or 'Unlimited'}")
    print(f" Max Cost (USD):  {f'${args.max_cost_usd:.4f}' if args.max_cost_usd else 'Unlimited'}")
    print("=" * 70)

    try:
        manifest = run_evaluation(
            run_id=run_id,
            mode=mode,
            benchmark_split=args.split,
            pilot=args.pilot,
            resume=args.resume,
            allow_live_api=args.allow_live_api,
            max_api_calls=args.max_api_calls,
            max_cost_usd=args.max_cost_usd,
            generation_model=args.generation_model,
            judge_model=args.judge_model,
            retrieval_k=args.retrieval_k,
            eval_storage_dir=args.eval_storage_dir,
            eval_collection_name=args.collection_name,
        )
        print("\nEvaluation Run Completed Successfully!")
        print(f"Status: {manifest.status}")
        print(f"Completed Queries: {len(manifest.query_records)}")
        print(f"Final Manifest: experiments/manifests/manifest_{run_id}_final.json")
        print(f"Scorecard:      experiments/reports/scorecard_{run_id}.md")
        return 0
    except LiveAPINotAuthorizedError as e:
        print(f"\n[SAFETY HALT] {e}")
        return 2
    except BudgetExhaustedError as e:
        print(f"\n[BUDGET EXHAUSTED] {e}")
        return 3
    except Exception as e:
        print(f"\n[ERROR] Evaluation failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
