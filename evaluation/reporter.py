import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from evaluation.schemas import (
    EvaluationRunManifest,
    QueryEvaluationRecord,
    SplitEvaluationSummary,
)

logger = logging.getLogger(__name__)


class ReporterError(Exception):
    """Base exception for reporter operations."""
    pass


class RunManifestCollisionError(ReporterError):
    """Raised when an immutable final manifest destination already exists."""
    pass


class RunManifestPublishError(ReporterError):
    """Raised when atomic manifest publication fails or is unsupported."""
    pass


def publish_final_manifest(
    manifest: EvaluationRunManifest,
    output_dir: Path,
) -> Path:
    """
    Atomically publishes the final immutable JSON evaluation manifest.
    Guarantees no-overwrite semantics:
      - On Windows: Uses os.rename() which natively fails with FileExistsError.
      - On POSIX: Uses os.link() which atomically hard-links without overwrite.
      - Never falls back to os.replace().
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = manifest.run_id
    final_path = output_dir / f"manifest_{run_id}_final.json"
    temp_path = output_dir / f"manifest_{run_id}_final.json.{uuid.uuid4().hex}.tmp"

    manifest_json = manifest.model_dump_json(indent=2)

    try:
        # 1. Write full contents to unique sibling temp file
        with open(temp_path, "w", encoding="utf-8") as f:
            f.write(manifest_json)
            f.flush()
            os.fsync(f.fileno())

        # 2. Atomic publish
        if sys.platform == "win32":
            try:
                os.rename(temp_path, final_path)
            except FileExistsError:
                raise RunManifestCollisionError(
                    f"Immutable final manifest '{final_path}' already exists. Overwrite is strictly forbidden."
                )
        else:
            try:
                os.link(temp_path, final_path)
                temp_path.unlink(missing_ok=True)
            except FileExistsError:
                raise RunManifestCollisionError(
                    f"Immutable final manifest '{final_path}' already exists. Overwrite is strictly forbidden."
                )
            except (PermissionError, NotImplementedError) as e:
                raise RunManifestPublishError(
                    f"Atomic hard-link publication unsupported on this filesystem: {e}"
                )

            # Best-effort directory entry sync on POSIX
            if hasattr(os, "O_DIRECTORY"):
                try:
                    dir_fd = os.open(str(output_dir), os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    pass

        return final_path

    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def save_manifest_checkpoint(
    manifest: EvaluationRunManifest,
    output_dir: Path,
    step: int,
) -> Path:
    """Saves a point-in-time intermediate manifest snapshot."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = manifest.run_id
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    target_path = output_dir / f"manifest_{run_id}_checkpoint_{step}_{ts}.json"
    temp_path = output_dir / f"{target_path.name}.{uuid.uuid4().hex}.tmp"

    manifest_json = manifest.model_dump_json(indent=2)

    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            f.write(manifest_json)
            f.flush()
            os.fsync(f.fileno())

        if sys.platform == "win32":
            os.rename(temp_path, target_path)
        else:
            os.link(temp_path, target_path)
            temp_path.unlink(missing_ok=True)
        return target_path
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def clean_orphaned_manifest_temps(
    output_dir: Path,
    active_run_ids: Optional[Set[str]] = None,
    max_age_seconds: float = 3600.0,
) -> int:
    """
    Safely cleans up orphaned manifest temporary files.
    Does not delete temporary files belonging to active runs or newer than max_age_seconds.
    """
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return 0

    active_ids = active_run_ids or set()
    now = time.time()
    cleaned = 0

    for p in output_dir.glob("manifest_*_final.json.*.tmp"):
        try:
            mtime = p.stat().st_mtime
            if (now - mtime) < max_age_seconds:
                continue

            # Extract run_id from filename: manifest_<run_id>_final.json.<uuid>.tmp
            parts = p.name.split("_")
            if len(parts) >= 2:
                run_id = parts[1]
                if run_id in active_ids:
                    continue

            p.unlink(missing_ok=True)
            cleaned += 1
        except OSError:
            pass

    return cleaned


def build_split_summary(
    split_name: str,
    records: List[QueryEvaluationRecord],
    k: int = 5,
) -> SplitEvaluationSummary:
    """
    Computes macro-averaged metrics for a benchmark split.
    Preserves nulls without coercing undefined dimensions to 0.0.
    """
    query_count = len(records)
    answerable_count = sum(1 for r in records if r.is_answerable)
    unanswerable_count = query_count - answerable_count

    # 1. Retrieval Metrics
    doc_recalls = []
    ev_recoveries = []
    std_precisions = []
    obs_precisions = []
    chunk_recalls = []
    mrrs = []
    ndcgs = []

    for r in records:
        if r.retrieval_metrics:
            rm = r.retrieval_metrics
            doc_map = getattr(rm, "doc_recall_at_k", {}) or getattr(rm, "document_recall_at_k", {}) or {}
            if k in doc_map and doc_map[k] is not None:
                doc_recalls.append(doc_map[k])

            ev_map = getattr(rm, "relevant_evidence_recovery_at_k", {}) or getattr(rm, "evidence_recovery_at_k", {}) or {}
            if k in ev_map and ev_map[k] is not None:
                ev_recoveries.append(ev_map[k])

            if rm.standard_precision_at_k and k in rm.standard_precision_at_k:
                val = rm.standard_precision_at_k[k]
                if val is not None:
                    std_precisions.append(val)
            if rm.observed_precision_at_k and k in rm.observed_precision_at_k:
                val = rm.observed_precision_at_k[k]
                if val is not None:
                    obs_precisions.append(val)
            if rm.chunk_recall_at_k and k in rm.chunk_recall_at_k:
                val = rm.chunk_recall_at_k[k]
                if val is not None:
                    chunk_recalls.append(val)

            mrr_val = getattr(rm, "mrr", None)
            if mrr_val is not None:
                mrrs.append(mrr_val)
            elif hasattr(rm, "mrr_at_k") and getattr(rm, "mrr_at_k") and k in getattr(rm, "mrr_at_k"):
                val = getattr(rm, "mrr_at_k")[k]
                if val is not None:
                    mrrs.append(val)

            if rm.ndcg_at_k and k in rm.ndcg_at_k:
                val = rm.ndcg_at_k[k]
                if val is not None:
                    ndcgs.append(val)

    def _mean(vals: List[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 4) if vals else None

    # Determine nDCG annotation type
    ndcg_type = "document_proxy" if "leave_policy" in split_name.lower() else "evidence"

    # 2. Generation & Citation Metrics
    gen_latencies = []
    cit_resolutions = []
    cit_doc_alignments = []
    cit_loc_alignments = []
    cit_semantic_supports = []

    for r in records:
        if r.llm_sdk_latency_ms is not None:
            gen_latencies.append(r.llm_sdk_latency_ms)
        if r.citation_verification:
            cv = r.citation_verification
            if cv.citation_resolution_rate is not None:
                cit_resolutions.append(cv.citation_resolution_rate)
            if cv.citation_document_accuracy is not None:
                cit_doc_alignments.append(cv.citation_document_accuracy)
            if cv.citation_location_accuracy is not None:
                cit_loc_alignments.append(cv.citation_location_accuracy)

    # 3. Judge Metrics
    correctness_scores = []
    raw_faith_scores = []
    ver_faith_scores = []
    relevance_scores = []
    completeness_scores = []
    refusal_approp_scores = []
    claim_supp_rates = []

    for r in records:
        if r.judge_output:
            jo = r.judge_output
            correctness_scores.append(jo.correctness_score)
            raw_faith_scores.append(jo.raw_faithfulness_score)
            ver_faith_scores.append(jo.verified_faithfulness_score)
            relevance_scores.append(jo.relevance_score)
            completeness_scores.append(jo.completeness_score)
            refusal_approp_scores.append(jo.refusal_appropriateness)
            if jo.claim_evidence_support_rate is not None:
                claim_supp_rates.append(jo.claim_evidence_support_rate)
            if jo.citation_semantic_support_rate is not None:
                cit_semantic_supports.append(jo.citation_semantic_support_rate)

    return SplitEvaluationSummary(
        split_name=split_name,
        query_count=query_count,
        answerable_count=answerable_count,
        unanswerable_count=unanswerable_count,
        document_recall_at_k=_mean(doc_recalls),
        evidence_recovery_at_k=_mean(ev_recoveries),
        standard_precision_at_k=_mean(std_precisions),
        observed_precision_at_k=_mean(obs_precisions),
        chunk_recall_at_k=_mean(chunk_recalls),
        mrr_at_k=_mean(mrrs),
        ndcg_at_k=_mean(ndcgs),
        ndcg_annotation_type=ndcg_type,
        mean_generation_latency_ms=_mean(gen_latencies),
        citation_resolution_rate=_mean(cit_resolutions),
        citation_document_alignment_rate=_mean(cit_doc_alignments),
        citation_location_alignment_rate=_mean(cit_loc_alignments),
        citation_semantic_support_rate=_mean(cit_semantic_supports),
        mean_answer_correctness=_mean(correctness_scores),
        mean_raw_faithfulness=_mean(raw_faith_scores),
        mean_verified_faithfulness=_mean(ver_faith_scores),
        mean_relevance=_mean(relevance_scores),
        mean_completeness=_mean(completeness_scores),
        mean_refusal_appropriateness=_mean(refusal_approp_scores),
        mean_claim_evidence_support_rate=_mean(claim_supp_rates),
    )


def generate_markdown_scorecard(
    manifest: EvaluationRunManifest,
    output_dir: Path,
) -> Path:
    """
    Renders an auditable GitHub-flavored Markdown scorecard and saves it atomically.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = manifest.run_id
    target_path = output_dir / f"scorecard_{run_id}.md"
    temp_path = output_dir / f"{target_path.name}.{uuid.uuid4().hex}.tmp"

    def _fmt(val: Optional[float], pct: bool = False, nd: int = 4) -> str:
        if val is None:
            return "N/A"
        if pct:
            return f"{val * 100:.1f}%"
        return f"{val:.{nd}f}"

    lines: List[str] = []
    lines.append(f"# Evaluation Scorecard — Run: `{run_id}`")
    lines.append("")
    lines.append(f"> **Status:** `{manifest.status}` | **Mode:** `{manifest.configuration.mode}` | **Split:** `{manifest.configuration.benchmark_split}`")
    lines.append(f"> **Created:** `{manifest.created_at}` | **Completed:** `{manifest.completed_at or 'In Progress'}`")
    lines.append(f"> **Platform:** `{manifest.environment.platform}` | **Python:** `{manifest.environment.python_version}` | **google-genai:** `{manifest.environment.google_genai_version or 'N/A'}`")
    lines.append("")

    # Integrity Fingerprints
    lines.append("### Integrity Fingerprints")
    lines.append(f"- **Configuration SHA-256:** `{manifest.configuration_fingerprint}`")
    lines.append(f"- **Dataset SHA-256:** `{manifest.dataset_fingerprint}`")
    lines.append("")

    # Accounting Table
    acc = manifest.accounting
    lines.append("## 1. Resource & Budget Accounting")
    lines.append("| Metric | Value | Budget Limit | Status |")
    lines.append("| :--- | :--- | :--- | :--- |")
    lines.append(f"| **Outbound API Calls** | {acc.total_outbound_calls} | {manifest.configuration.max_api_calls or 'Unlimited'} | {'Exhausted' if acc.is_budget_exhausted and 'call' in (acc.exhaustion_reason or '').lower() else 'Within Budget'} |")
    lines.append(f"| **Committed Cost (USD)** | ${acc.committed_cost_usd:.4f} | {f'${manifest.configuration.max_cost_usd:.4f}' if manifest.configuration.max_cost_usd else 'Unlimited'} | {'Exhausted' if acc.is_budget_exhausted and 'cost' in (acc.exhaustion_reason or '').lower() else 'Within Budget'} |")
    lines.append(f"| **Reserved Cost (USD)** | ${acc.reserved_cost_usd:.4f} | — | Outstanding Reservations |")
    lines.append(f"| **Cached Requests** | {acc.cached_requests} | — | Free (Zero Spend) |")
    lines.append(f"| **Total Tokens** | {acc.total_tokens:,} (Prompt: {acc.total_prompt_tokens:,}, Output: {acc.total_completion_tokens:,}) | — | — |")
    lines.append(f"| **HTTP 429 Errors** | {acc.errors_429} | — | Rate Limits Handled |")
    lines.append(f"| **Timeout Errors** | {acc.errors_timeout} | — | Timeouts Handled |")
    lines.append(f"| **HTTP 5xx Errors** | {acc.errors_5xx} | — | Upstream Errors Handled |")
    lines.append(f"| **Other Errors** | {acc.errors_other} | — | Other Failures Handled |")
    lines.append("")

    # Split-wise Retrieval Table
    k = manifest.configuration.retrieval_k
    lines.append(f"## 2. Split-Wise Retrieval Performance (@{k})")
    lines.append("| Benchmark Split | Queries (Ans / Unans) | Document Recall | Evidence Recovery | Standard Precision | Observed Precision | MRR | nDCG | nDCG Type |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for s_name, s_summary in manifest.split_summaries.items():
        lines.append(
            f"| **{s_name}** | {s_summary.query_count} ({s_summary.answerable_count} / {s_summary.unanswerable_count}) | "
            f"{_fmt(s_summary.document_recall_at_k, pct=True)} | "
            f"{_fmt(s_summary.evidence_recovery_at_k, pct=True)} | "
            f"{_fmt(s_summary.standard_precision_at_k, pct=True)} | "
            f"{_fmt(s_summary.observed_precision_at_k, pct=True)} | "
            f"{_fmt(s_summary.mrr_at_k)} | "
            f"{_fmt(s_summary.ndcg_at_k)} | "
            f"{'Document Proxy' if s_summary.ndcg_annotation_type == 'document_proxy' else 'Evidence Passages'} |"
        )
    lines.append("")
    lines.append("> [!NOTE]")
    lines.append("> In the **leave_policy** benchmark, target annotations exist at the document level (`Leanworx-Leave-Policy-09042026.pdf`) rather than granular passages. `Evidence Recovery` is reported as `N/A` and `nDCG` evaluates document-level proxy ranking.")
    lines.append("")

    # Split-wise Generation & Citation Table (if full mode)
    if manifest.configuration.mode == "full":
        lines.append("## 3. Split-Wise Generation & Citation Alignment")
        lines.append("| Benchmark Split | Mean SDK Latency | Citation Resolution | Document Alignment | Location Alignment | Semantic Support (Stage 3) |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for s_name, s_summary in manifest.split_summaries.items():
            sdk_lat = f"{s_summary.mean_generation_latency_ms:.1f} ms" if s_summary.mean_generation_latency_ms else "N/A (cached)"
            lines.append(
                f"| **{s_name}** | {sdk_lat} | "
                f"{_fmt(s_summary.citation_resolution_rate, pct=True)} | "
                f"{_fmt(s_summary.citation_document_alignment_rate, pct=True)} | "
                f"{_fmt(s_summary.citation_location_alignment_rate, pct=True)} | "
                f"{_fmt(s_summary.citation_semantic_support_rate, pct=True)} |"
            )
        lines.append("")

        lines.append("## 4. Structured Evidence-Based Judge Evaluation")
        lines.append("| Benchmark Split | Correctness | Raw Faithfulness | Verified Faithfulness | Relevance | Completeness | Refusal Approp. | Claim Support Rate |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for s_name, s_summary in manifest.split_summaries.items():
            lines.append(
                f"| **{s_name}** | "
                f"{_fmt(s_summary.mean_answer_correctness)} | "
                f"{_fmt(s_summary.mean_raw_faithfulness)} | "
                f"{_fmt(s_summary.mean_verified_faithfulness)} | "
                f"{_fmt(s_summary.mean_relevance)} | "
                f"{_fmt(s_summary.mean_completeness)} | "
                f"{_fmt(s_summary.mean_refusal_appropriateness)} | "
                f"{_fmt(s_summary.mean_claim_evidence_support_rate, pct=True)} |"
            )
        lines.append("")

    scorecard_md = "\n".join(lines)

    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            f.write(scorecard_md)
            f.flush()
            os.fsync(f.fileno())

        if sys.platform == "win32":
            # For scorecards, os.replace is safe and appropriate as reports can be regenerated
            os.replace(temp_path, target_path)
        else:
            os.replace(temp_path, target_path)
        return target_path
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
