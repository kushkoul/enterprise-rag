import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

from evaluation.schemas import (
    CitationReference,
    CitationVerificationResult,
    EvaluationJudgeOutput,
    RAGGenerationResult,
    RetrievedChunkInfo,
    TokenUsageReport,
)


def compute_generation_cache_key(
    split_hash: str,
    corpus_fingerprint: str,
    query: str,
    prompt_template_hash: str,
    model_id: str,
    temperature: float,
    embedder_id: str,
    reranker_config: Dict[str, Any],
    retrieval_config: Dict[str, Any],
    similarity_threshold: float,
) -> str:
    """
    Computes a cryptographic SHA-256 cache key from all generation and retrieval inputs.
    Any variation in model, prompt, corpus, index, weights, or thresholds produces a new key.
    """
    key_dict = {
        "split_hash": str(split_hash),
        "corpus_fingerprint": str(corpus_fingerprint),
        "query": str(query).strip(),
        "prompt_template_hash": str(prompt_template_hash),
        "model_id": model_id if isinstance(model_id, str) else "mock_model",
        "temperature": round(float(temperature), 4),
        "embedder_id": str(embedder_id),
        "reranker_config": reranker_config,
        "retrieval_config": retrieval_config,
        "similarity_threshold": round(float(similarity_threshold), 4),
    }
    serialized = json.dumps(key_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class GenerationCache:
    """
    Disk-backed SQLite persistent store for RAG generation outputs and telemetry.
    Ensures zero duplicate API spend across re-runs.
    Never caches API failures or transient errors.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_generation_cache (
                    cache_key TEXT PRIMARY KEY,
                    query_id TEXT,
                    split TEXT,
                    status TEXT,
                    raw_prompt TEXT,
                    raw_answer TEXT,
                    resolved_answer TEXT,
                    retrieved_chunks_json TEXT,
                    initial_candidates_json TEXT,
                    sources_json TEXT,
                    retrieval_latency_ms REAL,
                    reranking_latency_ms REAL,
                    generation_latency_ms REAL,
                    total_latency_ms REAL,
                    token_usage_json TEXT,
                    citation_verification_json TEXT,
                    timestamp TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def get(self, cache_key: str) -> Optional[RAGGenerationResult]:
        """Looks up a cached generation result by cache key. Returns None on miss."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT
                    query_id, split, status, raw_prompt, raw_answer, resolved_answer,
                    retrieved_chunks_json, initial_candidates_json, sources_json,
                    retrieval_latency_ms, reranking_latency_ms, generation_latency_ms,
                    total_latency_ms, token_usage_json, citation_verification_json
                FROM rag_generation_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            )
            row = cursor.fetchone()
            if not row:
                return None

            (
                qid, split, status, raw_prompt, raw_ans, res_ans,
                chunks_json, initial_json, sources_json,
                ret_lat, rerank_lat, gen_lat, tot_lat,
                token_json, cit_json,
            ) = row

            chunks = [RetrievedChunkInfo(**c) for c in json.loads(chunks_json or "[]")]
            initial = [RetrievedChunkInfo(**c) for c in json.loads(initial_json or "[]")]
            sources = json.loads(sources_json or "[]")
            token_usage = TokenUsageReport(**json.loads(token_json or "{}"))
            cit_ver = CitationVerificationResult(**json.loads(cit_json)) if cit_json else None

            return RAGGenerationResult(
                query_id=qid,
                split=split,
                status=status,
                raw_prompt=raw_prompt or "",
                raw_answer=raw_ans or "",
                resolved_answer=res_ans or "",
                retrieved_chunks=chunks,
                initial_candidates=initial,
                sources=sources,
                retrieval_latency_ms=ret_lat or 0.0,
                reranking_latency_ms=rerank_lat or 0.0,
                generation_latency_ms=gen_lat or 0.0,
                total_latency_ms=tot_lat or 0.0,
                token_usage=token_usage,
                citation_verification=cit_ver,
                is_cached=True,
            )

    def set(self, cache_key: str, result: RAGGenerationResult) -> None:
        """
        Stores a completed generation result into the SQLite cache.
        Refuses to cache failed requests or transient API failures.
        """
        if result.status == "API_FAILURE":
            return

        chunks_json = json.dumps([c.model_dump() for c in result.retrieved_chunks])
        initial_json = json.dumps([c.model_dump() for c in result.initial_candidates])
        sources_json = json.dumps(result.sources)
        token_json = json.dumps(result.token_usage.model_dump())
        cit_json = json.dumps(result.citation_verification.model_dump()) if result.citation_verification else None

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO rag_generation_cache (
                    cache_key, query_id, split, status, raw_prompt, raw_answer, resolved_answer,
                    retrieved_chunks_json, initial_candidates_json, sources_json,
                    retrieval_latency_ms, reranking_latency_ms, generation_latency_ms,
                    total_latency_ms, token_usage_json, citation_verification_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    result.query_id,
                    result.split,
                    result.status,
                    result.raw_prompt,
                    result.raw_answer,
                    result.resolved_answer,
                    chunks_json,
                    initial_json,
                    sources_json,
                    result.retrieval_latency_ms,
                    result.reranking_latency_ms,
                    result.generation_latency_ms,
                    result.total_latency_ms,
                    token_json,
                    cit_json,
                ),
            )
            conn.commit()


def compute_judge_cache_key(
    query_id: str,
    query_text: str,
    split_id: str,
    provenance_record: Dict[str, Any],
    is_answerable: bool,
    expected_answer: Optional[str],
    relevant_documents: List[str],
    relevant_locations: List[str],
    evidence_passages: List[str],
    raw_answer: str,
    resolved_answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    citation_verifications: List[Dict[str, Any]],
    judge_model_id: str,
    judge_prompt_version: str,
    schema_version: str = "v1.0",
    temperature: float = 0.0,
) -> str:
    """
    Computes a cryptographic SHA-256 cache key from all judge inputs.
    Any variation in ground truth, evidence passages, queries, answers,
    retrieved chunk texts/locations, prompt version, or model parameters invalidates the key.
    """
    payload = {
        "query_id": str(query_id),
        "query_text": str(query_text).strip(),
        "split_id": str(split_id),
        "provenance": provenance_record,
        "ground_truth": {
            "is_answerable": bool(is_answerable),
            "expected_answer": (expected_answer or "").strip(),
            "relevant_documents": sorted([str(d).strip() for d in relevant_documents if d]),
            "relevant_locations": sorted([str(l).strip() for l in relevant_locations if l]),
            "evidence_passages": sorted([str(p).strip() for p in evidence_passages if str(p).strip()]),
        },
        "answer": {
            "raw_answer": str(raw_answer or "").strip(),
            "resolved_answer": str(resolved_answer or "").strip(),
        },
        "retrieved_context": [
            {
                "chunk_id": str(c.get("chunk_id", "")),
                "document": str(c.get("document", "")),
                "location": str(c.get("location", "")),
                "text": str(c.get("text", "")).strip(),
                "rank": int(c.get("final_rank", 0)),
            }
            for c in sorted(retrieved_chunks, key=lambda x: x.get("final_rank", 0))
        ],
        "citations": citation_verifications,
        "config": {
            "judge_model_id": str(judge_model_id),
            "judge_prompt_version": str(judge_prompt_version),
            "schema_version": str(schema_version),
            "temperature": round(float(temperature), 4),
        },
    }
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


class JudgeCache:
    """
    Disk-backed SQLite persistent store for LLM Judge evaluation outputs.
    Ensures zero duplicate API spend across re-runs.
    Never caches API failures, malformed responses, or transient errors.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_judge_cache (
                    cache_key TEXT PRIMARY KEY,
                    query_id TEXT NOT NULL,
                    split_id TEXT NOT NULL,
                    judge_model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    correctness_score REAL NOT NULL,
                    raw_faithfulness_score REAL NOT NULL,
                    verified_faithfulness_score REAL NOT NULL,
                    relevance_score REAL NOT NULL,
                    completeness_score REAL NOT NULL,
                    is_refusal INTEGER NOT NULL,
                    refusal_scenario TEXT NOT NULL,
                    refusal_appropriateness REAL NOT NULL,
                    total_claims_count INTEGER NOT NULL,
                    supported_claims_count INTEGER NOT NULL,
                    claim_evidence_support_rate REAL,
                    citation_semantic_support_rate REAL,
                    judge_output_json TEXT NOT NULL,
                    timestamp TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def get(self, cache_key: str) -> Optional[EvaluationJudgeOutput]:
        """Looks up a cached judge evaluation result by cache key. Returns None on miss."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT judge_output_json
                FROM llm_judge_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            )
            row = cursor.fetchone()
            if not row or not row[0]:
                return None

            try:
                data = json.loads(row[0])
                data["is_cached"] = True
                return EvaluationJudgeOutput.model_validate(data)
            except Exception:
                return None

    def set(self, cache_key: str, result: EvaluationJudgeOutput) -> None:
        """
        Stores a completed, validated judge evaluation result into the SQLite cache.
        Refuses to cache failed requests or unhandled errors.
        """
        if getattr(result, "error_message", None):
            return

        result_dict = result.model_dump()
        result_dict["is_cached"] = True
        output_json = json.dumps(result_dict)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_judge_cache (
                    cache_key, query_id, split_id, judge_model, prompt_version, schema_version,
                    correctness_score, raw_faithfulness_score, verified_faithfulness_score,
                    relevance_score, completeness_score, is_refusal, refusal_scenario,
                    refusal_appropriateness, total_claims_count, supported_claims_count,
                    claim_evidence_support_rate, citation_semantic_support_rate,
                    judge_output_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    result.query_id,
                    result.split_id,
                    result.judge_model,
                    result.prompt_version,
                    result.schema_version,
                    result.correctness_score,
                    result.raw_faithfulness_score,
                    result.verified_faithfulness_score,
                    result.relevance_score,
                    result.completeness_score,
                    1 if result.is_refusal else 0,
                    result.refusal_scenario,
                    result.refusal_appropriateness,
                    result.total_claims_count,
                    result.supported_claims_count,
                    result.claim_evidence_support_rate,
                    result.citation_semantic_support_rate,
                    output_json,
                ),
            )
            conn.commit()
