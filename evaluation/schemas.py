from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class ProvenanceRecord(BaseModel):
    """Tracks the exact file origin and source ID of an evaluation question."""
    source_file: str = Field(description="Relative path of origin dataset file.")
    source_id: str = Field(description="Original ID in the source file, or generated identifier.")
    source_format: str = Field(default="unknown", description="Original format annotation (pdf, docx, txt, none).")


class GroundTruthAnnotation(BaseModel):
    """Ground truth expectations and target locations for evaluation."""
    is_answerable: bool = Field(description="True if the question can be answered from the corpus.")
    expected_answer: Optional[str] = Field(default=None, description="Gold answer text, or None for unanswerable questions.")
    relevant_documents: List[str] = Field(default_factory=list, description="Target document filenames.")
    relevant_locations: List[str] = Field(default_factory=list, description="Target sections, pages, or line annotations.")
    evidence_passages: List[str] = Field(default_factory=list, description="Verbatim ground-truth textual excerpts.")


class EvaluationQuestion(BaseModel):
    """Unified evaluation question schema supporting both benchmark and regression splits."""
    id: str = Field(description="Unique question identifier (e.g. 'LP-01', 'Q01').")
    split: str = Field(description="Dataset split ('regression_leave_policy' or 'multiformat_benchmark').")
    question: str = Field(description="User question text.")
    normalized_question: str = Field(description="Canonical normalized string for deduplication.")
    ground_truth: GroundTruthAnnotation
    category: str = Field(default="general", description="Category: single_doc_fact, cross_document, table_numerical, unanswerable, etc.")
    difficulty: str = Field(default="medium", description="Difficulty: easy, medium, hard.")
    format: str = Field(default="none", description="Document format: pdf, docx, txt, none.")
    provenance: ProvenanceRecord
    duplicate_of_id: Optional[str] = Field(default=None, description="ID of question this is a textual duplicate of, if any.")
    is_duplicate: bool = Field(default=False, description="True if text matches another question in the corpus.")
    demonstrably_equivalent_to: Optional[str] = Field(
        default=None,
        description="ID of question whose ground truth annotations are demonstrably equivalent."
    )


class DatasetSummary(BaseModel):
    """Summary statistics for loaded evaluation questions."""
    total_questions: int
    split_counts: Dict[str, int]
    category_counts: Dict[str, int]
    answerable_count: int
    unanswerable_count: int
    exact_text_duplicates: int
    demonstrably_equivalent_duplicates: int


class RetrievalChunk(BaseModel):
    """Standardized retrieved chunk representation for retrieval evaluation."""
    chunk_id: str = Field(default="", description="Unique identifier or hash of chunk.")
    document: str = Field(description="Source document filename (e.g. 'policy.pdf').")
    location: Optional[str] = Field(default=None, description="Location text (e.g. 'Page 3', 'Lines 10-25').")
    page_number: Optional[Union[int, str]] = Field(default=None, description="Page number if applicable.")
    text: str = Field(default="", description="Chunk text content.")
    distance: Optional[float] = Field(default=None, description="Retrieval distance/score from vector store.")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Raw metadata dictionary.")


class QueryRetrievalMetrics(BaseModel):
    """Computed retrieval metrics for an individual query."""
    query_id: str
    split: str
    is_answerable: bool
    retrieved_chunks_count: int
    relevant_chunks_in_corpus: int
    relevant_chunks_retrieved: int
    standard_precision_at_k: Dict[int, Optional[float]]
    observed_precision_at_k: Dict[int, Optional[float]]
    relevant_evidence_recovery_at_k: Dict[int, Optional[float]]
    chunk_recall_at_k: Dict[int, Optional[float]]
    doc_recall_at_k: Dict[int, Optional[float]]
    mrr: Optional[float]
    ndcg_at_k: Dict[int, Optional[float]]


class NegativeControlMetrics(BaseModel):
    """Retrieval-level negative control metrics for unanswerable queries."""
    total_unanswerable_queries: int
    empty_retrieval_count: int
    empty_retrieval_rate: float
    retrieval_false_positive_rate_at_k: Dict[int, float]
    mean_retrieved_chunks_per_unanswerable_query: float


class MetricDistribution(BaseModel):
    """Distribution stats for an aggregated metric."""
    mean: float
    median: float
    std: float
    min: float
    max: float


class AggregateRetrievalMetrics(BaseModel):
    """Macro-aggregated retrieval metrics across a set of queries."""
    total_queries: int
    answerable_queries: int
    unanswerable_queries: int
    k_cutoffs: List[int]
    mean_standard_precision_at_k: Dict[int, float]
    mean_observed_precision_at_k: Dict[int, float]
    mean_evidence_recovery_at_k: Dict[int, float]
    mean_chunk_recall_at_k: Dict[int, float]
    mean_doc_recall_at_k: Dict[int, float]
    mean_mrr: float
    mean_ndcg_at_k: Dict[int, float]
    distributions: Dict[str, MetricDistribution]
    negative_controls: Optional[NegativeControlMetrics] = None



class RetrievedChunkInfo(BaseModel):
    """Detailed record of a single retrieved chunk with initial and final rankings."""
    chunk_id: str
    document: str
    text: str
    location: Optional[str] = None
    page_number: Optional[Union[int, str]] = None
    distance: float = 0.0
    initial_rank: int = 0
    final_rank: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CitationReference(BaseModel):
    """Detailed resolution record for a single citation token (e.g. [C1])."""
    citation_id: int
    raw_bracket: str
    is_valid_index: bool
    resolved_chunk: Optional[RetrievedChunkInfo] = None
    document_matched: bool = False
    location_matched: bool = False
    details: str = ""


class CitationVerificationResult(BaseModel):
    """Decomposed Stage 1 & Stage 2 citation verification output."""
    query_id: str
    total_citations_found: int
    valid_citations_count: int
    invalid_citations_count: int
    citation_resolution_rate: float
    citation_document_accuracy: Optional[float] = None
    citation_location_accuracy: Optional[float] = None
    citations: List[CitationReference] = Field(default_factory=list)


class TokenUsageReport(BaseModel):
    """Accurate token accounting distinguishing actual, partial, and unavailable telemetry."""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    token_status: str = "UNAVAILABLE"  # ACTUAL, PARTIAL, UNAVAILABLE
    cost_usd: Optional[float] = None
    cost_status: str = "UNAVAILABLE"   # ACTUAL, UNAVAILABLE
    reserved_cost_usd: Optional[float] = None  # Pre-call reserved budget held for protection


class RAGGenerationResult(BaseModel):
    """Complete execution record for a RAG query including both citation representations."""
    query_id: str
    split: str
    status: str  # SUCCESS, EMPTY_RETRIEVAL, THRESHOLD_REFUSAL, API_FAILURE
    raw_prompt: str = ""
    raw_answer: str = ""
    resolved_answer: str = ""
    retrieved_chunks: List[RetrievedChunkInfo] = Field(default_factory=list)
    initial_candidates: List[RetrievedChunkInfo] = Field(default_factory=list)
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    reranking_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    token_usage: TokenUsageReport = Field(default_factory=TokenUsageReport)
    citation_verification: Optional[CitationVerificationResult] = None
    is_cached: bool = False
    error_message: Optional[str] = None


class CostTrackingSummary(BaseModel):
    """Session-level accounting of actual vs cached API invocations, tokens, and spend."""
    total_requests: int = 0
    total_generation_requests: int = 0
    cached_requests: int = 0
    actual_api_calls: int = 0  # Total outbound API calls made (initial + retries)
    total_outbound_calls: int = 0
    successful_api_calls: int = 0
    failed_api_calls: int = 0
    unmeasured_calls: int = 0  # Successful calls where usage metadata was UNAVAILABLE
    network_attempts_observed: int = 0
    retry_attempts_observed: int = 0
    errors_429: int = 0
    errors_timeout: int = 0
    errors_5xx: int = 0
    errors_other: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    committed_cost_usd: float = 0.0
    reserved_cost_usd: float = 0.0
    effective_cost_usd: float = 0.0
    is_budget_exhausted: bool = False
    exhaustion_reason: Optional[str] = None


class ClaimCitationMapping(BaseModel):
    """Explicit mapping from a factual claim to its specific citation and evidence excerpt."""
    claim_id: int
    claim_text: str
    cited_bracket: Optional[str] = None  # e.g. "[C1]"
    resolved_chunk_id: Optional[str] = None  # e.g. "chunk_lp_1" from application
    resolved_document: Optional[str] = None
    resolved_location: Optional[str] = None
    is_stage1_valid_index: bool = False
    is_stage2_target_match: bool = False
    evidence_excerpt_in_cited_chunk: Optional[str] = None
    is_verbatim_in_cited_chunk: bool = False
    citation_semantic_verdict: str = "NO_CITATION_ATTACHED"  # SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED, CONTRADICTED, NO_CITATION_ATTACHED
    is_citation_valid_and_supported: bool = False


class ClaimVerification(BaseModel):
    """Detailed evaluation of an individual atomic factual claim with deterministic validation."""
    claim_id: int
    claim_text: str
    raw_judge_verdict: str  # SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED, CONTRADICTED
    adjusted_verdict: str   # SUPPORTED, PARTIALLY_SUPPORTED, UNSUPPORTED, CONTRADICTED, UNVERIFIED_EVIDENCE
    evidence_excerpt: Optional[str] = None
    chunk_id: Optional[str] = None
    source_document: Optional[str] = None
    location: Optional[str] = None
    is_verbatim_in_context: bool = False
    evidence_verification_status: str = "NO_EVIDENCE_PROVIDED"  # VERIFIED_IN_CONTEXT, FABRICATED_EXCERPT_REJECTED, NO_EVIDENCE_PROVIDED
    rationale: str = ""
    confidence: float = 1.0
    citation_mapping: Optional[ClaimCitationMapping] = None


class RawClaimExtraction(BaseModel):
    """Schema for individual claim extracted by LLM judge."""
    claim_id: int
    claim_text: str
    verdict: str = "UNSUPPORTED"
    evidence_excerpt: Optional[str] = None
    cited_bracket: Optional[str] = None
    rationale: str = ""
    confidence: float = 1.0


class RawJudgeLLMResponse(BaseModel):
    """Direct structured output returned by LLM Judge before deterministic post-validation."""
    correctness_score: float = Field(ge=0.0, le=1.0)
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    relevance_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    is_refusal: bool = False
    refusal_scenario: str = "STANDARD_ANSWER"
    refusal_appropriateness: float = Field(ge=0.0, le=1.0)
    claims: List[RawClaimExtraction] = Field(default_factory=list)
    dimension_rationales: Dict[str, str] = Field(default_factory=dict)


class EvaluationJudgeOutput(BaseModel):
    """Complete structured evidence-based judge adjudication for a RAG answer."""
    query_id: str
    split_id: str
    judge_model: str
    prompt_version: str
    schema_version: str = "v1.0"

    # Core Independent Dimensions (0.0 to 1.0)
    correctness_score: float = Field(ge=0.0, le=1.0)
    raw_faithfulness_score: float = Field(ge=0.0, le=1.0)
    verified_faithfulness_score: float = Field(ge=0.0, le=1.0)
    relevance_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)

    # Refusal Dimensions
    is_refusal: bool = False
    refusal_scenario: str = "STANDARD_ANSWER"
    refusal_appropriateness: float = Field(ge=0.0, le=1.0)

    # Claim & Citation Breakdown
    total_claims_count: int = 0
    supported_claims_count: int = 0
    partially_supported_claims_count: int = 0
    unsupported_claims_count: int = 0
    contradicted_claims_count: int = 0
    unverified_excerpt_count: int = 0
    claim_evidence_support_rate: Optional[float] = None  # None when zero claims!
    claims: List[ClaimVerification] = Field(default_factory=list)

    # Stage 3 Citation Precision
    total_citations_evaluated: int = 0
    semantically_supported_citations_count: int = 0
    citation_semantic_support_rate: Optional[float] = None

    # Evidence-based rationales (No CoT)
    dimension_rationales: Dict[str, str] = Field(default_factory=dict)
    is_cached: bool = False
    error_message: Optional[str] = None


class AggregateJudgeMetrics(BaseModel):
    """Macro-aggregated judge metrics across a set of evaluation questions."""
    total_queries: int
    mean_correctness: float
    mean_raw_faithfulness: float
    mean_verified_faithfulness: float
    mean_relevance: float
    mean_completeness: float
    mean_claim_evidence_support_rate: Optional[float] = None
    mean_refusal_appropriateness: float
    mean_citation_semantic_support_rate: Optional[float] = None
    total_claims_evaluated: int
    unverified_excerpts_total: int
    refusal_scenarios_breakdown: Dict[str, int] = Field(default_factory=dict)


# ==============================================================================
# Phase B3.5: Run Store, Checkpoint, and Manifest Models
# ==============================================================================

class RunStatus(str, Enum):
    """Lifecycle statuses for evaluation runs."""
    INITIALIZED = "INITIALIZED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


class FailureCategory(str, Enum):
    """Categorization of query evaluation failures."""
    RATE_LIMIT = "RATE_LIMIT"
    TIMEOUT = "TIMEOUT"
    SERVER_ERROR = "SERVER_ERROR"
    SCHEMA_ERROR = "SCHEMA_ERROR"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    FATAL = "FATAL"
    UNEXPECTED = "UNEXPECTED"


class ReservationStatus(str, Enum):
    """Two-phase budget reservation states."""
    CLAIMED = "CLAIMED"
    BUDGET_RESERVED = "BUDGET_RESERVED"
    CALL_STARTED = "CALL_STARTED"
    COMMITTED = "COMMITTED"
    FAILED_RETAINED = "FAILED_RETAINED"
    RELEASED = "RELEASED"


class EnvironmentMetadata(BaseModel):
    """Runtime execution environment details for reproducibility."""
    python_version: str
    google_genai_version: Optional[str] = None
    chromadb_version: Optional[str] = None
    pydantic_version: Optional[str] = None
    platform: str


class PipelineConfiguration(BaseModel):
    """Pipeline and evaluation configuration settings."""
    mode: str = "full"  # "retrieval_only" or "full"
    benchmark_split: str = "combined"  # "leave_policy", "multi_format", "combined"
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_k: int = 5
    generation_model: str = "gemini-2.5-flash"
    judge_model: str = "gemini-2.5-flash"
    max_api_calls: Optional[int] = None
    max_cost_usd: Optional[float] = None
    allow_live_api: bool = False


class SplitEvaluationSummary(BaseModel):
    """Summary metrics aggregated for a specific benchmark split."""
    split_name: str
    query_count: int
    answerable_count: int
    unanswerable_count: int

    # Retrieval Metrics (@K)
    document_recall_at_k: Optional[float] = None
    evidence_recovery_at_k: Optional[float] = None
    standard_precision_at_k: Optional[float] = None
    observed_precision_at_k: Optional[float] = None
    chunk_recall_at_k: Optional[float] = None
    mrr_at_k: Optional[float] = None
    ndcg_at_k: Optional[float] = None
    ndcg_annotation_type: str = "evidence"  # "document_proxy" or "evidence"

    # Generation & Citation Metrics
    mean_generation_latency_ms: Optional[float] = None
    citation_resolution_rate: Optional[float] = None
    citation_document_alignment_rate: Optional[float] = None
    citation_location_alignment_rate: Optional[float] = None
    citation_semantic_support_rate: Optional[float] = None

    # Judge Metrics
    mean_answer_correctness: Optional[float] = None
    mean_raw_faithfulness: Optional[float] = None
    mean_verified_faithfulness: Optional[float] = None
    mean_relevance: Optional[float] = None
    mean_completeness: Optional[float] = None
    mean_refusal_appropriateness: Optional[float] = None
    mean_claim_evidence_support_rate: Optional[float] = None


class QueryEvaluationRecord(BaseModel):
    """Full execution, telemetry, and evaluation record for an individual query."""
    query_id: str
    question: str
    split: str
    is_answerable: bool
    status: str = "PENDING"  # "COMPLETED", "SKIPPED", "FAILED", "PENDING"

    # Stage 1: Retrieval
    retrieval_metrics: Optional[QueryRetrievalMetrics] = None
    retrieval_latency_ms: Optional[float] = None

    # Stage 2: Generation
    generation_result: Optional[RAGGenerationResult] = None
    citation_verification: Optional[CitationVerificationResult] = None
    generation_attempt_count: int = 0
    generation_retry_eligibility: bool = True
    generation_failure_category: Optional[str] = None
    llm_sdk_latency_ms: Optional[float] = None
    cache_lookup_latency_ms: Optional[float] = None

    # Stage 3: Judge
    judge_output: Optional[EvaluationJudgeOutput] = None
    judge_attempt_count: int = 0
    judge_retry_eligibility: bool = True
    judge_failure_category: Optional[str] = None
    judge_sdk_latency_ms: Optional[float] = None

    error_message: Optional[str] = None


class EvaluationRunManifest(BaseModel):
    """Reproducible, immutable manifest snapshot of an evaluation run."""
    manifest_version: str = "1.0.0"
    run_id: str
    status: str
    configuration_fingerprint: str
    dataset_fingerprint: str
    created_at: str
    completed_at: Optional[str] = None
    environment: EnvironmentMetadata
    configuration: PipelineConfiguration
    accounting: CostTrackingSummary
    split_summaries: Dict[str, SplitEvaluationSummary] = Field(default_factory=dict)
    query_records: List[QueryEvaluationRecord] = Field(default_factory=list)
