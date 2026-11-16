import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.cache import JudgeCache, compute_judge_cache_key
from evaluation.cost_tracker import BudgetExhaustedError, CostTracker
from evaluation.schemas import (
    ClaimCitationMapping,
    ClaimVerification,
    EvaluationJudgeOutput,
    EvaluationQuestion,
    RAGGenerationResult,
    RawClaimExtraction,
    RawJudgeLLMResponse,
    RetrievedChunkInfo,
)

logger = logging.getLogger(__name__)

DEFAULT_JUDGE_MODEL = "gemini-2.5-flash"
JUDGE_PROMPT_VERSION = "judge_v1.0"
JUDGE_SCHEMA_VERSION = "v1.0"


def _normalize_text(text: Optional[str]) -> str:
    """Normalizes whitespace and casing for reliable substring matching."""
    if not text:
        return ""
    return " ".join(text.lower().split())


class LLMJudge:
    """
    Structured, evidence-based LLM Judge evaluating RAG generation outputs
    against retrieved context and benchmark ground truth.

    Features:
      - Independent, continuous scoring on a 0.0-1.0 scale across 4 core dimensions.
      - Claim-level atomic decomposition and evidence verification.
      - Claim-specific citation semantic verification (Stage 3).
      - Deterministic excerpt verification against retrieved chunks.
      - Decoupled refusal appropriateness evaluation.
      - Persistent SQLite judge caching with complete ground-truth fingerprinting.
      - Full budget and retry integration via CostTracker.
    """

    def __init__(
        self,
        judge_model: str = DEFAULT_JUDGE_MODEL,
        cache_path: Optional[Path] = None,
        cost_tracker: Optional[CostTracker] = None,
        prompt_version: str = JUDGE_PROMPT_VERSION,
        schema_version: str = JUDGE_SCHEMA_VERSION,
        temperature: float = 0.0,
        llm_client: Optional[Any] = None,
    ):
        self.judge_model = judge_model
        self.prompt_version = prompt_version
        self.schema_version = schema_version
        self.temperature = temperature
        self.cache = JudgeCache(cache_path) if cache_path else None
        self.cost_tracker = cost_tracker
        self.client = llm_client

    def evaluate_query(
        self,
        question: EvaluationQuestion,
        generation_result: RAGGenerationResult,
    ) -> EvaluationJudgeOutput:
        """
        Evaluates a single RAG generation result against its question ground truth.
        Uses cached evaluation if available and valid; otherwise calls the judge LLM.
        """
        # 1. Compute Cryptographic Cache Key
        gt = question.ground_truth
        retrieved_dict = [c.model_dump() for c in generation_result.retrieved_chunks]
        citations_dict = (
            [c.model_dump() for c in generation_result.citation_verification.citations]
            if generation_result.citation_verification
            else []
        )

        cache_key = compute_judge_cache_key(
            query_id=question.id,
            query_text=question.question,
            split_id=question.split,
            provenance_record=question.provenance.model_dump(),
            is_answerable=gt.is_answerable,
            expected_answer=gt.expected_answer,
            relevant_documents=gt.relevant_documents,
            relevant_locations=gt.relevant_locations,
            evidence_passages=gt.evidence_passages,
            raw_answer=generation_result.raw_answer,
            resolved_answer=generation_result.resolved_answer,
            retrieved_chunks=retrieved_dict,
            citation_verifications=citations_dict,
            judge_model_id=self.judge_model,
            judge_prompt_version=self.prompt_version,
            schema_version=self.schema_version,
            temperature=self.temperature,
        )

        # 2. Check Cache
        if self.cache:
            cached_res = self.cache.get(cache_key)
            if cached_res:
                if self.cost_tracker:
                    self.cost_tracker.record_cache_hit()
                return cached_res

        # 3. Handle Special Execution Statuses (Empty retrieval or failure)
        # Note: If generation status was an API_FAILURE, we emit a non-cached judge record
        if generation_result.status == "API_FAILURE":
            return EvaluationJudgeOutput(
                query_id=question.id,
                split_id=question.split,
                judge_model=self.judge_model,
                prompt_version=self.prompt_version,
                schema_version=self.schema_version,
                correctness_score=0.0,
                raw_faithfulness_score=0.0,
                verified_faithfulness_score=0.0,
                relevance_score=0.0,
                completeness_score=0.0,
                is_refusal=False,
                refusal_scenario="STANDARD_ANSWER",
                refusal_appropriateness=0.0,
                total_claims_count=0,
                claim_evidence_support_rate=None,
                error_message="Cannot judge query: RAG generation experienced API_FAILURE",
            )

        # 4. Invoke LLM Judge with Bounded Retries & Budget Accounting
        raw_response = self._invoke_judge_with_budget(question, generation_result)

        # 5. Deterministic Post-Validation of Claims and Excerpts
        verified_output = self._post_validate_and_build_output(
            question=question,
            generation_result=generation_result,
            raw_response=raw_response,
        )

        # 6. Commit to Cache (Only fully validated successful evaluations)
        if self.cache and not verified_output.error_message:
            self.cache.set(cache_key, verified_output)

        return verified_output

    def _build_judge_prompt(
        self,
        question: EvaluationQuestion,
        generation_result: RAGGenerationResult,
    ) -> str:
        """Builds the comprehensive evaluation prompt for the LLM judge."""
        gt = question.ground_truth

        chunks_text_blocks = []
        for rank, c in enumerate(generation_result.retrieved_chunks, start=1):
            chunks_text_blocks.append(
                f"[Chunk {rank} | ID: {c.chunk_id} | Document: {c.document} | Location: {c.location}]\n{c.text}"
            )
        retrieved_context_str = "\n\n".join(chunks_text_blocks) if chunks_text_blocks else "NO_CHUNKS_RETRIEVED"

        gold_passages_str = "\n".join(f"- {p}" for p in gt.evidence_passages) if gt.evidence_passages else "None provided"

        prompt = f"""You are an expert, impartial evaluation judge for an Enterprise Document Intelligence and RAG platform.
Your task is to critically evaluate a generated RAG answer against retrieved document context and benchmark ground truth.

EVALUATION RUBRIC & INSTRUCTIONS:
1. INDEPENDENT SCORING: Each dimension must be evaluated independently on a continuous scale from 0.0 to 1.0:
   - correctness_score (0.0 to 1.0): Factual and semantic agreement with the Benchmark Ground Truth.
   - faithfulness_score (0.0 to 1.0): Extent to which all asserted claims are strictly supported by the Retrieved Context. Any claim not in the context is unfaithful (hallucinated), even if true in the real world.
   - relevance_score (0.0 to 1.0): Extent to which the answer directly answers the User Question without evasion, extraneous fluff, or topic drift.
   - completeness_score (0.0 to 1.0): Coverage of all key facts required by the question and present in the Ground Truth.
2. REFUSAL ADJUDICATION:
   - Identify if the answer is a refusal (e.g. stating that the documents do not contain the answer).
   - Classify into refusal_scenario: 'APPROPRIATE_REFUSAL', 'PARTIAL_REFUSAL', 'UNRELATED_REFUSAL', 'INAPPROPRIATE_REFUSAL', 'FABRICATION_ON_UNANSWERABLE', or 'STANDARD_ANSWER'.
   - refusal_appropriateness (0.0 to 1.0): Independently evaluate whether refusing or answering was the correct decision based on is_answerable.
3. CLAIM-LEVEL ATOMIC EXTRACTION:
   - Decompose the generated answer into individual, atomic factual claims.
   - For each claim, evaluate verdict: 'SUPPORTED', 'PARTIALLY_SUPPORTED', 'UNSUPPORTED', or 'CONTRADICTED' against Retrieved Context.
   - For SUPPORTED or CONTRADICTED claims, provide an exact verbatim quote from Retrieved Context in evidence_excerpt.
   - Note if a bracket citation token like '[C1]' was attached to that claim.
4. EVIDENCE CONSTRAINTS:
   - Quotes must be exact substrings from the Retrieved Context. Do not invent or alter quotes.
   - Keep rationales concise and strictly evidence-based. Do not include unconstrained chain-of-thought.

=== BENCHMARK GROUND TRUTH ===
Question: {question.question}
is_answerable: {gt.is_answerable}
Expected Answer: {gt.expected_answer or 'N/A (Unanswerable query)'}
Target Documents: {', '.join(gt.relevant_documents) or 'None'}
Target Locations: {', '.join(gt.relevant_locations) or 'None'}
Evidence Passages:
{gold_passages_str}

=== RETRIEVED CONTEXT PASSED TO MODEL ===
{retrieved_context_str}

=== GENERATED MODEL ANSWER TO EVALUATE ===
Raw Answer: {generation_result.raw_answer}
Resolved Answer: {generation_result.resolved_answer}
"""
        return prompt

    def _invoke_judge_with_budget(
        self,
        question: EvaluationQuestion,
        generation_result: RAGGenerationResult,
    ) -> RawJudgeLLMResponse:
        """Invokes Gemini LLM with pre-call budget reservations and bounded retry."""
        prompt = self._build_judge_prompt(question, generation_result)
        max_retries = 1
        last_exc = None

        for attempt in range(max_retries + 1):
            if attempt == 0:
                if self.cost_tracker:
                    self.cost_tracker.pre_call_reservation(self.judge_model)
            else:
                if self.cost_tracker:
                    self.cost_tracker.record_retry_attempt(self.judge_model)

            try:
                raw_json = self._call_gemini_api(prompt)
                parsed = RawJudgeLLMResponse.model_validate_json(raw_json)
                return parsed
            except BudgetExhaustedError:
                raise
            except Exception as exc:
                last_exc = exc
                if self.cost_tracker:
                    self.cost_tracker.record_failure(error=exc, model_name=self.judge_model)
                logger.warning("Judge execution failed on attempt %d: %s", attempt + 1, exc)
                if attempt < max_retries:
                    continue
                raise RuntimeError(f"Judge evaluation failed after {max_retries + 1} attempts: {last_exc}") from last_exc

        raise RuntimeError("Unexpected exit from judge invocation loop")

    def _call_gemini_api(self, prompt: str) -> str:
        """Calls the Gemini API client or fallback/mock client."""
        # 1. If self.client is a real Gemini client (not a mock)
        use_real_client = (
            self.client is not None
            and not hasattr(self.client, "_mock_name")
            and hasattr(self.client, "models")
            and not hasattr(getattr(self.client, "models", None), "_mock_name")
        )
        if use_real_client:
            try:
                from google.genai import types
                cfg = types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RawJudgeLLMResponse,
                    temperature=self.temperature,
                )
                response = self.client.models.generate_content(
                    model=self.judge_model,
                    contents=prompt,
                    config=cfg,
                )
                if self.cost_tracker:
                    self.cost_tracker.record_success(
                        model_name=self.judge_model,
                        usage_metadata=getattr(response, "usage_metadata", None),
                    )
                return response.text or "{}"
            except Exception as exc:
                raise exc

        # 2. Mock mode / fallback for testing
        if callable(self.client):
            mock_res = self.client(prompt)
            if hasattr(mock_res, "text") and not hasattr(mock_res.text, "_mock_name"):
                raw_text = str(mock_res.text)
                usage = getattr(mock_res, "usage_metadata", None)
            else:
                raw_text = str(mock_res)
                usage = None

            if self.cost_tracker:
                self.cost_tracker.record_success(model_name=self.judge_model, usage_metadata=usage)
            return raw_text

        raise RuntimeError("No valid Gemini client or mock available for LLMJudge.")

    def _post_validate_and_build_output(
        self,
        question: EvaluationQuestion,
        generation_result: RAGGenerationResult,
        raw_response: RawJudgeLLMResponse,
    ) -> EvaluationJudgeOutput:
        """
        Applies deterministic post-validation rules:
          Condition B: Zero claims -> claim_evidence_support_rate is None.
          Condition C: Citation mappings originate strictly from deterministic verifier.
          Condition D: Deterministic verified faithfulness adjustment without branding claim false.
        """
        # Map citations from deterministic citation verification (Stage 1 & 2)
        citation_refs = (
            generation_result.citation_verification.citations
            if generation_result.citation_verification
            else []
        )
        citation_by_bracket: Dict[str, Any] = {
            c.raw_bracket: c for c in citation_refs if c.raw_bracket
        }

        # Build full normalized context for substring check
        context_chunks = generation_result.retrieved_chunks
        chunk_by_id = {c.chunk_id: c for c in context_chunks}
        chunk_by_index = {idx: c for idx, c in enumerate(context_chunks, start=1)}

        validated_claims: List[ClaimVerification] = []
        supported_count = 0
        partially_supported_count = 0
        unsupported_count = 0
        contradicted_count = 0
        unverified_excerpt_count = 0

        total_citations_evaluated = 0
        semantically_supported_citations_count = 0

        for claim in raw_response.claims:
            excerpt = claim.evidence_excerpt
            norm_excerpt = _normalize_text(excerpt)
            raw_verdict = claim.verdict.upper()

            # Check if excerpt exists in ANY retrieved chunk
            matched_chunk: Optional[RetrievedChunkInfo] = None
            is_verbatim = False

            if norm_excerpt:
                for chunk in context_chunks:
                    if norm_excerpt in _normalize_text(chunk.text):
                        is_verbatim = True
                        matched_chunk = chunk
                        break

            # Deterministic excerpt status and adjusted verdict (Condition D)
            if norm_excerpt and is_verbatim:
                ev_status = "VERIFIED_IN_CONTEXT"
                adj_verdict = raw_verdict
            elif norm_excerpt and not is_verbatim:
                ev_status = "FABRICATED_EXCERPT_REJECTED"
                adj_verdict = "UNVERIFIED_EVIDENCE"
                unverified_excerpt_count += 1
            else:
                ev_status = "NO_EVIDENCE_PROVIDED"
                adj_verdict = raw_verdict

            # Stage 3 Citation Semantic Verification (Condition C)
            cit_map: Optional[ClaimCitationMapping] = None
            target_bracket = claim.cited_bracket or self._find_bracket_in_claim(claim.claim_text)

            if target_bracket and target_bracket in citation_by_bracket:
                total_citations_evaluated += 1
                det_cit = citation_by_bracket[target_bracket]
                cid = det_cit.citation_id
                cited_chunk = chunk_by_index.get(cid)

                cited_chunk_id = cited_chunk.chunk_id if cited_chunk else None
                cited_doc = cited_chunk.document if cited_chunk else None
                cited_loc = cited_chunk.location if cited_chunk else None

                # Check if excerpt is in THAT SPECIFIC CITED CHUNK
                is_in_cited_chunk = False
                if norm_excerpt and cited_chunk:
                    is_in_cited_chunk = norm_excerpt in _normalize_text(cited_chunk.text)

                if is_in_cited_chunk and raw_verdict == "SUPPORTED":
                    cit_semantic_verdict = "SUPPORTED"
                    # Valid only if Stage 1 is valid, Stage 2 matches target, and Stage 3 is supported
                    is_valid_and_supported = det_cit.is_valid_index and det_cit.document_matched
                    if is_valid_and_supported:
                        semantically_supported_citations_count += 1
                else:
                    cit_semantic_verdict = "UNSUPPORTED"
                    is_valid_and_supported = False

                cit_map = ClaimCitationMapping(
                    claim_id=claim.claim_id,
                    claim_text=claim.claim_text,
                    cited_bracket=target_bracket,
                    resolved_chunk_id=cited_chunk_id,
                    resolved_document=cited_doc,
                    resolved_location=cited_loc,
                    is_stage1_valid_index=det_cit.is_valid_index,
                    is_stage2_target_match=det_cit.document_matched,
                    evidence_excerpt_in_cited_chunk=excerpt if is_in_cited_chunk else None,
                    is_verbatim_in_cited_chunk=is_in_cited_chunk,
                    citation_semantic_verdict=cit_semantic_verdict,
                    is_citation_valid_and_supported=is_valid_and_supported,
                )

            # Tally counts based on adjusted verdicts
            if adj_verdict == "SUPPORTED":
                supported_count += 1
            elif adj_verdict == "PARTIALLY_SUPPORTED":
                partially_supported_count += 1
            elif adj_verdict == "CONTRADICTED":
                contradicted_count += 1
            else:
                unsupported_count += 1

            validated_claims.append(
                ClaimVerification(
                    claim_id=claim.claim_id,
                    claim_text=claim.claim_text,
                    raw_judge_verdict=raw_verdict,
                    adjusted_verdict=adj_verdict,
                    evidence_excerpt=excerpt if is_verbatim else None,
                    chunk_id=matched_chunk.chunk_id if matched_chunk else None,
                    source_document=matched_chunk.document if matched_chunk else None,
                    location=matched_chunk.location if matched_chunk else None,
                    is_verbatim_in_context=is_verbatim,
                    evidence_verification_status=ev_status,
                    rationale=claim.rationale,
                    confidence=claim.confidence,
                    citation_mapping=cit_map,
                )
            )

        total_claims = len(validated_claims)

        # Condition B: When there are zero factual claims
        if total_claims == 0:
            claim_evidence_support_rate = None
            verified_faithfulness = raw_response.faithfulness_score
        else:
            # Condition D: Deterministic verified faithfulness adjustment policy:
            # NOTE: The 0.5 weighting assigned to claims with unverified excerpts is a
            # conservative evaluation policy penalty, NOT an objective measurement of factual truth.
            # It ensures that an unverified or altered quotation cannot inflate faithfulness to 1.0,
            # while avoiding the overly punitive assumption that the underlying factual claim
            # is objectively false.
            # Both raw scores (raw_faithfulness_score, raw_judge_verdict) and post-validation
            # adjusted scores (verified_faithfulness_score, adjusted_verdict) are preserved in
            # the output schema for full auditability.
            verified_support_points = (
                supported_count * 1.0
                + partially_supported_count * 0.5
                + unverified_excerpt_count * 0.5
            )
            claim_evidence_support_rate = round(
                (supported_count + 0.5 * partially_supported_count) / float(total_claims), 4
            )
            adjusted_faithfulness_ratio = verified_support_points / float(total_claims)
            verified_faithfulness = round(
                min(raw_response.faithfulness_score, adjusted_faithfulness_ratio), 4
            )

        # Stage 3 Citation Semantic Support Rate
        citation_support_rate = (
            round(semantically_supported_citations_count / float(total_citations_evaluated), 4)
            if total_citations_evaluated > 0
            else None
        )

        return EvaluationJudgeOutput(
            query_id=question.id,
            split_id=question.split,
            judge_model=self.judge_model,
            prompt_version=self.prompt_version,
            schema_version=self.schema_version,
            correctness_score=round(raw_response.correctness_score, 4),
            raw_faithfulness_score=round(raw_response.faithfulness_score, 4),
            verified_faithfulness_score=verified_faithfulness,
            relevance_score=round(raw_response.relevance_score, 4),
            completeness_score=round(raw_response.completeness_score, 4),
            is_refusal=raw_response.is_refusal,
            refusal_scenario=raw_response.refusal_scenario,
            refusal_appropriateness=round(raw_response.refusal_appropriateness, 4),
            total_claims_count=total_claims,
            supported_claims_count=supported_count,
            partially_supported_claims_count=partially_supported_count,
            unsupported_claims_count=unsupported_count,
            contradicted_claims_count=contradicted_count,
            unverified_excerpt_count=unverified_excerpt_count,
            claim_evidence_support_rate=claim_evidence_support_rate,
            claims=validated_claims,
            total_citations_evaluated=total_citations_evaluated,
            semantically_supported_citations_count=semantically_supported_citations_count,
            citation_semantic_support_rate=citation_support_rate,
            dimension_rationales=raw_response.dimension_rationales,
            is_cached=False,
        )

    @staticmethod
    def _find_bracket_in_claim(claim_text: str) -> Optional[str]:
        """Finds bracket citation token in claim text if present."""
        match = re.search(r"\[C(\d+)\]", claim_text)
        return match.group(0) if match else None
