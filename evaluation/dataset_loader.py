import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.config import PROJECT_ROOT
from evaluation.schemas import (
    DatasetSummary,
    EvaluationQuestion,
    GroundTruthAnnotation,
    ProvenanceRecord,
)


def normalize_question_text(text: str) -> str:
    """Canonical normalization: lowercase, strip punctuation, collapse whitespace."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    return " ".join(cleaned.split())


def _are_ground_truths_equivalent(
    gt1: GroundTruthAnnotation,
    gt2: GroundTruthAnnotation,
) -> bool:
    """
    Checks if two ground truth annotations are demonstrably equivalent.
    Requires matching answerability, matching target documents, and matching answer intent.
    """
    if gt1.is_answerable != gt2.is_answerable:
        return False

    # Normalize documents
    docs1 = set(d.lower() for d in gt1.relevant_documents)
    docs2 = set(d.lower() for d in gt2.relevant_documents)
    if docs1 != docs2:
        return False

    # Check answers
    ans1 = (gt1.expected_answer or "").strip().lower()
    ans2 = (gt2.expected_answer or "").strip().lower()
    if ans1 != ans2:
        # Check if one is a clean substring or semantic variant
        if not (ans1 in ans2 or ans2 in ans1):
            return False

    return True


class UnifiedDatasetLoader:
    """
    Loads, validates, and standardizes evaluation datasets from both regression
    and multi-format benchmark sources while preserving 100% of original records.
    """

    def __init__(
        self,
        leave_policy_path: Optional[Path] = None,
        multiformat_path: Optional[Path] = None,
    ):
        self.leave_policy_path = (
            leave_policy_path
            or PROJECT_ROOT / "tests" / "evaluation_questions.json"
        )
        self.multiformat_path = (
            multiformat_path
            or PROJECT_ROOT / "experiments" / "dataset" / "evaluation_dataset.json"
        )
        self._questions: List[EvaluationQuestion] = []
        self._by_id: Dict[str, EvaluationQuestion] = {}
        self._loaded: bool = False

    def load(self) -> List[EvaluationQuestion]:
        """Loads both datasets and performs deduplication and validation."""
        if self._loaded:
            return self._questions

        questions: List[EvaluationQuestion] = []

        # 1. Ingest regression leave policy dataset (20 questions)
        if self.leave_policy_path.exists():
            with open(self.leave_policy_path, "r", encoding="utf-8") as f:
                raw_lp = json.load(f)

            for idx, item in enumerate(raw_lp, start=1):
                q_text = item["question"]
                norm_q = normalize_question_text(q_text)
                should_find = item.get("should_find", True)
                expected_ans = item.get("expected_answer")

                # Factual leave policy target doc
                target_docs = ["Leanworx-Leave-Policy-09042026.pdf"] if should_find else []

                gt = GroundTruthAnnotation(
                    is_answerable=should_find,
                    expected_answer=expected_ans,
                    relevant_documents=target_docs,
                    relevant_locations=[],
                    evidence_passages=[],
                )

                prov = ProvenanceRecord(
                    source_file=str(self.leave_policy_path.relative_to(PROJECT_ROOT)),
                    source_id=f"LP-{idx:02d}",
                    source_format="pdf" if should_find else "none",
                )

                q_obj = EvaluationQuestion(
                    id=f"LP-{idx:02d}",
                    split="regression_leave_policy",
                    question=q_text,
                    normalized_question=norm_q,
                    ground_truth=gt,
                    category="single_doc_fact" if should_find else "unanswerable",
                    difficulty="easy" if should_find else "hard",
                    format="pdf" if should_find else "none",
                    provenance=prov,
                )
                questions.append(q_obj)

        # 2. Ingest multi-format benchmark dataset (30 questions)
        if self.multiformat_path.exists():
            with open(self.multiformat_path, "r", encoding="utf-8") as f:
                raw_mf = json.load(f)

            for item in raw_mf:
                q_id = item["id"]
                q_text = item["question"]
                norm_q = normalize_question_text(q_text)
                is_ans = item.get("answerable", True)
                expected_ans = item.get("expected_answer")
                rel_doc = item.get("relevant_document")
                if isinstance(rel_doc, list):
                    rel_docs = [str(d) for d in rel_doc if d]
                elif rel_doc:
                    rel_docs = [str(rel_doc)]
                else:
                    rel_docs = []

                rel_loc = item.get("relevant_location")
                if isinstance(rel_loc, list):
                    rel_locs = [str(l) for l in rel_loc if l]
                elif rel_loc:
                    rel_locs = [str(rel_loc)]
                else:
                    rel_locs = []
                evidence = item.get("evidence_passages", [])
                fmt = item.get("format", "none")
                cat = item.get("category", "single_doc_fact")

                gt = GroundTruthAnnotation(
                    is_answerable=is_ans,
                    expected_answer=expected_ans,
                    relevant_documents=rel_docs,
                    relevant_locations=rel_locs,
                    evidence_passages=evidence,
                )

                prov = ProvenanceRecord(
                    source_file=str(self.multiformat_path.relative_to(PROJECT_ROOT)),
                    source_id=q_id,
                    source_format=fmt,
                )

                q_obj = EvaluationQuestion(
                    id=q_id,
                    split="multiformat_benchmark",
                    question=q_text,
                    normalized_question=norm_q,
                    ground_truth=gt,
                    category=cat,
                    difficulty="medium",
                    format=fmt,
                    provenance=prov,
                )
                questions.append(q_obj)

        # 3. Deduplication and demonstrable equivalence pass
        seen_normalized: Dict[str, EvaluationQuestion] = {}

        for q in questions:
            if q.normalized_question in seen_normalized:
                first = seen_normalized[q.normalized_question]
                q.is_duplicate = True
                q.duplicate_of_id = first.id

                # Check if ground truth annotations are demonstrably equivalent
                if _are_ground_truths_equivalent(q.ground_truth, first.ground_truth):
                    q.demonstrably_equivalent_to = first.id
            else:
                seen_normalized[q.normalized_question] = q

        self._questions = questions
        self._by_id = {q.id: q for q in questions}
        self._loaded = True
        return self._questions

    def get_question(self, question_id: str) -> Optional[EvaluationQuestion]:
        """Lookup question by ID."""
        if not self._loaded:
            self.load()
        return self._by_id.get(question_id)

    def get_split(self, split_name: str) -> List[EvaluationQuestion]:
        """Returns questions strictly belonging to the requested split."""
        if not self._loaded:
            self.load()
        return [q for q in self._questions if q.split == split_name]

    def get_all_questions(self, deduplicate: bool = False) -> List[EvaluationQuestion]:
        """
        Returns all questions.
        If deduplicate is True, excludes demonstrably equivalent duplicate questions
        so each independent ground-truth observation counts exactly once in combined aggregates.
        """
        if not self._loaded:
            self.load()
        if not deduplicate:
            return list(self._questions)

        # Exclude questions that are demonstrably equivalent duplicates of an earlier record
        return [q for q in self._questions if q.demonstrably_equivalent_to is None]

    def get_summary(self) -> DatasetSummary:
        """Returns statistical summary of loaded dataset."""
        if not self._loaded:
            self.load()

        split_counts: Dict[str, int] = {}
        category_counts: Dict[str, int] = {}
        ans_count = 0
        unans_count = 0
        exact_text_dups = 0
        equiv_dups = 0

        for q in self._questions:
            split_counts[q.split] = split_counts.get(q.split, 0) + 1
            category_counts[q.category] = category_counts.get(q.category, 0) + 1
            if q.ground_truth.is_answerable:
                ans_count += 1
            else:
                unans_count += 1

            if q.is_duplicate:
                exact_text_dups += 1
            if q.demonstrably_equivalent_to is not None:
                equiv_dups += 1

        return DatasetSummary(
            total_questions=len(self._questions),
            split_counts=split_counts,
            category_counts=category_counts,
            answerable_count=ans_count,
            unanswerable_count=unans_count,
            exact_text_duplicates=exact_text_dups,
            demonstrably_equivalent_duplicates=equiv_dups,
        )
