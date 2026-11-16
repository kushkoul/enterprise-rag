import re
from pathlib import Path
from typing import List, Optional

from evaluation.schemas import (
    CitationReference,
    CitationVerificationResult,
    EvaluationQuestion,
    RetrievedChunkInfo,
)


def _doc_names_match(doc1: str, doc2: str) -> bool:
    """Matches document filenames ignoring path differences and case."""
    p1 = Path(doc1).name.lower().strip()
    p2 = Path(doc2).name.lower().strip()
    return p1 == p2 or p1 in p2 or p2 in p1


def _locations_match(loc1: Optional[str], loc2: Optional[str]) -> bool:
    """Matches location strings (e.g. 'Page 3', 'Section 4.2', 'Lines 10-20')."""
    if not loc1 or not loc2:
        return False
    l1 = loc1.lower().strip()
    l2 = loc2.lower().strip()
    return l1 == l2 or l1 in l2 or l2 in l1


class CitationVerifier:
    """
    Decomposed citation evaluation:
      - Stage 1: Citation Reference Resolution (deterministic bracket syntax to chunk mapping).
      - Stage 2: Document and Location Correctness (deterministic alignment with ground truth).
    """

    CITATION_PATTERN = re.compile(r"\[C(\d+)\]")

    @classmethod
    def verify_citations(
        cls,
        question: EvaluationQuestion,
        raw_answer: str,
        resolved_answer: str,
        retrieved_chunks: List[RetrievedChunkInfo],
    ) -> CitationVerificationResult:
        """
        Executes Stage 1 and Stage 2 verification over the raw and resolved answers.
        """
        raw_text = raw_answer or ""
        matches = cls.CITATION_PATTERN.findall(raw_text)

        total_citations = len(matches)
        valid_citations: List[CitationReference] = []
        invalid_citations: List[CitationReference] = []

        chunk_count = len(retrieved_chunks)
        gt = question.ground_truth
        target_docs = [d for d in gt.relevant_documents if d]
        target_locs = [l for l in gt.relevant_locations if l]

        doc_match_count = 0
        loc_match_count = 0

        for match_str in matches:
            cid = int(match_str)
            bracket_token = f"[C{cid}]"

            if 1 <= cid <= chunk_count:
                chunk = retrieved_chunks[cid - 1]
                # Stage 2: Document correctness
                doc_matched = any(_doc_names_match(chunk.document, td) for td in target_docs)
                if doc_matched:
                    doc_match_count += 1

                # Stage 2: Location correctness
                loc_matched = any(_locations_match(chunk.location, tl) for tl in target_locs)
                if loc_matched:
                    loc_match_count += 1

                ref = CitationReference(
                    citation_id=cid,
                    raw_bracket=bracket_token,
                    is_valid_index=True,
                    resolved_chunk=chunk,
                    document_matched=doc_matched,
                    location_matched=loc_matched,
                    details=f"Resolved to {chunk.document} ({chunk.location or 'unknown location'})",
                )
                valid_citations.append(ref)
            else:
                ref = CitationReference(
                    citation_id=cid,
                    raw_bracket=bracket_token,
                    is_valid_index=False,
                    resolved_chunk=None,
                    document_matched=False,
                    location_matched=False,
                    details=f"Out of bounds citation ID {cid} (chunks available: {chunk_count})",
                )
                invalid_citations.append(ref)

        valid_count = len(valid_citations)
        invalid_count = len(invalid_citations)

        # Stage 1: Resolution Rate
        if total_citations > 0:
            resolution_rate = valid_count / float(total_citations)
        else:
            resolution_rate = 1.0  # Zero citations emitted is 100% syntactically resolved

        # Stage 2: Accuracy
        if valid_count > 0 and target_docs:
            doc_acc: Optional[float] = round(doc_match_count / float(valid_count), 4)
        else:
            doc_acc = None

        if valid_count > 0 and target_locs:
            loc_acc: Optional[float] = round(loc_match_count / float(valid_count), 4)
        else:
            loc_acc = None

        all_refs = valid_citations + invalid_citations

        return CitationVerificationResult(
            query_id=question.id,
            total_citations_found=total_citations,
            valid_citations_count=valid_count,
            invalid_citations_count=invalid_count,
            citation_resolution_rate=round(resolution_rate, 4),
            citation_document_accuracy=doc_acc,
            citation_location_accuracy=loc_acc,
            citations=all_refs,
        )
