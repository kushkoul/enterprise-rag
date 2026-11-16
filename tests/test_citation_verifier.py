import unittest

from evaluation.citation_verifier import CitationVerifier
from evaluation.schemas import (
    EvaluationQuestion,
    GroundTruthAnnotation,
    ProvenanceRecord,
    RetrievedChunkInfo,
)


class TestCitationVerifier(unittest.TestCase):
    """
    Tests decomposed citation verification (B3.3):
      - Stage 1: Bracket parsing and chunk reference resolution.
      - Stage 2: Document and location correctness.
    """

    def setUp(self):
        self.gt = GroundTruthAnnotation(
            is_answerable=True,
            expected_answer="6 days sick leave",
            relevant_documents=["Leanworx-Leave-Policy-09042026.pdf"],
            relevant_locations=["Page 2"],
            evidence_passages=["06 days"],
        )
        self.question = EvaluationQuestion(
            id="Q-CIT-01",
            split="test",
            question="How many days?",
            normalized_question="how many days",
            ground_truth=self.gt,
            provenance=ProvenanceRecord(source_file="test.json", source_id="Q-01"),
        )
        self.chunk1 = RetrievedChunkInfo(
            chunk_id="chunk_1",
            document="Leanworx-Leave-Policy-09042026.pdf",
            text="Employees are entitled to 06 days sick leave.",
            location="Page 2",
            page_number=2,
            distance=0.10,
        )
        self.chunk2 = RetrievedChunkInfo(
            chunk_id="chunk_2",
            document="Finance-SOP.pdf",
            text="Unrelated finance content.",
            location="Page 5",
            page_number=5,
            distance=0.35,
        )

    def test_stage1_valid_citation_resolution(self):
        """Verifies valid bracket references [C1] map to chunk 1."""
        raw_ans = "Employees get 6 days of sick leave [C1]."
        res_ans = "Employees get 6 days of sick leave [Leanworx-Leave-Policy-09042026.pdf, Page 2]."

        result = CitationVerifier.verify_citations(
            question=self.question,
            raw_answer=raw_ans,
            resolved_answer=res_ans,
            retrieved_chunks=[self.chunk1, self.chunk2],
        )

        self.assertEqual(result.total_citations_found, 1)
        self.assertEqual(result.valid_citations_count, 1)
        self.assertEqual(result.invalid_citations_count, 0)
        self.assertEqual(result.citation_resolution_rate, 1.0)
        self.assertTrue(result.citations[0].is_valid_index)
        self.assertEqual(result.citations[0].resolved_chunk.chunk_id, "chunk_1")

    def test_stage1_invalid_out_of_bounds_citation(self):
        """Verifies that [C99] is flagged as an invalid citation index."""
        raw_ans = "Employees get 6 days of sick leave [C99]."
        res_ans = "Employees get 6 days of sick leave."

        result = CitationVerifier.verify_citations(
            question=self.question,
            raw_answer=raw_ans,
            resolved_answer=res_ans,
            retrieved_chunks=[self.chunk1],  # Only 1 chunk available
        )

        self.assertEqual(result.total_citations_found, 1)
        self.assertEqual(result.valid_citations_count, 0)
        self.assertEqual(result.invalid_citations_count, 1)
        self.assertEqual(result.citation_resolution_rate, 0.0)
        self.assertFalse(result.citations[0].is_valid_index)
        self.assertIsNone(result.citations[0].resolved_chunk)

    def test_stage2_document_and_location_correctness(self):
        """
        Verifies that cited chunk 1 matches ground-truth document and location,
        while cited chunk 2 does not.
        """
        raw_ans = "First statement [C1]. Second statement [C2]."
        res_ans = "First statement [Policy.pdf, Page 2]. Second statement [Finance.pdf, Page 5]."

        result = CitationVerifier.verify_citations(
            question=self.question,
            raw_answer=raw_ans,
            resolved_answer=res_ans,
            retrieved_chunks=[self.chunk1, self.chunk2],
        )

        self.assertEqual(result.total_citations_found, 2)
        self.assertEqual(result.valid_citations_count, 2)
        # 1 out of 2 valid citations matches target document
        self.assertAlmostEqual(result.citation_document_accuracy, 0.500, places=3)
        # 1 out of 2 valid citations matches target location
        self.assertAlmostEqual(result.citation_location_accuracy, 0.500, places=3)

    def test_zero_citations_emitted(self):
        """When an answer contains no bracket citations, resolution rate is 1.0 and accuracies are None."""
        raw_ans = "I could not find this information in the provided documents."
        res_ans = "I could not find this information in the provided documents."

        result = CitationVerifier.verify_citations(
            question=self.question,
            raw_answer=raw_ans,
            resolved_answer=res_ans,
            retrieved_chunks=[self.chunk1],
        )

        self.assertEqual(result.total_citations_found, 0)
        self.assertEqual(result.valid_citations_count, 0)
        self.assertEqual(result.citation_resolution_rate, 1.0)
        self.assertIsNone(result.citation_document_accuracy)
        self.assertIsNone(result.citation_location_accuracy)


if __name__ == "__main__":
    unittest.main()
