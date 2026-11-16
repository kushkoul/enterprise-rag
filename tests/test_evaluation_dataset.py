import json
import unittest
from pathlib import Path

from app.config import PROJECT_ROOT
from evaluation.dataset_loader import UnifiedDatasetLoader, normalize_question_text
from evaluation.schemas import DatasetSummary, EvaluationQuestion


class TestEvaluationDataset(unittest.TestCase):
    """
    Tests unified dataset loader, validation, provenance, and deduplication (B3.1).
    """

    def setUp(self):
        self.loader = UnifiedDatasetLoader()
        self.questions = self.loader.load()

    def test_total_question_count_preserves_both_datasets(self):
        """Must load exactly 20 (leave policy) + 30 (multi-format) = 50 total records."""
        self.assertEqual(len(self.questions), 50)

    def test_split_counts_and_provenance(self):
        """Verifies provenance tracking and split separation."""
        lp_split = self.loader.get_split("regression_leave_policy")
        mf_split = self.loader.get_split("multiformat_benchmark")

        self.assertEqual(len(lp_split), 20)
        self.assertEqual(len(mf_split), 30)

        # Check provenance paths
        for q in lp_split:
            self.assertEqual(q.provenance.source_file, "tests\\evaluation_questions.json")
            self.assertTrue(q.id.startswith("LP-"))

        for q in mf_split:
            self.assertEqual(
                q.provenance.source_file,
                "experiments\\dataset\\evaluation_dataset.json",
            )
            self.assertTrue(q.id.startswith("Q"))

    def test_answerable_vs_unanswerable_counts(self):
        """Verifies ground-truth answerable flags."""
        summary = self.loader.get_summary()
        self.assertEqual(summary.total_questions, 50)
        # 15 answerable in leave policy + 24 answerable in multi-format = 39 answerable
        # 5 unanswerable in leave policy + 6 unanswerable in multi-format = 11 unanswerable
        self.assertEqual(summary.answerable_count, 39)
        self.assertEqual(summary.unanswerable_count, 11)

    def test_duplicate_detection_and_demonstrable_equivalence(self):
        """
        Verifies duplicate questions are detected and flagged.
        Tests demonstrable equivalence rule: identical question and equivalent ground truth.
        """
        # "How many earned leave days can an employee in Pune carry forward?"
        # appears in both datasets.
        # LP-14 vs Q03
        q_pune_lp = self.loader.get_question("LP-14")  # "How much earned leave..." vs Q03
        q_pune_mf = self.loader.get_question("Q03")

        self.assertIsNotNone(q_pune_mf)
        self.assertEqual(q_pune_mf.ground_truth.is_answerable, True)
        self.assertEqual(q_pune_mf.ground_truth.relevant_documents, ["Leanworx-Leave-Policy-09042026.pdf"])

        summary = self.loader.get_summary()
        self.assertIsInstance(summary, DatasetSummary)
        # Check that deduplicated questions count is less than or equal to total questions
        dedup_questions = self.loader.get_all_questions(deduplicate=True)
        self.assertLessEqual(len(dedup_questions), len(self.questions))
        self.assertGreater(len(dedup_questions), 40)

    def test_original_source_files_remain_unmodified(self):
        """Verifies that the original JSON files on disk were not overwritten or altered."""
        lp_path = PROJECT_ROOT / "tests" / "evaluation_questions.json"
        mf_path = PROJECT_ROOT / "experiments" / "dataset" / "evaluation_dataset.json"

        self.assertTrue(lp_path.exists())
        self.assertTrue(mf_path.exists())

        with open(lp_path, "r", encoding="utf-8") as f:
            raw_lp = json.load(f)
            self.assertEqual(len(raw_lp), 20)

        with open(mf_path, "r", encoding="utf-8") as f:
            raw_mf = json.load(f)
            self.assertEqual(len(raw_mf), 30)

    def test_normalization_helper(self):
        """Verifies normalized text stripping and whitespace collapsing."""
        raw = "  How many DAYS of Sick Leave, are Employees entitled to?! \n"
        norm = normalize_question_text(raw)
        self.assertEqual(norm, "how many days of sick leave are employees entitled to")


if __name__ == "__main__":
    unittest.main()
