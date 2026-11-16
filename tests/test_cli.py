import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from evaluation.cli import (
    LiveAPINotAuthorizedError,
    compute_config_fingerprint,
    compute_dataset_fingerprint,
    filter_dataset,
    run_evaluation,
)
from evaluation.dataset_loader import UnifiedDatasetLoader
from evaluation.run_store import FingerprintMismatchError, RunStore
from evaluation.schemas import RunStatus


class TestCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loader = UnifiedDatasetLoader()
        loader.load()
        cls.questions = loader.get_all_questions()

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.temp_path = Path(self.temp_dir.name)
        self.db_path = self.temp_path / "evaluation_runs.db"
        self.reports_dir = self.temp_path / "reports"
        self.manifests_dir = self.temp_path / "manifests"

    def tearDown(self):
        import gc
        gc.collect()
        self.temp_dir.cleanup()

    def test_filter_dataset_split_counts(self):
        """Tests that split filtering returns exact question counts (20 LP, 30 MF, 50 Combined)."""
        lp = filter_dataset(self.questions, split="leave_policy", pilot=False)
        self.assertEqual(len(lp), 20)

        mf = filter_dataset(self.questions, split="multi_format", pilot=False)
        self.assertEqual(len(mf), 30)

        comb = filter_dataset(self.questions, split="combined", pilot=False)
        self.assertEqual(len(comb), 50)

    def test_filter_dataset_pilot_mode_ids(self):
        """Tests that pilot mode selects exactly Q01, Q09, Q13, Q18, Q25."""
        pilot = filter_dataset(self.questions, split="combined", pilot=True)
        self.assertEqual(len(pilot), 5)
        p_ids = [q.id for q in pilot]
        self.assertEqual(p_ids, ["Q01", "Q09", "Q13", "Q18", "Q25"])

    def test_cli_safety_blocks_live_api_by_default(self):
        """Tests that attempting outbound calls without --allow-live-api raises LiveAPINotAuthorizedError."""
        # Mock RAG service with hybrid retriever
        mock_service = MagicMock()
        mock_service.hybrid_retriever.search.return_value = {
            "documents": [["Doc text"]],
            "metadatas": [[{"source": "test.txt", "chunk_id": "c1"}]],
            "distances": [[0.1]],
        }

        with self.assertRaises(LiveAPINotAuthorizedError):
            run_evaluation(
                run_id="run_safety_01",
                mode="full",
                benchmark_split="combined",
                pilot=True,
                allow_live_api=False,  # BLOCKED BY DEFAULT
                db_dir=self.db_path,
                reports_dir=self.reports_dir,
                manifests_dir=self.manifests_dir,
                rag_service=mock_service,
            )

    def test_cli_tier1_retrieval_only_execution(self):
        """Tests Tier 1 retrieval-only execution completes without LLM calls or Live API requirement."""
        mock_service = MagicMock()
        mock_service.hybrid_retriever.search.return_value = {
            "documents": [["Doc text"]],
            "metadatas": [[{"source": "engineering_handbook.docx", "chunk_id": "c1"}]],
            "distances": [[0.1]],
        }

        manifest = run_evaluation(
            run_id="run_t1_01",
            mode="retrieval_only",
            benchmark_split="combined",
            pilot=True,
            allow_live_api=False,  # Not required for retrieval-only!
            db_dir=self.db_path,
            reports_dir=self.reports_dir,
            manifests_dir=self.manifests_dir,
            rag_service=mock_service,
        )

        self.assertEqual(manifest.status, RunStatus.COMPLETED.value)
        self.assertEqual(len(manifest.query_records), 5)
        for r in manifest.query_records:
            self.assertEqual(r.status, "COMPLETED")
            self.assertIsNotNone(r.retrieval_metrics)
            self.assertIsNone(r.generation_result)  # Skipped
            self.assertIsNone(r.judge_output)       # Skipped

        # Verify output files
        manifest_file = self.manifests_dir / "manifest_run_t1_01_final.json"
        scorecard_file = self.reports_dir / "scorecard_run_t1_01.md"
        self.assertTrue(manifest_file.exists())
        self.assertTrue(scorecard_file.exists())

    def test_fingerprint_mismatch_blocks_resume(self):
        """Tests that resuming a run with mismatched configuration fingerprint is rejected."""
        mock_service = MagicMock()
        mock_service.hybrid_retriever.search.return_value = {
            "documents": [["Doc text"]],
            "metadatas": [[{"source": "test.txt", "chunk_id": "c1"}]],
            "distances": [[0.1]],
        }

        # Run 1: with retrieval_k = 5
        run_evaluation(
            run_id="run_fp_01",
            mode="retrieval_only",
            benchmark_split="combined",
            pilot=True,
            retrieval_k=5,
            db_dir=self.db_path,
            reports_dir=self.reports_dir,
            manifests_dir=self.manifests_dir,
            rag_service=mock_service,
        )

        # Attempt to resume same run_id with retrieval_k = 10 (different config fingerprint)
        with self.assertRaises(FingerprintMismatchError):
            run_evaluation(
                run_id="run_fp_01",
                mode="retrieval_only",
                benchmark_split="combined",
                pilot=True,
                retrieval_k=10,  # MISMATCH!
                resume=True,
                db_dir=self.db_path,
                reports_dir=self.reports_dir,
                manifests_dir=self.manifests_dir,
                rag_service=mock_service,
            )


if __name__ == "__main__":
    unittest.main()
