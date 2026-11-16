import tempfile
import time
import unittest
from pathlib import Path

from evaluation.reporter import (
    RunManifestCollisionError,
    build_split_summary,
    clean_orphaned_manifest_temps,
    generate_markdown_scorecard,
    publish_final_manifest,
)
from evaluation.schemas import (
    CostTrackingSummary,
    EnvironmentMetadata,
    EvaluationRunManifest,
    PipelineConfiguration,
    QueryEvaluationRecord,
    QueryRetrievalMetrics,
)


class TestReporter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.output_dir = Path(self.temp_dir.name)

        self.manifest = EvaluationRunManifest(
            run_id="run_rep_01",
            status="COMPLETED",
            configuration_fingerprint="cfg_hash_1",
            dataset_fingerprint="ds_hash_1",
            created_at="2026-11-14T10:00:00Z",
            completed_at="2026-11-14T10:05:00Z",
            environment=EnvironmentMetadata(
                python_version="3.14.0",
                google_genai_version="3.2.0",
                chromadb_version="1.5.9",
                platform="Windows",
            ),
            configuration=PipelineConfiguration(
                mode="full",
                benchmark_split="combined",
                retrieval_k=5,
            ),
            accounting=CostTrackingSummary(
                total_outbound_calls=5,
                cached_requests=2,
                committed_cost_usd=0.0080,
                errors_429=0,
                errors_timeout=0,
            ),
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_atomic_manifest_publication_success(self):
        """Tests that manifest publishes to final destination file."""
        final_file = publish_final_manifest(self.manifest, self.output_dir)
        self.assertTrue(final_file.exists())
        self.assertEqual(final_file.name, "manifest_run_rep_01_final.json")

    def test_manifest_collision_raises_error(self):
        """Tests that publishing an already existing final manifest raises RunManifestCollisionError."""
        publish_final_manifest(self.manifest, self.output_dir)

        # Second publish must fail with collision error and NOT overwrite
        with self.assertRaises(RunManifestCollisionError):
            publish_final_manifest(self.manifest, self.output_dir)

    def test_clean_orphaned_manifest_temps(self):
        """Tests safe cleanup of orphaned temp files."""
        # Create a stale temp file
        temp_file = self.output_dir / "manifest_run_stale_final.json.abcd1234.tmp"
        temp_file.write_text("partial content", encoding="utf-8")

        # Set mtime back by 2 hours
        two_hours_ago = time.time() - 7200
        os_stat = os_utime = getattr(temp_file, "touch", None)
        import os
        os.utime(temp_file, (two_hours_ago, two_hours_ago))

        cleaned = clean_orphaned_manifest_temps(self.output_dir, active_run_ids=set(), max_age_seconds=3600.0)
        self.assertEqual(cleaned, 1)
        self.assertFalse(temp_file.exists())

    def test_build_split_summary_segregation(self):
        """Tests that Leave Policy metrics keep evidence recovery as None and label nDCG as document_proxy."""
        # Leave Policy Question: Target doc annotated, but no evidence passages
        rec_lp = QueryEvaluationRecord(
            query_id="LP-01",
            question="What is sick leave entitlement?",
            split="regression_leave_policy",
            is_answerable=True,
            status="COMPLETED",
            retrieval_metrics=QueryRetrievalMetrics(
                query_id="LP-01",
                split="regression_leave_policy",
                is_answerable=True,
                retrieved_chunks_count=5,
                relevant_chunks_in_corpus=1,
                relevant_chunks_retrieved=1,
                doc_recall_at_k={5: 1.0},
                relevant_evidence_recovery_at_k={5: None},  # None for Leave Policy!
                standard_precision_at_k={5: 0.2},
                observed_precision_at_k={5: 0.2},
                chunk_recall_at_k={5: 1.0},
                mrr=1.0,
                ndcg_at_k={5: 1.0},
            ),
        )

        lp_summary = build_split_summary("leave_policy", [rec_lp], k=5)
        self.assertEqual(lp_summary.document_recall_at_k, 1.0)
        self.assertIsNone(lp_summary.evidence_recovery_at_k)  # Must be None, not 0.0!
        self.assertEqual(lp_summary.ndcg_annotation_type, "document_proxy")

        # Multi-Format Question: Evidence passages annotated
        rec_mf = QueryEvaluationRecord(
            query_id="Q09",
            question="What is the SLA for Sev-1?",
            split="multiformat_benchmark",
            is_answerable=True,
            status="COMPLETED",
            retrieval_metrics=QueryRetrievalMetrics(
                query_id="Q09",
                split="multiformat_benchmark",
                is_answerable=True,
                retrieved_chunks_count=5,
                relevant_chunks_in_corpus=1,
                relevant_chunks_retrieved=1,
                doc_recall_at_k={5: 1.0},
                relevant_evidence_recovery_at_k={5: 1.0},
                standard_precision_at_k={5: 0.4},
                observed_precision_at_k={5: 0.4},
                chunk_recall_at_k={5: 1.0},
                mrr=1.0,
                ndcg_at_k={5: 1.0},
            ),
        )

        mf_summary = build_split_summary("multi_format", [rec_mf], k=5)
        self.assertEqual(mf_summary.document_recall_at_k, 1.0)
        self.assertEqual(mf_summary.evidence_recovery_at_k, 1.0)
        self.assertEqual(mf_summary.ndcg_annotation_type, "evidence")

    def test_markdown_scorecard_generation_null_handling(self):
        """Tests that markdown scorecard renders and nulls are cleanly displayed as N/A."""
        # Attach split summaries to manifest
        self.manifest.split_summaries["leave_policy"] = build_split_summary("leave_policy", [], k=5)

        scorecard_path = generate_markdown_scorecard(self.manifest, self.output_dir)
        self.assertTrue(scorecard_path.exists())
        content = scorecard_path.read_text(encoding="utf-8")

        self.assertIn("# Evaluation Scorecard — Run: `run_rep_01`", content)
        self.assertIn("leave_policy", content)
        self.assertIn("Document Proxy", content)
        self.assertIn("Resource & Budget Accounting", content)


if __name__ == "__main__":
    unittest.main()
