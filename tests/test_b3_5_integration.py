import gc
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evaluation.cli import run_evaluation
from evaluation.cost_tracker import BudgetExhaustedError, CostTracker
from evaluation.run_store import RunStore, TerminalRunStateError
from evaluation.schemas import (
    EvaluationJudgeOutput,
    RAGGenerationResult,
    RetrievedChunkInfo,
    RunStatus,
    TokenUsageReport,
)


class TestB35Integration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.temp_path = Path(self.temp_dir.name)
        self.db_path = self.temp_path / "evaluation_runs.db"
        self.reports_dir = self.temp_path / "reports"
        self.manifests_dir = self.temp_path / "manifests"

        # Mock RAG Service
        self.mock_rag_service = MagicMock()
        self.mock_rag_service.use_reranker = False
        self.mock_rag_service.similarity_threshold = 0.0
        self.mock_rag_service.llm.model = "gemini-2.5-flash"
        self.mock_rag_service.llm.max_retries = 1
        self.mock_rag_service._evaluation_telemetry_active = False

        # Default chunk mock
        mock_chunk = RetrievedChunkInfo(
            chunk_id="c1",
            document="Leanworx-Leave-Policy-09042026.pdf",
            text="Employees are entitled to 6 days of casual leave and 6 days of sick leave per year.",
            location="Page 2",
            distance=0.1,
            initial_rank=1,
            final_rank=1,
        )

        def mock_rag_generate(question, top_k=3):
            # Calls the wrapped llm.generate so intercepted_generate captures usage_metadata!
            llm_res = self.mock_rag_service.llm.generate("prompt")
            ans_text = getattr(llm_res, "text", str(llm_res))
            return {
                "answer": ans_text,
                "resolved_answer": "Employees are entitled to 6 days of sick leave per year.",
                "retrieved_chunks": [
                    {
                        "source": "Leanworx-Leave-Policy-09042026.pdf",
                        "location": "Page 2",
                        "content": "Employees are entitled to 6 days of sick leave per year.",
                    }
                ],
                "confidence_score": 0.95,
                "retrieval_latency_ms": 10.0,
                "generation_latency_ms": 25.0,
            }

        self.mock_rag_service.query.side_effect = mock_rag_generate
        self.mock_rag_service.generate.side_effect = mock_rag_generate
        self.mock_rag_service.hybrid_retriever.search.return_value = {
            "documents": [["Employees are entitled to 6 days of sick leave per year."]],
            "metadatas": [[{"source": "Leanworx-Leave-Policy-09042026.pdf", "location": "Page 2", "chunk_id": "c1"}]],
            "distances": [[0.1]],
        }

        # Mock LLM response with integer tokens using SimpleNamespace
        mock_meta = SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=20,
            total_token_count=120,
        )
        mock_response = SimpleNamespace(
            text="Employees are entitled to 6 days of sick leave per year [C1].",
            usage_metadata=mock_meta,
        )
        self.mock_rag_service.llm.client.models.generate_content.return_value = mock_response
        self.mock_rag_service.llm.generate.return_value = mock_response

        # Mock Judge Client
        judge_json = {
            "correctness_score": 1.0,
            "faithfulness_score": 1.0,
            "relevance_score": 1.0,
            "completeness_score": 1.0,
            "is_refusal": False,
            "refusal_scenario": "STANDARD_ANSWER",
            "refusal_appropriateness": 1.0,
            "claims": [
                {
                    "claim_id": 1,
                    "claim_text": "Employees receive 6 days sick leave",
                    "verdict": "SUPPORTED",
                    "cited_bracket": "[C1]",
                    "evidence_excerpt": "6 days of sick leave",
                    "rationale": "Directly stated in document",
                    "confidence": 1.0,
                }
            ],
            "dimension_rationales": {"correctness": "Accurate"},
        }
        mock_j_meta = SimpleNamespace(
            prompt_token_count=150,
            candidates_token_count=50,
            total_token_count=200,
        )
        mock_judge_resp = SimpleNamespace(
            text=json.dumps(judge_json),
            usage_metadata=mock_j_meta,
        )
        self.mock_judge_client = MagicMock(return_value=mock_judge_resp)
        self.mock_judge_client.models.generate_content.return_value = mock_judge_resp

    def tearDown(self):
        gc.collect()
        self.temp_dir.cleanup()

    def test_end_to_end_pilot_evaluation(self):
        """
        Full end-to-end integration pass in Pilot mode:
          - Runs all 5 pilot queries (Q01, Q09, Q13, Q18, Q25).
          - Executes retrieval, generation, citation verification, and LLM judge.
          - Publishes final manifest and renders Markdown scorecard.
          - Confirms budget accounting, split summaries, and metric segregation.
        """
        manifest = run_evaluation(
            run_id="pilot_integration_run_01",
            mode="full",
            benchmark_split="combined",
            pilot=True,
            allow_live_api=True,  # Mocked client allows call
            max_api_calls=20,
            max_cost_usd=0.50,
            db_dir=self.db_path,
            reports_dir=self.reports_dir,
            manifests_dir=self.manifests_dir,
            rag_service=self.mock_rag_service,
            llm_client=self.mock_judge_client,
        )

        self.assertEqual(manifest.status, RunStatus.COMPLETED.value)
        self.assertEqual(len(manifest.query_records), 5)

        # Confirm 5 pilot IDs
        executed_ids = [r.query_id for r in manifest.query_records]
        self.assertEqual(executed_ids, ["Q01", "Q09", "Q13", "Q18", "Q25"])

        # Check manifest file publication
        final_manifest_path = self.manifests_dir / "manifest_pilot_integration_run_01_final.json"
        self.assertTrue(final_manifest_path.exists())

        # Check scorecard file generation
        scorecard_path = self.reports_dir / "scorecard_pilot_integration_run_01.md"
        self.assertTrue(scorecard_path.exists())
        scorecard_text = scorecard_path.read_text(encoding="utf-8")
        self.assertIn("pilot_integration_run_01", scorecard_text)
        self.assertIn("Resource & Budget Accounting", scorecard_text)

        # Accounting verification
        self.assertGreater(manifest.accounting.total_outbound_calls, 0)
        self.assertGreater(manifest.accounting.total_prompt_tokens, 0)
        self.assertGreater(manifest.accounting.committed_cost_usd, 0.0)

    def test_budget_exhaustion_halts_and_persists_terminal(self):
        """
        Tests that setting a budget ceiling halts execution and transitions
        the run to BUDGET_EXHAUSTED.
        """
        with self.assertRaises(BudgetExhaustedError):
            run_evaluation(
                run_id="budget_exhaust_run_01",
                mode="full",
                benchmark_split="combined",
                pilot=True,
                allow_live_api=True,
                max_api_calls=1,  # Exhaust after 1 call
                max_cost_usd=0.0001,
                db_dir=self.db_path,
                reports_dir=self.reports_dir,
                manifests_dir=self.manifests_dir,
                rag_service=self.mock_rag_service,
                llm_client=self.mock_judge_client,
            )

        # Verify run status is BUDGET_EXHAUSTED in SQLite store
        store = RunStore(self.db_path)
        run_record = store.get_run("budget_exhaust_run_01")
        self.assertEqual(run_record["status"], RunStatus.BUDGET_EXHAUSTED.value)

        # Attempting to resume a BUDGET_EXHAUSTED run must be rejected with TerminalRunStateError
        with self.assertRaises(TerminalRunStateError):
            run_evaluation(
                run_id="budget_exhaust_run_01",
                mode="full",
                benchmark_split="combined",
                pilot=True,
                resume=True,
                allow_live_api=True,
                max_api_calls=1,
                max_cost_usd=0.0001,
                db_dir=self.db_path,
                reports_dir=self.reports_dir,
                manifests_dir=self.manifests_dir,
                rag_service=self.mock_rag_service,
                llm_client=self.mock_judge_client,
            )


if __name__ == "__main__":
    unittest.main()
