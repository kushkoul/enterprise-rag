import json
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import yaml
from fastapi import UploadFile

from app.auth.models import Role, User
from app.automation.webhook_dispatcher import (
    DISALLOWED_PAYLOAD_KEYS,
    DocumentLifecycleEvent,
    create_lifecycle_event,
    dispatch_webhook_event,
)


class TestN8NAutomation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp(prefix="n8n_test_")
        cls.project_root = Path(__file__).resolve().parents[1]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_dir, ignore_errors=True)

    def setUp(self):
        self.user = User(
            id="usr_n8n_tester",
            email="tester@enterprise.internal",
            hashed_password="fake",
            role=Role.CONTRIBUTOR.value,
            tenant_id="tenant_gamma",
        )

    # -----------------------------------------------------------------------
    # Test 1: Event Payload Schema & Sanitization Fence
    # -----------------------------------------------------------------------
    def test_01_webhook_event_payload_schema_and_sanitization(self):
        """Event payloads contain strictly necessary metadata; raw text, chunks, embeddings, and credentials are eliminated."""
        event = create_lifecycle_event(
            event_type="document.ingested",
            tenant_id="tenant_gamma",
            filename="quarterly_report.pdf",
            status="success",
            document_id="doc_12345",
            version_id="ver_67890",
            pages_processed=5,
            chunks_created=20,
        )

        data = event.to_dict()

        # Required fields present
        self.assertEqual(data["event_type"], "document.ingested")
        self.assertEqual(data["tenant_id"], "tenant_gamma")
        self.assertEqual(data["filename"], "quarterly_report.pdf")
        self.assertEqual(data["document_id"], "doc_12345")
        self.assertEqual(data["version_id"], "ver_67890")
        self.assertEqual(data["status"], "success")
        self.assertIn("timestamp", data)
        self.assertTrue(data["event_id"].startswith("evt_"))

        # Prohibited keys strictly absent
        for prohibited in DISALLOWED_PAYLOAD_KEYS:
            self.assertNotIn(prohibited, data)

    # -----------------------------------------------------------------------
    # Test 2: Webhook Dispatch Success with Header Authentication
    # -----------------------------------------------------------------------
    def test_02_webhook_dispatch_success_with_header_auth(self):
        """Dispatch transmits JSON payload with custom X-N8N-Webhook-Secret header."""
        event = create_lifecycle_event(
            event_type="document.ingested",
            tenant_id="tenant_gamma",
            filename="contracts.pdf",
            status="success",
        )

        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.__enter__.return_value = mock_response

        with patch("urllib.request.urlopen", return_value=mock_response) as mock_urlopen:
            success = dispatch_webhook_event(
                event=event,
                webhook_url="http://localhost:5678/webhook/document-lifecycle",
                webhook_secret="test_secret_key_123",
            )
            self.assertTrue(success)
            self.assertEqual(mock_urlopen.call_count, 1)

            # Inspect request sent to urlopen
            sent_req = mock_urlopen.call_args[0][0]
            self.assertEqual(sent_req.get_header("X-n8n-webhook-secret"), "test_secret_key_123")
            self.assertEqual(sent_req.get_header("Content-type"), "application/json")
            sent_payload = json.loads(sent_req.data.decode("utf-8"))
            self.assertEqual(sent_payload["filename"], "contracts.pdf")

    # -----------------------------------------------------------------------
    # Test 3: Unavailability & Failure Non-Blocking Resilience
    # -----------------------------------------------------------------------
    def test_03_webhook_dispatch_unavailability_non_blocking(self):
        """When n8n is offline, unreachable, or times out, dispatch returns False without raising or blocking."""
        event = create_lifecycle_event(
            event_type="document.ingestion_failed",
            tenant_id="tenant_gamma",
            filename="bad_file.pdf",
            status="failed",
            error=ValueError("Corrupt PDF header"),
        )

        import urllib.error

        # 1. Connection error / timeout simulation
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
            success = dispatch_webhook_event(
                event=event,
                webhook_url="http://localhost:5678/webhook/document-lifecycle",
                webhook_secret="secret",
                max_retries=1,
            )
            self.assertFalse(success)

        # 2. HTTP 500 server error simulation
        with patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError(
            url="http://localhost:5678", code=500, msg="Server Error", hdrs={}, fp=None
        )):
            success = dispatch_webhook_event(
                event=event,
                webhook_url="http://localhost:5678/webhook/document-lifecycle",
                webhook_secret="secret",
                max_retries=1,
            )
            self.assertFalse(success)

    # -----------------------------------------------------------------------
    # Test 4: Document Ingested Lifecycle Event Triggering
    # -----------------------------------------------------------------------
    def test_04_document_ingested_lifecycle_trigger(self):
        """FastAPI document upload triggers document.ingested event on success."""
        from app.api.routes import upload_document

        rand_id = uuid.uuid4().hex[:8]
        test_filename = f"success_test_{rand_id}.pdf"
        fake_pdf = f"%PDF-1.4\n%random-{rand_id}\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\nstartxref\n9\n%%EOF".encode("utf-8")
        upload_file = UploadFile(
            file=tempfile.SpooledTemporaryFile(),
            filename=test_filename,
        )
        upload_file.file.write(fake_pdf)
        upload_file.file.seek(0)

        dispatched_events = []

        def mock_dispatch(evt):
            dispatched_events.append(evt)
            return True

        with patch("app.api.routes.dispatch_webhook_event", side_effect=mock_dispatch), \
             patch("app.api.routes.ingestion_service.ingest_document") as mock_ingest:
            mock_ingest.return_value = {
                "filename": test_filename,
                "doc_type": "pdf",
                "pages_processed": 1,
                "units_processed": 1,
                "chunks_created": 3,
                "chunk_ids": ["c1", "c2", "c3"],
                "status": "success",
            }
            res = upload_document(file=upload_file, current_user=self.user)

        self.assertEqual(res["status"], "success")
        self.assertEqual(len(dispatched_events), 1)
        evt = dispatched_events[0]
        self.assertEqual(evt.event_type, "document.ingested")
        self.assertEqual(evt.filename, test_filename)
        self.assertEqual(evt.tenant_id, "tenant_gamma")
        self.assertEqual(evt.status, "success")
        self.assertEqual(evt.chunks_created, 3)

    # -----------------------------------------------------------------------
    # Test 5: Document Ingestion Failed Lifecycle Event Triggering
    # -----------------------------------------------------------------------
    def test_05_document_ingestion_failed_lifecycle_trigger(self):
        """FastAPI document upload triggers document.ingestion_failed event when processing rejects file."""
        from fastapi import HTTPException
        from app.api.routes import upload_document

        rand_id = uuid.uuid4().hex[:8]
        test_filename = f"corrupted_{rand_id}.pdf"
        upload_file = UploadFile(
            file=tempfile.SpooledTemporaryFile(),
            filename=test_filename,
        )
        upload_file.file.write(f"%PDF-1.4\n%random-{rand_id}\nCorrupt PDF body".encode("utf-8"))
        upload_file.file.seek(0)

        dispatched_events = []

        def mock_dispatch(evt):
            dispatched_events.append(evt)
            return True

        with patch("app.api.routes.dispatch_webhook_event", side_effect=mock_dispatch), \
             patch("app.api.routes.ingestion_service.ingest_document", side_effect=ValueError("Invalid unit stream")):
            with self.assertRaises(HTTPException) as ctx:
                upload_document(file=upload_file, current_user=self.user)
            self.assertEqual(ctx.exception.status_code, 400)

        self.assertEqual(len(dispatched_events), 1)
        evt = dispatched_events[0]
        self.assertEqual(evt.event_type, "document.ingestion_failed")
        self.assertEqual(evt.filename, test_filename)
        self.assertEqual(evt.status, "failed")
        self.assertIn("ValueError", evt.error_type)

    # -----------------------------------------------------------------------
    # Test 6: Idempotency & Unique Event IDs
    # -----------------------------------------------------------------------
    def test_06_idempotency_and_event_id_uniqueness(self):
        """Consecutive events produce distinct, collision-free event identifiers."""
        event1 = create_lifecycle_event("document.ingested", "tenant_a", "file1.pdf", "success")
        event2 = create_lifecycle_event("document.ingested", "tenant_a", "file1.pdf", "success")

        self.assertNotEqual(event1.event_id, event2.event_id)
        self.assertTrue(event1.event_id.startswith("evt_"))
        self.assertTrue(event2.event_id.startswith("evt_"))

    # -----------------------------------------------------------------------
    # Test 7: FastAPI Health Endpoint Compatibility for n8n Monitor
    # -----------------------------------------------------------------------
    def test_07_health_endpoint_response_schema_for_n8n(self):
        """FastAPI /health endpoint returns expected status structure consumed by n8n health monitor workflow."""
        from app.api.routes import health_check
        health_res = health_check()
        self.assertIn("status", health_res)
        self.assertEqual(health_res["status"], "healthy")

    # -----------------------------------------------------------------------
    # Test 8: Docker Compose n8n Configuration Validation
    # -----------------------------------------------------------------------
    def test_08_docker_compose_n8n_configuration(self):
        """docker-compose.yml properly isolates n8n under automation profile with localhost port binding."""
        compose_path = self.project_root / "docker-compose.yml"
        self.assertTrue(compose_path.exists())

        with open(compose_path, "r", encoding="utf-8") as f:
            compose_data = yaml.safe_load(f)

        services = compose_data.get("services", {})
        self.assertIn("n8n", services)
        n8n_svc = services["n8n"]

        # Image specification
        self.assertEqual(n8n_svc.get("image"), "n8nio/n8n:2.47.5")

        # Automation profile isolation
        self.assertIn("automation", n8n_svc.get("profiles", []))

        # Localhost-only port binding
        ports = n8n_svc.get("ports", [])
        self.assertTrue(any("127.0.0.1:5678:5678" in p for p in ports))
        self.assertFalse(any("0.0.0.0:5678" in p for p in ports))

        # Volume isolation: mounts n8n_data only; does NOT mount rag_data or ChromaDB
        volumes = n8n_svc.get("volumes", [])
        self.assertTrue(any("n8n_data:" in v for v in volumes))
        self.assertFalse(any("rag_data:" in v for v in volumes))
        self.assertFalse(any("/app/data" in v for v in volumes))

        # Security options
        self.assertIn("no-new-privileges:true", n8n_svc.get("security_opt", []))

        # Declared named volumes
        declared_volumes = compose_data.get("volumes", {})
        self.assertIn("n8n_data", declared_volumes)

    # -----------------------------------------------------------------------
    # Test 9: n8n Workflow JSON Deliverables Validity
    # -----------------------------------------------------------------------
    def test_09_n8n_workflow_json_deliverables_validity(self):
        """Exported n8n workflow files parse as valid JSON and contain required nodes without private secrets."""
        workflows_dir = self.project_root / "automation" / "n8n" / "workflows"
        self.assertTrue(workflows_dir.exists())

        lifecycle_path = workflows_dir / "document_lifecycle_workflow.json"
        health_path = workflows_dir / "health_monitoring_workflow.json"

        self.assertTrue(lifecycle_path.exists())
        self.assertTrue(health_path.exists())

        # Validate Lifecycle Workflow
        with open(lifecycle_path, "r", encoding="utf-8") as f:
            lifecycle_wf = json.load(f)
        lifecycle_node_types = [n.get("type") for n in lifecycle_wf.get("nodes", [])]
        self.assertIn("n8n-nodes-base.webhook", lifecycle_node_types)
        self.assertIn("n8n-nodes-base.code", lifecycle_node_types)
        self.assertIn("n8n-nodes-base.if", lifecycle_node_types)

        # Validate Health Monitoring Workflow
        with open(health_path, "r", encoding="utf-8") as f:
            health_wf = json.load(f)
        health_node_types = [n.get("type") for n in health_wf.get("nodes", [])]
        self.assertIn("n8n-nodes-base.scheduleTrigger", health_node_types)
        self.assertIn("n8n-nodes-base.httpRequest", health_node_types)
        self.assertIn("n8n-nodes-base.if", health_node_types)

        # Verify zero hardcoded secrets in JSON exports
        for wf_file in (lifecycle_path, health_path):
            with open(wf_file, "r", encoding="utf-8") as f:
                content = f.read().lower()
                self.assertNotIn("sec_9f4b", content)
                self.assertNotIn("d7a9b1c3", content)
                self.assertNotIn("password123", content)


if __name__ == "__main__":
    unittest.main()
