import json
import logging
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Disallowed payload keys to ensure document content or credentials never leak to n8n
DISALLOWED_PAYLOAD_KEYS = frozenset({
    "text",
    "content",
    "chunks",
    "embeddings",
    "file_bytes",
    "password",
    "hashed_password",
    "token",
    "access_token",
    "jwt",
    "secret",
})


@dataclass(frozen=True)
class DocumentLifecycleEvent:
    """
    Lightweight, sanitized event payload for n8n workflow automation.
    Carries strictly necessary metadata; never raw content or credentials.
    """
    event_id: str
    event_type: str  # "document.ingested" | "document.ingestion_failed" | "document.version_created" | "document.deleted" | "document.restored"
    tenant_id: str
    document_id: Optional[str]
    version_id: Optional[str]
    filename: str
    status: str      # "success" | "failed"
    timestamp: str   # ISO 8601 UTC
    pages_processed: Optional[int] = None
    chunks_created: Optional[int] = None
    error_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        # Defense-in-depth sanitization fence: guarantee no prohibited keys
        for key in list(data.keys()):
            if key in DISALLOWED_PAYLOAD_KEYS:
                data.pop(key, None)
        return data


def create_lifecycle_event(
    event_type: str,
    tenant_id: str,
    filename: str,
    status: str,
    document_id: Optional[str] = None,
    version_id: Optional[str] = None,
    pages_processed: Optional[int] = None,
    chunks_created: Optional[int] = None,
    error: Optional[Exception | str] = None,
    event_id: Optional[str] = None,
) -> DocumentLifecycleEvent:
    """Creates a validated, sanitized DocumentLifecycleEvent."""
    error_name = None
    if error is not None:
        if isinstance(error, Exception):
            error_name = type(error).__name__
        else:
            error_name = str(error)[:100]

    return DocumentLifecycleEvent(
        event_id=event_id or f"evt_{uuid.uuid4().hex}",
        event_type=event_type,
        tenant_id=tenant_id or "default",
        document_id=document_id,
        version_id=version_id,
        filename=os.path.basename(filename or "unknown"),
        status=status,
        timestamp=datetime.now(timezone.utc).isoformat(),
        pages_processed=pages_processed,
        chunks_created=chunks_created,
        error_type=error_name,
    )


def dispatch_webhook_event(
    event: DocumentLifecycleEvent,
    webhook_url: Optional[str] = None,
    webhook_secret: Optional[str] = None,
    timeout: float = 2.0,
    max_retries: int = 2,
) -> bool:
    """
    Dispatches a document lifecycle event to n8n via authenticated HTTP POST webhook.
    Guarantees:
      1. Short HTTP timeouts and bounded retries.
      2. Authenticated via Header Auth (X-N8N-Webhook-Secret).
      3. Non-blocking: failures are logged without crashing the caller or leaking secrets.
    """
    target_url = (webhook_url or os.getenv("N8N_WEBHOOK_URL", "")).strip()
    if not target_url:
        logger.debug("N8N_WEBHOOK_URL not configured. Webhook dispatch skipped for event %s", event.event_id)
        return False

    secret = (webhook_secret or os.getenv("N8N_WEBHOOK_SECRET", "")).strip()

    payload_data = event.to_dict()
    payload_bytes = json.dumps(payload_data, separators=(",", ":")).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Enterprise-RAG-Backend/1.0",
        "X-N8N-Webhook-Secret": secret,
    }

    req = urllib.request.Request(
        target_url,
        data=payload_bytes,
        headers=headers,
        method="POST",
    )

    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                if 200 <= response.status < 300:
                    logger.info(
                        "n8n webhook delivered successfully | event_id=%s | event_type=%s | status=%d",
                        event.event_id,
                        event.event_type,
                        response.status,
                    )
                    return True
                else:
                    logger.warning(
                        "n8n webhook rejected with HTTP %d | event_id=%s (attempt %d/%d)",
                        response.status,
                        event.event_id,
                        attempt,
                        max_retries,
                    )
        except urllib.error.HTTPError as http_err:
            logger.warning(
                "n8n webhook HTTP error | code=%d | event_id=%s (attempt %d/%d)",
                http_err.code,
                event.event_id,
                attempt,
                max_retries,
            )
            if http_err.code in (401, 403, 404):
                # Authentication/URL misconfiguration is not transient; do not retry
                break
        except Exception as conn_err:
            logger.warning(
                "n8n webhook delivery failed | error_type=%s | event_id=%s (attempt %d/%d)",
                type(conn_err).__name__,
                event.event_id,
                attempt,
                max_retries,
            )

        if attempt < max_retries:
            time.sleep(0.1 * attempt)

    return False
