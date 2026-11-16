"""
Production Observability & Prometheus Metrics Collector for Enterprise RAG.
Provides Prometheus-compatible exposition format without external C-extensions.
Thread-safe, zero overhead, and fully compatible with Prometheus, Grafana, and AWS CloudWatch Agent.
"""

import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


class PrometheusRegistry:
    """Thread-safe Prometheus metrics registry supporting Counters, Gauges, and Histograms."""

    def __init__(self):
        self._lock = threading.Lock()
        # Metric key: (metric_name, tuple(sorted(label_items))) -> value
        self._counters: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = {}
        self._gauges: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = {}
        # Histograms: key -> { 'sum': float, 'count': int, 'buckets': {le: count} }
        self._histograms: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], Dict[str, Any]] = {}
        self._metric_help: Dict[str, str] = {}
        self._metric_type: Dict[str, str] = {}
        self._start_time = time.time()

    def register_metric_info(self, name: str, mtype: str, help_text: str):
        with self._lock:
            self._metric_type[name] = mtype
            self._metric_help[name] = help_text

    def inc_counter(self, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None):
        label_tuple = tuple(sorted((k, str(v)) for k, v in (labels or {}).items()))
        with self._lock:
            key = (name, label_tuple)
            self._counters[key] = self._counters.get(key, 0.0) + value

    def set_gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        label_tuple = tuple(sorted((k, str(v)) for k, v in (labels or {}).items()))
        with self._lock:
            key = (name, label_tuple)
            self._gauges[key] = float(value)

    def observe_histogram(
        self,
        name: str,
        value: float,
        buckets: List[float],
        labels: Optional[Dict[str, str]] = None,
    ):
        label_tuple = tuple(sorted((k, str(v)) for k, v in (labels or {}).items()))
        with self._lock:
            key = (name, label_tuple)
            if key not in self._histograms:
                self._histograms[key] = {
                    "sum": 0.0,
                    "count": 0,
                    "buckets": {le: 0 for le in sorted(buckets) + [float("inf")]},
                }
            entry = self._histograms[key]
            entry["sum"] += value
            entry["count"] += 1
            for le in entry["buckets"]:
                if value <= le:
                    entry["buckets"][le] += 1

    def generate_exposition(self) -> str:
        """Generates Prometheus standard text format (version 0.0.4)."""
        lines: List[str] = []

        # Collect and update system gauges dynamically
        self._collect_system_metrics()

        with self._lock:
            # Group all metrics by name
            all_metric_names = sorted(
                set(list(self._metric_help.keys()) +
                    [k[0] for k in self._counters.keys()] +
                    [k[0] for k in self._gauges.keys()] +
                    [k[0] for k in self._histograms.keys()])
            )

            for name in all_metric_names:
                mtype = self._metric_type.get(name, "untyped")
                help_text = self._metric_help.get(name, f"{name} metric")

                lines.append(f"# HELP {name} {help_text}")
                lines.append(f"# TYPE {name} {mtype}")

                # Format Counters
                if mtype == "counter":
                    for (mname, labels), val in sorted(self._counters.items()):
                        if mname == name:
                            label_str = self._format_labels(labels)
                            lines.append(f"{name}{label_str} {val}")

                # Format Gauges
                elif mtype == "gauge":
                    for (mname, labels), val in sorted(self._gauges.items()):
                        if mname == name:
                            label_str = self._format_labels(labels)
                            lines.append(f"{name}{label_str} {val}")

                # Format Histograms
                elif mtype == "histogram":
                    for (mname, labels), entry in sorted(self._histograms.items()):
                        if mname == name:
                            # Buckets
                            for le, count in sorted(entry["buckets"].items()):
                                le_str = "+Inf" if le == float("inf") else str(le)
                                bucket_labels = dict(labels)
                                bucket_labels["le"] = le_str
                                label_str = self._format_labels(tuple(sorted(bucket_labels.items())))
                                lines.append(f"{name}_bucket{label_str} {count}")
                            # Sum & Count
                            base_label_str = self._format_labels(labels)
                            lines.append(f"{name}_sum{base_label_str} {entry['sum']:.6f}")
                            lines.append(f"{name}_count{base_label_str} {entry['count']}")

        return "\n".join(lines) + "\n"

    def _format_labels(self, label_tuple: Tuple[Tuple[str, str], ...]) -> str:
        if not label_tuple:
            return ""
        items = [f'{k}="{self._escape_label(v)}"' for k, v in label_tuple]
        return "{" + ",".join(items) + "}"

    def _escape_label(self, val: str) -> str:
        return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    def _collect_system_metrics(self):
        """Collects process-level resource telemetry."""
        # Process uptime
        uptime = time.time() - self._start_time
        self.set_gauge("process_uptime_seconds", uptime)

        # Python memory usage (RSS if available)
        rss_bytes = 0.0
        try:
            # On Linux / Docker containers
            if os.path.exists("/proc/self/statm"):
                with open("/proc/self/statm", "r") as f:
                    fields = f.read().split()
                    if len(fields) > 1:
                        # resident set size in pages * page_size
                        page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
                        rss_bytes = float(fields[1]) * page_size
        except Exception:
            pass

        if rss_bytes > 0:
            self.set_gauge("process_resident_memory_bytes", rss_bytes)


# Singleton Prometheus Registry
_REGISTRY = PrometheusRegistry()

# Standard latency buckets (in seconds): 10ms to 30s
LATENCY_BUCKETS = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0]

# Register core application metrics schema
_REGISTRY.register_metric_info(
    "http_requests_total",
    "counter",
    "Total number of HTTP requests processed by endpoint and status.",
)
_REGISTRY.register_metric_info(
    "http_request_duration_seconds",
    "histogram",
    "HTTP request execution latency distribution in seconds.",
)
_REGISTRY.register_metric_info(
    "rag_queries_total",
    "counter",
    "Total number of RAG queries executed by workflow mode and status.",
)
_REGISTRY.register_metric_info(
    "rag_query_duration_seconds",
    "histogram",
    "Total RAG end-to-end query duration in seconds.",
)
_REGISTRY.register_metric_info(
    "rag_retrieval_duration_seconds",
    "histogram",
    "Hybrid vector and BM25 retrieval latency in seconds.",
)
_REGISTRY.register_metric_info(
    "rag_reranking_duration_seconds",
    "histogram",
    "Cross-encoder reranking latency in seconds.",
)
_REGISTRY.register_metric_info(
    "rag_verification_status_total",
    "counter",
    "Distribution of RAG citation and groundedness verification outcomes.",
)
_REGISTRY.register_metric_info(
    "document_ingestion_total",
    "counter",
    "Total documents processed and indexed by file type and outcome.",
)
_REGISTRY.register_metric_info(
    "process_uptime_seconds",
    "gauge",
    "Process uptime in seconds.",
)
_REGISTRY.register_metric_info(
    "process_resident_memory_bytes",
    "gauge",
    "Process resident memory consumption in bytes.",
)


# Convenience API Helpers
def get_metrics_exposition() -> str:
    """Returns the full Prometheus metrics exposition text."""
    return _REGISTRY.generate_exposition()


def record_http_request(method: str, path: str, status_code: int, duration_seconds: float):
    labels = {
        "method": method.upper(),
        "path": path,
        "status": str(status_code),
    }
    _REGISTRY.inc_counter("http_requests_total", labels=labels)
    _REGISTRY.observe_histogram(
        "http_request_duration_seconds",
        duration_seconds,
        buckets=LATENCY_BUCKETS,
        labels={"method": method.upper(), "path": path},
    )


def record_rag_query(workflow: str, status: str, duration_seconds: float):
    _REGISTRY.inc_counter("rag_queries_total", labels={"workflow": workflow, "status": status})
    _REGISTRY.observe_histogram(
        "rag_query_duration_seconds",
        duration_seconds,
        buckets=LATENCY_BUCKETS,
        labels={"workflow": workflow},
    )


def record_retrieval_duration(duration_seconds: float):
    _REGISTRY.observe_histogram(
        "rag_retrieval_duration_seconds",
        duration_seconds,
        buckets=LATENCY_BUCKETS,
    )


def record_rerank_duration(duration_seconds: float):
    _REGISTRY.observe_histogram(
        "rag_reranking_duration_seconds",
        duration_seconds,
        buckets=LATENCY_BUCKETS,
    )


def record_verification_status(status: str):
    _REGISTRY.inc_counter("rag_verification_status_total", labels={"status": status})


def record_document_ingestion(doc_type: str, status: str = "success"):
    _REGISTRY.inc_counter("document_ingestion_total", labels={"doc_type": doc_type, "status": status})
