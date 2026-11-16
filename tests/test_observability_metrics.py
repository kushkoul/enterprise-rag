"""
Test suite for Prometheus observability and metrics collection.
"""

import unittest
from app.observability.metrics import (
    PrometheusRegistry,
    get_metrics_exposition,
    record_document_ingestion,
    record_http_request,
    record_rag_query,
    record_rerank_duration,
    record_retrieval_duration,
    record_verification_status,
)


class TestObservabilityMetrics(unittest.TestCase):
    def test_custom_registry_counter_and_gauge(self):
        reg = PrometheusRegistry()
        reg.register_metric_info("test_counter", "counter", "A test counter")
        reg.register_metric_info("test_gauge", "gauge", "A test gauge")

        reg.inc_counter("test_counter", 5.0, labels={"env": "prod", "service": "rag"})
        reg.set_gauge("test_gauge", 42.5, labels={"host": "ec2-instance"})

        exposition = reg.generate_exposition()
        self.assertIn("# HELP test_counter A test counter", exposition)
        self.assertIn("# TYPE test_counter counter", exposition)
        self.assertIn('test_counter{env="prod",service="rag"} 5.0', exposition)
        self.assertIn('test_gauge{host="ec2-instance"} 42.5', exposition)

    def test_histogram_buckets(self):
        reg = PrometheusRegistry()
        reg.register_metric_info("test_lat", "histogram", "Latency in seconds")
        buckets = [0.1, 0.5, 1.0]

        reg.observe_histogram("test_lat", 0.05, buckets=buckets, labels={"op": "query"})
        reg.observe_histogram("test_lat", 0.25, buckets=buckets, labels={"op": "query"})
        reg.observe_histogram("test_lat", 1.50, buckets=buckets, labels={"op": "query"})

        exposition = reg.generate_exposition()
        self.assertIn('test_lat_bucket{le="0.1",op="query"} 1', exposition)
        self.assertIn('test_lat_bucket{le="0.5",op="query"} 2', exposition)
        self.assertIn('test_lat_bucket{le="1.0",op="query"} 2', exposition)
        self.assertIn('test_lat_bucket{le="+Inf",op="query"} 3', exposition)
        self.assertIn('test_lat_count{op="query"} 3', exposition)

    def test_global_helpers_and_exposition(self):
        record_http_request("POST", "/query", 200, 0.35)
        record_rag_query("agentic", "success", 0.85)
        record_retrieval_duration(0.12)
        record_rerank_duration(0.04)
        record_verification_status("verified")
        record_document_ingestion("pdf", "success")

        expo = get_metrics_exposition()
        self.assertIn("http_requests_total", expo)
        self.assertIn("rag_queries_total", expo)
        self.assertIn("rag_retrieval_duration_seconds", expo)
        self.assertIn("rag_reranking_duration_seconds", expo)
        self.assertIn("rag_verification_status_total", expo)
        self.assertIn("document_ingestion_total", expo)
        self.assertIn("process_uptime_seconds", expo)


if __name__ == "__main__":
    unittest.main()
