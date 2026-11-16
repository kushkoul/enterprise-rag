# Phase B1.3 — OCR Benchmark Evaluation Report

> **Evaluated At:** `2026-11-14T14:51:50.945243+00:00`
> **OCR Engine:** `Local Tesseract (Deterministic Boundary Mock)`
> **Language:** `eng` | **Render DPI:** `200`

## 1. Executive Summary Metrics

| Evaluation Metric | Measured Value | Target Benchmark | Status |
| :--- | :---: | :---: | :---: |
| **Page Extraction Success Rate** | 100.0% (4/4) | 100.0% | PASS |
| **Page Association Accuracy** | 100.0% | 100.0% | PASS |
| **Extraction Method Accuracy** | 100.0% | 100.0% | PASS |
| **Mean Character Error Rate (CER)** | 0.14% (0.0014) | < 3.00% | PASS |
| **OCR Evidence Retrieval Recall (@2)** | 100.0% | 100.0% | PASS |

## 2. Document & Page-Level Extraction Quality

| Document | Page | Expected Mode | Actual Method | is_ocr | Confidence | Characters | CER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `scanned_vendor_invoice.pdf` | 1 | `ocr` | `ocr` | True | 94.0% | 175 | 0.57% |
| `scanned_audit_finding.pdf` | 1 | `ocr` | `ocr` | True | 96.0% | 231 | 0.00% |
| `mixed_operations_handbook.pdf` | 1 | `native` | `native_text` | False | N/A | 153 | 0.00% |
| `mixed_operations_handbook.pdf` | 2 | `ocr` | `ocr` | True | 93.0% | 188 | 0.00% |

## 3. Downstream Evidence Retrieval Performance

| Query | Target Document | Expected Evidence | Recovered | Rank | Top Source Method |
| :--- | :--- | :--- | :---: | :---: | :---: |
| "total amount due on Apex Cloud Systems invoice" | `scanned_vendor_invoice.pdf` | "$46,006.25" | YES | #1 | `ocr` |
| "database encryption master keys rotation audit" | `scanned_audit_finding.pdf` | "encryption master keys was disabled" | YES | #1 | `ocr` |
| "emergency diesel generator load-bank testing schedule" | `mixed_operations_handbook.pdf` | "minimum of 4 hours" | YES | #1 | `ocr` |

## 4. Architectural Confirmations

- **Mixed Document Handling:** Native text pages bypass Tesseract completely; scanned pages trigger OCR independently.
- **Page Number Integrity:** 1-based physical page indices and `Page N` citations are strictly preserved.
- **Metadata Persistence:** `extraction_method`, `is_ocr`, and `ocr_confidence` propagate through chunking into ChromaDB.
- **Isolated Evaluation:** Storage directories and collections are strictly disjoint from production ChromaDB.
