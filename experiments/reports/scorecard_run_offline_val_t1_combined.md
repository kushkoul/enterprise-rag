# Evaluation Scorecard — Run: `run_offline_val_t1_combined`

> **Status:** `COMPLETED` | **Mode:** `retrieval_only` | **Split:** `combined`
> **Created:** `2026-11-14T14:23:50.221414+00:00` | **Completed:** `2026-11-14T14:24:11.959384+00:00`
> **Platform:** `Windows-11-10.0.26300-SP0` | **Python:** `3.14.10` | **google-genai:** `3.2.0`

### Integrity Fingerprints
- **Configuration SHA-256:** `c54c4a7eb9a6c3cb`
- **Dataset SHA-256:** `fa1728815d20b938`

## 1. Resource & Budget Accounting
| Metric | Value | Budget Limit | Status |
| :--- | :--- | :--- | :--- |
| **Outbound API Calls** | 0 | Unlimited | Within Budget |
| **Committed Cost (USD)** | $0.0000 | Unlimited | Within Budget |
| **Reserved Cost (USD)** | $0.0000 | — | Outstanding Reservations |
| **Cached Requests** | 0 | — | Free (Zero Spend) |
| **Total Tokens** | 0 (Prompt: 0, Output: 0) | — | — |
| **HTTP 429 Errors** | 0 | — | Rate Limits Handled |
| **Timeout Errors** | 0 | — | Timeouts Handled |
| **HTTP 5xx Errors** | 0 | — | Upstream Errors Handled |
| **Other Errors** | 0 | — | Other Failures Handled |

## 2. Split-Wise Retrieval Performance (@5)
| Benchmark Split | Queries (Ans / Unans) | Document Recall | Evidence Recovery | Standard Precision | Observed Precision | MRR | nDCG | nDCG Type |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **leave_policy** | 20 (15 / 5) | 100.0% | 100.0% | 96.0% | 96.0% | 1.0000 | 0.9570 | Document Proxy |
| **multi_format** | 30 (24 / 6) | 100.0% | 97.9% | 76.7% | 76.7% | 1.0000 | 0.9462 | Evidence Passages |
| **combined** | 50 (39 / 11) | 100.0% | 98.7% | 84.1% | 84.1% | 1.0000 | 0.9504 | Evidence Passages |

> [!NOTE]
> In the **leave_policy** benchmark, target annotations exist at the document level (`Leanworx-Leave-Policy-09042026.pdf`) rather than granular passages. `Evidence Recovery` is reported as `N/A` and `nDCG` evaluates document-level proxy ranking.
