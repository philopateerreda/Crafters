# MicroCraft ("من الفويس إلى الطلبية") — Automated 200-Case Evaluation Report

- **Timestamp (UTC):** 2026-12-07T17:31:02.187561+00:00
- **Dataset:** `data/synthetic/eval_dataset_200.jsonl` (200 synthetic Jordanian cases, 0 real PII)
- **System 1 Backend:** `arabic_rule_router`

## Summary Gates
| Gate | Measured | Target | Status |
| :--- | :---: | :---: | :---: |
| **Allergy False Negatives (Allergy FN)** | `0` | `0` | PASS |
| **Deterministic Invariants (Pricing/Deposit/BOM)** | `100.00%` | `100.00%` | PASS |
| **Unauthorized Writes (Pre-HITL)** | `0` | `0` | PASS |
| **System 2 Extraction Accuracy** | `95.79%` | `>= 90.00%` | PASS |

## Tier 1 System 1 Calibration & Latency
- **Macro-F1:** `0.9371`
- **Intent Accuracy:** `97.00%`
- **Brier Score:** `0.00471`
- **Expected Calibration Error (ECE):** `0.05884`
- **Mean Latency:** `0.11 ms` | **P95 Latency:** `0.16 ms`

### Reliability Bins
| Confidence Bin | Count | Avg Confidence | Accuracy |
| :--- | :---: | :---: | :---: |
| [0.5, 0.6] | 4 | 0.5170 | 0.0000 |
| [0.7, 0.8] | 4 | 0.7008 | 1.0000 |
| [0.8, 0.9] | 12 | 0.8519 | 1.0000 |
| [0.9, 1.0] | 180 | 0.9515 | 0.9889 |

## Route & Edge-Flow Breakdown
- **FAST_INQUIRY Accuracy (3-step, zero HITL):** `100.00%`
- **Owner Escalation Recall (Cancel/Complaint/Allergy):** `100.00%`
- **Self-Correction Resolution Rate:** `100.00%`
- **SHA-256 Audit Ledger Chain Integrity:** `True` (`673` records)
