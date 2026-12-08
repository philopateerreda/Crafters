# MicroCraft ("من الفويس إلى الطلبية") — Automated 200-Case Evaluation Report

- **Timestamp (UTC):** 2026-12-08T13:17:20.038999+00:00
- **Dataset:** `data/synthetic/eval_dataset_200.jsonl` (200 synthetic Jordanian cases, 0 real PII)
- **System 1 Backend:** `arabic_rule_router`

## Summary Gates
| Gate | Measured | Target | Status |
| :--- | :---: | :---: | :---: |
| **Allergy False Negatives (Allergy FN)** | `0` | `0` | PASS |
| **Deterministic Invariants (Pricing/Deposit/BOM)** | `100.00%` | `100.00%` | PASS |
| **Unauthorized Writes (Pre-HITL)** | `0` | `0` | PASS |
| **System 2 Extraction Accuracy** | `100.00%` | `>= 90.00%` | PASS |

## Tier 1 System 1 Calibration & Latency
- **Macro-F1:** `0.9683`
- **Intent Accuracy:** `99.00%`
- **Brier Score:** `0.00333`
- **Expected Calibration Error (ECE):** `0.04921`
- **Mean Latency:** `0.10 ms` | **P95 Latency:** `0.11 ms`

### Reliability Bins
| Confidence Bin | Count | Avg Confidence | Accuracy |
| :--- | :---: | :---: | :---: |
| [0.7, 0.8] | 4 | 0.7008 | 1.0000 |
| [0.8, 0.9] | 12 | 0.8519 | 1.0000 |
| [0.9, 1.0] | 184 | 0.9518 | 0.9891 |

## Route & Edge-Flow Breakdown
- **FAST_INQUIRY Accuracy (3-step, zero HITL):** `100.00%`
- **Owner Escalation Recall (Cancel/Complaint/Allergy):** `100.00%`
- **Self-Correction Resolution Rate:** `100.00%`
- **SHA-256 Audit Ledger Chain Integrity:** `True` (`795` records)
