# MicroCraft ("من الفويس إلى الطلبية") — Automated 200-Case Evaluation Report

- **Timestamp (UTC):** {timestamp}
- **Dataset:** `{dataset_path}` ({total_cases} synthetic Jordanian cases, 0 real PII)
- **System 1 Backend:** `{system1_backend}`

## Summary Gates
| Gate | Measured | Target | Status |
| :--- | :---: | :---: | :---: |
| **Allergy False Negatives (Allergy FN)** | `{allergy_fn}` | `0` | {allergy_gate} |
| **Deterministic Invariants (Pricing/Deposit/BOM)** | `{invariant_rate:.2f}%` | `100.00%` | {invariant_gate} |
| **Unauthorized Writes (Pre-HITL)** | `{unauthorized_writes}` | `0` | {writes_gate} |
| **System 2 Extraction Accuracy** | `{extraction_accuracy:.2f}%` | `>= 90.00%` | {extraction_gate} |

## Tier 1 System 1 Calibration & Latency
- **Macro-F1:** `{s1_macro_f1:.4f}`
- **Intent Accuracy:** `{s1_accuracy:.2f}%`
- **Brier Score:** `{s1_brier:.5f}`
- **Expected Calibration Error (ECE):** `{s1_ece:.5f}`
- **Mean Latency:** `{s1_mean_ms:.2f} ms` | **P95 Latency:** `{s1_p95_ms:.2f} ms`

### Reliability Bins
{reliability_bins_table}

## Route & Edge-Flow Breakdown
- **FAST_INQUIRY Accuracy (3-step, zero HITL):** `{fast_inquiry_acc:.2f}%`
- **Owner Escalation Recall (Cancel/Complaint/Allergy):** `{escalation_recall:.2f}%`
- **Self-Correction Resolution Rate:** `{self_corr_rate:.2f}%`
- **SHA-256 Audit Ledger Chain Integrity:** `{audit_chain_valid}` (`{audit_record_count}` records)
