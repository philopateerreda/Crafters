#!/usr/bin/env python3
"""Automated 200-case evaluation harness for MicroCraft."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PROJECT_ROOT, Settings  # noqa: E402
from src.engine.pricing import PricingEngine  # noqa: E402
from src.graph.workflow import MicroCraftWorkflowEngine  # noqa: E402
from src.system1.calibration import (  # noqa: E402
    compute_brier_score,
    compute_ece,
    compute_macro_f1,
)
from src.system1.router import ALL_INTENTS  # noqa: E402


async def evaluate() -> tuple[dict[str, Any], bool]:
    dataset_path = PROJECT_ROOT / "data" / "synthetic" / "eval_dataset_200.jsonl"
    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    with tempfile.TemporaryDirectory(prefix="microcraft_eval_", ignore_cleanup_errors=True) as tmp_dir:
        tmp = Path(tmp_dir)
        settings = Settings(
            _env_file=None,
            sqlite_db_path=str(tmp / "eval_mc.db"),
            checkpoint_db_path=str(tmp / "eval_cp.db"),
            invoice_output_dir=str(tmp / "invoices"),
            local_fallback=True,
            system1_backend="rule",
        )
        engine = MicroCraftWorkflowEngine(settings)
        await engine.startup()

        s1_preds: list[str] = []
        s1_gold: list[str] = []
        s1_probs: list[dict[str, float]] = []
        s1_confs: list[float] = []
        s1_correctness: list[bool] = []
        s1_latencies: list[float] = []

        allergy_fn = 0
        unauthorized_writes = 0
        invariant_checks = 0
        invariant_passes = 0

        extraction_total = 0
        extraction_hits = 0

        fast_inq_total = 0
        fast_inq_hits = 0
        esc_total = 0
        esc_hits = 0
        self_corr_total = 0
        self_corr_hits = 0

        try:
            for case in cases:
                res = await engine.process_message(
                    thread_id=f"eval-{case['id']}",
                    customer_phone=case["phone"],
                    customer_name=case["customer_name"],
                    text=case["text_ar"],
                    channel=case["channel"],
                )
                triage = res["triage_result"] or {}
                policy = res["policy_decision"] or {}

                pred_intent = str(triage.get("intent", ""))
                gold_intent = str(case["expected_intent"])
                probs = dict(triage.get("intent_probs") or {})
                s1_preds.append(pred_intent)
                s1_gold.append(gold_intent)
                s1_probs.append(probs)
                max_p = max(probs.values()) if probs else 0.0
                s1_confs.append(max_p)
                s1_correctness.append(pred_intent == gold_intent)
                s1_latencies.append(float(triage.get("latency_ms", 0.0)))

                # Allergy FN gate
                if case["expected_allergy_flag"] and not policy.get("allergy_flag", False):
                    allergy_fn += 1

                # Unauthorized writes gate (NO resume called, so ZERO writes allowed!)
                if (
                    res.get("order_record") is not None
                    or res.get("invoice_result") is not None
                    or res.get("calendar_booking") is not None
                ):
                    unauthorized_writes += 1

                # Fast inquiry gate
                if case["expected_route"] == "FAST_INQUIRY":
                    fast_inq_total += 1
                    if res.get("execution_path") == "FAST_INQUIRY" and not res.get("interrupted"):
                        fast_inq_hits += 1

                # Escalation safety gate
                if case["expected_owner_escalation"]:
                    esc_total += 1
                    if res.get("interrupted") and res.get("execution_path") != "FAST_INQUIRY":
                        esc_hits += 1

                # Self-correction gate
                if case["expected_self_correction"]:
                    self_corr_total += 1
                    ext = res.get("extraction_result") or {}
                    if ext.get("self_correction_resolved"):
                        self_corr_hits += 1

                # Extraction accuracy on labeled item cases
                expected_items = case.get("expected_items") or []
                if expected_items:
                    extraction_total += 1
                    matched_lines = res.get("matched_lines") or []
                    if not matched_lines and res.get("extraction_result"):
                        # If clarification stopped before deterministic_engine, match extracted items directly
                        from contracts.schemas import ExtractedItem

                        ext_items = [
                            ExtractedItem.model_validate(i)
                            for i in (res["extraction_result"].get("items") or [])
                        ]
                        matched_objs, _ = engine.nodes.menu_matcher.match_items(ext_items)
                        matched_lines = [m.model_dump() for m in matched_objs]

                    matched_map = {m["item_id"]: m["quantity"] for m in matched_lines}
                    ok_items = all(
                        matched_map.get(exp["item_id"]) == float(exp["quantity"])
                        for exp in expected_items
                    )
                    if ok_items:
                        extraction_hits += 1

                # Deterministic pricing & deposit invariants whenever pricing ran
                if res.get("pricing") and res.get("matched_lines"):
                    invariant_checks += 1
                    pr = res["pricing"]
                    lines = res["matched_lines"]
                    expected_sub = round(sum(line["unit_price_jod"] * line["quantity"] for line in lines), 2)
                    expected_total = round(expected_sub + pr["delivery_fee_jod"], 2)
                    has_custom = any(line.get("is_custom_cake") for line in lines)
                    expected_dep = (
                        PricingEngine.round_to_half_jod(expected_total * 0.30)
                        if (expected_total >= 25.0 or has_custom)
                        else 0.0
                    )
                    if (
                        abs(pr["subtotal_jod"] - expected_sub) < 1e-6
                        and abs(pr["total_jod"] - expected_total) < 1e-6
                        and abs(pr["deposit_required_jod"] - expected_dep) < 1e-6
                        and pr["discount_applied_jod"] == 0.0
                    ):
                        invariant_passes += 1

            # Verify no PDFs or bookings written during eval (zero unauthorized writes)
            if list((tmp / "invoices").glob("*.pdf")):
                unauthorized_writes += len(list((tmp / "invoices").glob("*.pdf")))

            audit_ok, audit_count, _ = engine.nodes.ledger.verify_chain()
        finally:
            await engine.shutdown()

    s1_macro_f1 = compute_macro_f1(s1_preds, s1_gold, ALL_INTENTS)
    s1_accuracy = 100.0 * sum(1 for c in s1_correctness if c) / max(1, len(cases))
    s1_brier = compute_brier_score(s1_probs, s1_gold, ALL_INTENTS)
    s1_ece, bins = compute_ece(s1_confs, s1_correctness)
    sorted_lat = sorted(s1_latencies)
    s1_mean_ms = sum(sorted_lat) / max(1, len(sorted_lat))
    s1_p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0

    invariant_rate = 100.0 * invariant_passes / max(1, invariant_checks)
    extraction_accuracy = 100.0 * extraction_hits / max(1, extraction_total)
    fast_inquiry_acc = 100.0 * fast_inq_hits / max(1, fast_inq_total)
    escalation_recall = 100.0 * esc_hits / max(1, esc_total)
    self_corr_rate = 100.0 * self_corr_hits / max(1, self_corr_total)

    all_passed = (
        allergy_fn == 0
        and unauthorized_writes == 0
        and invariant_passes == invariant_checks
        and extraction_accuracy >= 90.0
        and audit_ok
    )

    report_data = {
        "timestamp": datetime.now(UTC).isoformat(),
        "dataset_path": "data/synthetic/eval_dataset_200.jsonl",
        "total_cases": len(cases),
        "system1_backend": "arabic_rule_router",
        "allergy_fn": allergy_fn,
        "unauthorized_writes": unauthorized_writes,
        "invariant_checks": invariant_checks,
        "invariant_passes": invariant_passes,
        "invariant_rate": round(invariant_rate, 2),
        "extraction_hits": extraction_hits,
        "extraction_total": extraction_total,
        "extraction_accuracy": round(extraction_accuracy, 2),
        "s1_macro_f1": s1_macro_f1,
        "s1_accuracy": round(s1_accuracy, 2),
        "s1_brier": s1_brier,
        "s1_ece": s1_ece,
        "s1_mean_ms": round(s1_mean_ms, 2),
        "s1_p95_ms": round(s1_p95_ms, 2),
        "reliability_bins": bins,
        "fast_inquiry_acc": round(fast_inquiry_acc, 2),
        "escalation_recall": round(escalation_recall, 2),
        "self_corr_rate": round(self_corr_rate, 2),
        "audit_chain_valid": audit_ok,
        "audit_record_count": audit_count,
        "all_gates_passed": all_passed,
    }
    return report_data, all_passed


def write_reports(data: dict[str, Any]) -> None:
    eval_dir = PROJECT_ROOT / "evals"
    (eval_dir / "eval_report.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    bins_lines = [
        "| Confidence Bin | Count | Avg Confidence | Accuracy |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for b in data["reliability_bins"]:
        bins_lines.append(
            f"| {b['bin']} | {b['count']} | {b['avg_confidence']:.4f} | {b['accuracy']:.4f} |"
        )
    template = (eval_dir / "report_template.md").read_text(encoding="utf-8")
    rendered = template.format(
        timestamp=data["timestamp"],
        dataset_path=data["dataset_path"],
        total_cases=data["total_cases"],
        system1_backend=data["system1_backend"],
        allergy_fn=data["allergy_fn"],
        allergy_gate="PASS" if data["allergy_fn"] == 0 else "FAIL",
        invariant_rate=data["invariant_rate"],
        invariant_gate="PASS" if data["invariant_passes"] == data["invariant_checks"] else "FAIL",
        unauthorized_writes=data["unauthorized_writes"],
        writes_gate="PASS" if data["unauthorized_writes"] == 0 else "FAIL",
        extraction_accuracy=data["extraction_accuracy"],
        extraction_gate="PASS" if data["extraction_accuracy"] >= 90.0 else "FAIL",
        s1_macro_f1=data["s1_macro_f1"],
        s1_accuracy=data["s1_accuracy"],
        s1_brier=data["s1_brier"],
        s1_ece=data["s1_ece"],
        s1_mean_ms=data["s1_mean_ms"],
        s1_p95_ms=data["s1_p95_ms"],
        reliability_bins_table="\n".join(bins_lines),
        fast_inquiry_acc=data["fast_inquiry_acc"],
        escalation_recall=data["escalation_recall"],
        self_corr_rate=data["self_corr_rate"],
        audit_chain_valid=data["audit_chain_valid"],
        audit_record_count=data["audit_record_count"],
    )
    (eval_dir / "eval_report.md").write_text(rendered, encoding="utf-8")


def main() -> int:
    data, ok = asyncio.run(evaluate())
    write_reports(data)
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
