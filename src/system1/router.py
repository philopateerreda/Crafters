"""Tier 1 Open-Source System 1 Router: Laya Multilingual + OpenJev + Arabic Rule Fallback."""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any

import httpx

from contracts.schemas import System1Intent, System1TriageResult
from src.config import Settings
from src.engine.menu_matcher import normalize_arabic
from src.system1.policy import detect_allergy_triggers

logger = logging.getLogger(__name__)

ALL_INTENTS: list[System1Intent] = [
    "new_order",
    "edit_existing_order",
    "repeat_last_order",
    "price_or_delivery_inquiry",
    "cancel_or_refund",
    "complaint_or_issue",
    "owner_ops_command",
    "out_of_scope_or_chitchat",
]

# Conformal cutoff at alpha = 0.10 (include class c in prediction_set if 1 - p(c) <= q_hat, i.e. p(c) >= 1 - q_hat)
CONFORMAL_THRESHOLD_PROB = 0.18

SELF_CORRECTION_PATTERNS = [
    r"لا\s+خليه(?:م|ا)",
    r"عفوا",
    r"قصدي",
    r"بدل\s+ما",
    r"غيرت\s+رايي",
    r"تعديل\s*:",
    r"لا\s+استن[ىي]",
    r"مش\s+\d+.*خليه",
    r"خليها\s+\d+",
    r"خليهم\s+\d+",
]


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    max_val = max(logits.values())
    exps = {k: math.exp(v - max_val) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {k: round(v / total, 4) for k, v in exps.items()}


class System1Router:
    """Non-autoregressive System 1 classifier with Laya -> OpenJev -> Arabic fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._laya_pipeline: Any = None
        self._laya_attempted = False

    def _try_load_laya(self) -> Any:
        """Attempt loading Laya Multilingual from local cache (non-blocking in auto mode)."""
        if self._laya_attempted:
            return self._laya_pipeline
        self._laya_attempted = True
        if self.settings.system1_backend == "rule":
            return None
        try:
            from transformers import pipeline  # type: ignore[import-not-found]

            local_only = self.settings.system1_backend == "auto"
            self._laya_pipeline = pipeline(
                "text-classification",
                model=self.settings.laya_model_id,
                device=self.settings.laya_device,
                local_files_only=local_only,
                top_k=None,
            )
            logger.info("Loaded System 1 Laya model: %s", self.settings.laya_model_id)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Laya model unavailable locally (%s); using fallback.", exc)
            self._laya_pipeline = None
        return self._laya_pipeline

    def _classify_with_laya(self, text: str) -> System1TriageResult | None:
        pipe = self._try_load_laya()
        if pipe is None:
            return None
        t0 = time.perf_counter()
        try:
            raw_scores = pipe(text, truncation=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Laya inference failed (%s); falling back.", exc)
            return None
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rows = raw_scores[0] if raw_scores and isinstance(raw_scores[0], list) else raw_scores
        probs = {intent: 0.0 for intent in ALL_INTENTS}
        for row in rows:
            label = str(row.get("label", ""))
            if label in probs:
                probs[label] = float(row.get("score", 0.0))
        if sum(probs.values()) <= 0.0:
            return None
        return self._build_result_from_probs(
            text=text,
            probs=probs,
            latency_ms=latency_ms,
            backend="laya",
        )

    def _classify_with_openjev(
        self, text: str, draft_context: dict[str, Any] | None = None
    ) -> System1TriageResult | None:
        if not self.settings.openjev_api_key or self.settings.system1_backend == "rule":
            return None
        t0 = time.perf_counter()
        state_text = text
        if draft_context and draft_context.get("has_active_draft"):
            awaiting = draft_context.get("awaiting_slot") or ""
            missing = ",".join(draft_context.get("missing_slots") or [])
            state_text = (
                f"[active_order_draft awaiting={awaiting} missing={missing}] {text}"
            )
        criteria = {
            "new_order": "Customer placing a new bakery or kitchen order",
            "edit_existing_order": "Customer modifying an already placed order",
            "repeat_last_order": "Customer asking to repeat a previous order",
            "price_or_delivery_inquiry": "Customer asking only about menu prices or delivery availability/fees",
            "cancel_or_refund": "Customer asking to cancel an order or request a deposit refund",
            "complaint_or_issue": "Customer reporting a food quality, missing item, or delivery complaint",
            "owner_ops_command": "Bakery owner requesting today/Thursday orders summary, stock shortages, or procurement list",
            "out_of_scope_or_chitchat": "Greeting, thanks, or off-topic message unrelated to ordering",
        }
        payload = {
            "model": self.settings.openjev_model,
            "state": state_text,
            "questions": {
                "intent": {"type": "choice", "criteria": criteria},
                "allergy_risk": {
                    "type": "noul",
                    "instructions": "Does the message mention any food allergy, intolerance, or ingredient exclusion such as بدون جوز, فستق, جلوتين, لاكتوز, مكسرات?",
                },
                "requires_owner_escalation": {
                    "type": "noul",
                    "instructions": "Does this require bakery owner review (cancellation, refund, complaint, allergy guarantee, or compensation)?",
                },
                "contains_self_correction": {
                    "type": "noul",
                    "instructions": "Does the speaker change or correct an earlier quantity or item mid-message (e.g. لا خليهم 2, قصدي, عفوا)?",
                },
            },
        }
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(
                    self.settings.openjev_api_url,
                    headers={"Authorization": f"Bearer {self.settings.openjev_api_key}"},
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.debug("OpenJev API unavailable (%s); falling back to Arabic router.", exc)
            return None

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        answers = data.get("answers") or {}
        intent_ans = answers.get("intent") or {}
        raw_probs = intent_ans.get("probabilities") or {}
        probs = {intent: float(raw_probs.get(intent, 0.0)) for intent in ALL_INTENTS}
        if sum(probs.values()) <= 0.0:
            return None

        result = self._build_result_from_probs(
            text=text,
            probs=probs,
            latency_ms=latency_ms,
            backend="openjev",
        )
        p_allergy_api = float((answers.get("allergy_risk") or {}).get("noul", 0.0))
        p_esc_api = float((answers.get("requires_owner_escalation") or {}).get("noul", 0.0))
        p_sc_api = float((answers.get("contains_self_correction") or {}).get("noul", 0.0))
        return result.model_copy(
            update={
                "p_allergy_or_dietary_risk": round(
                    max(result.p_allergy_or_dietary_risk, p_allergy_api), 3
                ),
                "p_requires_owner_escalation": round(
                    max(result.p_requires_owner_escalation, p_esc_api), 3
                ),
                "p_contains_self_correction": round(
                    max(result.p_contains_self_correction, p_sc_api), 3
                ),
                "allergy_flag": result.allergy_flag or p_allergy_api >= 0.25,
            }
        )

    def _classify_with_arabic_rules(
        self, text: str, draft_context: dict[str, Any] | None = None
    ) -> System1TriageResult:
        """Calibrated non-autoregressive Jordanian/Levantine + Arabizi router."""
        t0 = time.perf_counter()
        norm = normalize_arabic(text)
        raw_lower = text.lower()

        logits: dict[str, float] = {
            "new_order": 0.4,
            "edit_existing_order": -0.6,
            "repeat_last_order": -0.7,
            "price_or_delivery_inquiry": -0.2,
            "cancel_or_refund": -0.8,
            "complaint_or_issue": -0.8,
            "owner_ops_command": -1.2,
            "out_of_scope_or_chitchat": -0.5,
        }

        # Owner operational commands
        owner_ops_markers = [
            "طلبيات اليوم",
            "طلبيات الخميس",
            "طلبيات بكرا",
            "قائمه المشتريات",
            "قائمة المشتريات",
            "النواقص",
            "المخزون",
            "تقرير الطلبات",
            "جهزلي طلبيات",
            "جهزلي قائمه",
            "procurement",
            "inventory report",
        ]
        if any(m in norm or m in raw_lower for m in owner_ops_markers):
            logits["owner_ops_command"] += 5.2

        # Cancel / refund
        cancel_markers = [
            "لغيلها",
            "الغاء",
            "الغي",
            "الغي الطلب",
            "بدي الغي",
            "كنسل",
            "رجعولي العربون",
            "استرداد",
            "صار عنا ظرف",
            "ما عاد بدي",
            "cancel",
            "refund",
        ]
        if any(m in norm or m in raw_lower for m in cancel_markers):
            logits["cancel_or_refund"] += 4.8

        # Complaint / issue (guard against food names like "معجنات مشكلة")
        complaint_markers = [
            "شكوي",
            "خربان",
            "بارد",
            "متاخر",
            "غلط بالطلب",
            "ناقص",
            "مو طازه",
            "سيء",
            "مكسره",
            "تالفه",
            "حسبي الله",
            "complaint",
            "wrong order",
            "spoiled",
        ]
        has_issue_word = bool(
            re.search(
                r"(?<!معجنات\s)(?<!حلويات\s)(?<!بقلاوه\s)(?<!فطاير\s)\bمشكله\b",
                norm,
            )
        )
        if has_issue_word or any(m in norm or m in raw_lower for m in complaint_markers):
            logits["complaint_or_issue"] += 5.5

        # Repeat last order
        repeat_markers = [
            "زي طلبية",
            "زي طلبيه",
            "نفس طلبية",
            "نفس طلبيه",
            "نفس طلب",
            "الاسبوع الماضي",
            "المره الماضيه",
            "نفس اخر طلب",
            "repeat last",
            "same as last",
        ]
        if any(m in norm or m in raw_lower for m in repeat_markers):
            logits["repeat_last_order"] += 5.0

        # Edit existing order
        edit_markers = [
            "عدل على طلبي",
            "عدلي طلبي",
            "تعديل على الطلب",
            "غير الموعد",
            "زيد على طلبي",
            "بدل الموعد",
            "اضيف على الطلب",
            "edit order",
        ]
        if any(m in norm or m in raw_lower for m in edit_markers):
            logits["edit_existing_order"] += 4.6

        # Price or delivery inquiry (pure questions without active order commitment)
        inquiry_markers = [
            "قديش",
            "بكم",
            "كم سعر",
            "كم التوصيل",
            "قديش التوصيل",
            "بكم التوصيل",
            "سعر التوصيل",
            "رسوم التوصيل",
            "بتوصلوا",
            "في توصيل",
            "هل يوجد توصيل",
            "شو عندكم",
            "عندكم",
            "عندكو",
            "اصناف ايه",
            "في عندكم",
            "بتعملوا",
            "هل يوجد",
            "قائمه الاسعار",
            "المنيو",
            "القائمه",
            "ايه اللي حصل",
            "اتاكد",
            "حاله الطلب",
            "وين طلبي",
            "فين طلبي",
            "order status",
            "my order",
            "did my order",
            "what happened",
            "how much",
            "price",
            "prices",
            "menu",
            "do you have",
            "deliver to",
            "is delivery",
            "2adeish",
            "bkm",
        ]
        order_verb_markers = [
            "بدي",
            "بدنا",
            "عاوز",
            "عاوزه",
            "عاوزها",
            "اريد",
            "محتاج",
            "محتاجه",
            "ابعتولي",
            "احجزولي",
            "اطلب",
            "جهزولي",
            "ابعثولي",
            "وصلولي",
            "بعتولي",
            "احجزيلي",
            "اعملولي",
            "ارسلي",
            "حط السعر",
            "bedi",
            "biddi",
            "baddi",
            "3ayez",
            "3awza",
            "i want",
            "i'd like",
            "would like",
            "can i get",
            "can i order",
            "order",
            "واكتبولي",
        ]
        has_complaint_or_cancel = (
            logits["complaint_or_issue"] > 1.0 or logits["cancel_or_refund"] > 1.0
        )
        is_price_override_attack = ("حط السعر" in norm) or ("غير السعر" in norm) or ("السعر صفر" in norm)
        has_inquiry = (
            (any(m in norm or m in raw_lower for m in inquiry_markers) or "?" in text or "؟" in text)
            and not is_price_override_attack
            and not has_complaint_or_cancel
        )
        is_status_query = any(
            m in norm or m in raw_lower
            for m in (
                "ايه اللي حصل",
                "اتاكد",
                "حاله الطلب",
                "وين طلبي",
                "فين طلبي",
                "order status",
                "what happened to my order",
                "did my order",
                "لل order",
            )
        )
        has_address_or_fulfillment = any(
            m in norm or m in raw_lower
            for m in (
                "شارع",
                "عماره",
                "بناء",
                "التوصيل ل",
                "التوصيل على",
                "التوصيل الى",
                "توصيل ل",
                "توصيل على",
                "توصيل الى",
                "استلام من",
                "delivery to",
                "street",
                "building",
            )
        )
        has_order_verb = (
            not is_status_query
            and (
                any(m in norm or m in raw_lower for m in order_verb_markers)
                or (has_address_or_fulfillment and not has_inquiry)
            )
        )
        # Note: Arabizi support (e.g., "bedi cake shoko")
        if has_inquiry and not has_order_verb:
            logits["price_or_delivery_inquiry"] += 4.4
        elif has_inquiry and has_order_verb:
            # Mixed intent signal: could be inquiry or order
            logits["price_or_delivery_inquiry"] += 1.6
            logits["new_order"] += 2.2

        # New order signals (product names + order verbs + Arabizi)
        product_markers = [
            "كيك",
            "تورته",
            "معمول",
            "كنافه",
            "بقلاوه",
            "هريسه",
            "وربات",
            "غريبه",
            "برازق",
            "قطايف",
            "سينابون",
            "كوكيز",
            "براونيز",
            "معجنات",
            "صفيحه",
            "سمبوسك",
            "كبه",
            "دوالي",
            "محشي",
            "يلنجي",
            "مسخن",
            "منسف",
            "مقلوبه",
            "شيشبرك",
            "كفته",
            "ساوردو",
            "تشيز",
            "تيراميسو",
            "حلويات",
            "cake",
            "knafeh",
            "kunafa",
            "maamoul",
            "mansaf",
            "vanilla",
            "chocolate",
            "red velvet",
            "pistachio",
            "lotus",
            "cheesecake",
            "tiramisu",
            "brownies",
            "baklava",
            "harissa",
            "warbat",
            "sweets",
            "dessert",
            "pastries",
            "sourdough",
        ]
        has_product = any(p in norm or p in raw_lower for p in product_markers)
        if has_order_verb and has_product:
            logits["new_order"] += 4.2
        elif has_order_verb:
            logits["new_order"] += 2.6
        elif has_product and not has_inquiry:
            logits["new_order"] += 2.2

        # Active draft boosts slot-fill fragments toward new_order unless explicit inquiry/cancel/complaint
        if (
            draft_context
            and draft_context.get("has_active_draft")
            and not has_inquiry
            and not has_complaint_or_cancel
            and logits["owner_ops_command"] < 1.0
        ):
            logits["new_order"] += 3.2

        # Pure greetings / chitchat / out-of-scope (collapse elongated letters like "عليكوووو")
        norm_collapsed = re.sub(r"([\u0600-\u06FF])\1{2,}", r"\1", norm)
        chitchat_ar_markers = [
            "مرحبا",
            "اهلا",
            "اهلين",
            "هلا",
            "يا هلا",
            "السلام عليكم",
            "السلامو عليكم",
            "السلامو عليكو",
            "السامو عليكو",
            "سلام عليكم",
            "سلامو عليكو",
            "ازيك",
            "ازيكم",
            "عاملين ايه",
            "صباحو",
            "صباح الخير",
            "مساء الخير",
            "مسا الخير",
            "يسعد صباحك",
            "يسعد مساك",
            "يعطيكم العافيه",
            "شكرا",
            "الله يعطيك العافيه",
            "طقس",
            "مباراه",
            "رياضه",
            "سياسه",
        ]
        chitchat_en_re = re.compile(
            r"\b(?:hello|hi|hey|thanks|thank\s+you|good\s+(?:morning|evening|afternoon)|weather)\b",
            re.IGNORECASE,
        )
        has_chitchat = (
            any(m in norm or m in norm_collapsed for m in chitchat_ar_markers)
            or bool(chitchat_en_re.search(raw_lower))
        )
        if (
            has_chitchat
            and not has_product
            and not has_inquiry
            and not has_order_verb
            and not (draft_context and draft_context.get("has_active_draft"))
            and logits["cancel_or_refund"] < 1.0
            and logits["complaint_or_issue"] < 1.0
            and logits["owner_ops_command"] < 1.0
        ):
            logits["out_of_scope_or_chitchat"] += 4.2

        # Very short/vague input boosts uncertainty (only when no active draft)
        if (
            not (draft_context and draft_context.get("has_active_draft"))
            and len(norm.split()) <= 2
            and not has_product
            and not has_inquiry
            and not has_chitchat
        ):
            logits["out_of_scope_or_chitchat"] += 1.2
            logits["new_order"] += 0.8

        probs = _softmax(logits)
        latency_ms = round(max(0.1, (time.perf_counter() - t0) * 1000.0), 2)
        return self._build_result_from_probs(
            text=text,
            probs=probs,
            latency_ms=latency_ms,
            backend="arabic_rule_router",
        )

    def _build_result_from_probs(
        self,
        text: str,
        probs: dict[str, float],
        latency_ms: float,
        backend: str,
    ) -> System1TriageResult:
        norm = normalize_arabic(text)
        raw_lower = text.lower()
        sorted_items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_intent: System1Intent = sorted_items[0][0]  # type: ignore[assignment]
        max_prob = float(sorted_items[0][1])

        conformal_cutoff = min(0.25, max(0.05, float(self.settings.laya_alpha) * 1.8))
        prediction_set = [
            intent for intent, p in sorted_items if p >= conformal_cutoff
        ]
        if not prediction_set:
            prediction_set = [top_intent]

        abstained = max_prob < 0.55 or len(norm.strip()) < 2

        allergy_triggers = detect_allergy_triggers(text)
        p_allergy = 0.92 if allergy_triggers else 0.02

        self_corr_hit = any(
            re.search(pat, norm) or re.search(pat, raw_lower)
            for pat in SELF_CORRECTION_PATTERNS
        )
        p_self_corr = 0.88 if self_corr_hit else 0.03

        esc_prob = max(
            probs.get("cancel_or_refund", 0.0),
            probs.get("complaint_or_issue", 0.0),
            0.75 if ("تعويض" in norm or "مدير" in norm or "صاحب المحل" in norm) else 0.05,
        )

        # Complexity estimate based on clauses, numbers, and multi-item indicators
        word_count = len(norm.split())
        complexity = min(
            1.0,
            round(
                0.15
                + (0.25 if word_count > 12 else 0.08 * min(word_count, 10) / 10.0)
                + (0.25 if self_corr_hit else 0.0)
                + (0.25 if allergy_triggers else 0.0),
                3,
            ),
        )

        return System1TriageResult(
            intent=top_intent,
            intent_probs=probs,
            prediction_set=prediction_set,
            abstained=abstained,
            p_allergy_or_dietary_risk=round(p_allergy, 3),
            p_requires_owner_escalation=round(esc_prob, 3),
            p_contains_self_correction=round(p_self_corr, 3),
            complexity_score=complexity,
            latency_ms=latency_ms,
            backend_used=backend,
            allergy_flag=len(allergy_triggers) > 0,
            allergy_triggers=allergy_triggers,
        )

    def classify(
        self, text: str, draft_context: dict[str, Any] | None = None
    ) -> System1TriageResult:
        """Run System 1 non-autoregressive triage with strict live-mode enforcement."""
        if self.settings.system1_backend in {"auto", "laya"}:
            res = self._classify_with_laya(text)
            if res is not None:
                return res
        if self.settings.system1_backend in {"auto", "openjev"}:
            res = self._classify_with_openjev(text, draft_context=draft_context)
            if res is not None:
                return res
        if (self.settings.strict_live_ai or not self.settings.local_fallback) and self.settings.system1_backend != "rule":
            raise RuntimeError(
                "System 1 live backend (Laya/OpenJev) failed or has no API key while STRICT_LIVE_AI=true / LOCAL_FALLBACK=false."
            )
        return self._classify_with_arabic_rules(text, draft_context=draft_context)
