"""Arabic/Levantine normalization and deterministic menu & delivery zone matching."""

from __future__ import annotations

import json
import re
from pathlib import Path

from rapidfuzz import fuzz

from contracts.schemas import (
    DeliveryZone,
    ExtractedItem,
    MatchedOrderLine,
    MenuCatalogItem,
)

DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF]")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

COLLOQUIAL_REPLACEMENTS: list[tuple[str, str]] = [
    ("صواني", "صينيه"),
    ("فانيليا", "فانيلا"),
    ("بسبوسه", "هريسه"),
    ("ورق عنب", "ورق دوالي"),
    ("فطاير", "معجنات"),
    ("تورته", "كيكه"),
    ("عشرين نفر", "20 شخص"),
    ("عشر اشخاص", "10 اشخاص"),
    ("خمسطاعش نفر", "15 شخص"),
]

WHOLE_WORD_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\S)شوكو(?!\S)"), "شوكولاته"),
    (re.compile(r"(?<!\S)شوكولاته(?!\S)"), "شوكولاته"),
    (re.compile(r"(?<!\S)بكره(?!\S)"), "بكرا"),
]


def normalize_arabic(text: str) -> str:
    """Normalize Arabic/Levantine text for deterministic matching."""
    if not text:
        return ""
    cleaned = text.translate(ARABIC_DIGITS).strip().lower()
    cleaned = DIACRITICS_RE.sub("", cleaned)
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )
    cleaned = PUNCT_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    for pat, dst in WHOLE_WORD_REPLACEMENTS:
        cleaned = pat.sub(dst, cleaned)
    for src, dst in COLLOQUIAL_REPLACEMENTS:
        cleaned = cleaned.replace(src, dst)
    return re.sub(r"\s+", " ", cleaned).strip()


class MenuMatcher:
    """Deterministic catalog and delivery-zone matcher backed by authoritative JSON data."""

    def __init__(
        self,
        catalog_items: list[MenuCatalogItem],
        delivery_zones: list[DeliveryZone],
    ) -> None:
        self.catalog = catalog_items
        self.zones = delivery_zones
        self._catalog_by_id = {item.item_id: item for item in catalog_items}
        self._zones_by_id = {zone.zone_id: zone for zone in delivery_zones}

    @classmethod
    def from_files(
        cls,
        catalog_path: str | Path,
        zones_path: str | Path,
    ) -> MenuMatcher:
        """Load authoritative catalog and delivery zones from JSON files."""
        catalog_raw = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        zones_raw = json.loads(Path(zones_path).read_text(encoding="utf-8"))
        return cls(
            catalog_items=[MenuCatalogItem.model_validate(item) for item in catalog_raw],
            delivery_zones=[DeliveryZone.model_validate(zone) for zone in zones_raw],
        )

    def get_item(self, item_id: str) -> MenuCatalogItem | None:
        """Return catalog item by ID."""
        return self._catalog_by_id.get(item_id)

    def get_zone(self, zone_id: str) -> DeliveryZone | None:
        """Return delivery zone by ID."""
        return self._zones_by_id.get(zone_id)

    def match_item(self, extracted: ExtractedItem) -> MatchedOrderLine | None:
        """Match a single extracted item to an authoritative catalog entry."""
        query = normalize_arabic(extracted.raw_name)
        if not query:
            return None

        best_item: MenuCatalogItem | None = None
        best_score = -1.0

        for item in self.catalog:
            candidates = [item.name_ar, item.name_en, *item.aliases]
            item_best = 0.0
            for cand in candidates:
                cand_norm = normalize_arabic(cand)
                if not cand_norm:
                    continue
                if query == cand_norm:
                    score = 100.0
                elif (
                    min(len(query), len(cand_norm)) >= 3
                    and (query in cand_norm or cand_norm in query)
                ):
                    overlap = min(len(query), len(cand_norm)) / max(len(query), len(cand_norm))
                    score = 86.0 + (12.0 * overlap)
                else:
                    score = max(
                        float(fuzz.token_set_ratio(query, cand_norm)),
                        float(fuzz.WRatio(query, cand_norm)) * 0.92,
                    )
                if score > item_best:
                    item_best = score

            # Servings / size disambiguation bonus
            if extracted.servings is not None and item.is_custom_cake:
                if f"({extracted.servings}" in item.name_en or str(extracted.servings) in item.item_id:
                    item_best += 12.0
                elif extracted.servings >= 16 and "20" in item.item_id or extracted.servings <= 12 and "10" in item.item_id:
                    item_best += 8.0

            # Disambiguate gluten-free cake explicitly if requested (in query or allergy_exclusions)
            exclusions_norm = {normalize_arabic(a) for a in extracted.allergy_exclusions}
            wants_gf = (
                "جلوتين" in query
                or "قمح" in query
                or "gluten" in query
                or bool(exclusions_norm & {"gluten", "wheat", "جلوتين", "قمح"})
            )
            if wants_gf and "GF" in item.item_id:
                item_best += 15.0
            elif not wants_gf and "GF" in item.item_id:
                item_best -= 15.0

            # Disambiguate kunafa coarse vs fine
            if "ناعم" in query and "NAEMA" in item.item_id or "خشن" in query and "KHISHNA" in item.item_id:
                item_best += 12.0

            # Disambiguate maamoul fillings
            if "جوز" in query and "WALNUT" in item.item_id or "فستق" in query and "PIST" in item.item_id or "مشكل" in query and "MIX" in item.item_id or "تمر" in query and "DATE" in item.item_id:
                item_best += 12.0

            if item_best > best_score:
                best_score = item_best
                best_item = item

        if best_item is None or best_score < 58.0:
            return None

        qty = float(extracted.quantity)
        unit_price = float(best_item.price_jod)
        line_total = max(0.01, round(unit_price * qty, 2))
        return MatchedOrderLine(
            item_id=best_item.item_id,
            name_ar=best_item.name_ar,
            name_en=best_item.name_en,
            raw_query=extracted.raw_name,
            match_score=min(100.0, round(best_score, 2)),
            quantity=qty,
            unit=best_item.unit,
            unit_price_jod=unit_price,
            line_total_jod=line_total,
            is_custom_cake=best_item.is_custom_cake,
            servings=extracted.servings,
            custom_inscription=extracted.custom_inscription,
            allergy_exclusions=list(extracted.allergy_exclusions),
            contains_allergens=list(best_item.contains_allergens),
        )

    def match_items(self, items: list[ExtractedItem]) -> tuple[list[MatchedOrderLine], list[str]]:
        """Match a list of extracted items; returns (matched_lines, unmatched_raw_names)."""
        matched: list[MatchedOrderLine] = []
        unmatched: list[str] = []
        for item in items:
            m = self.match_item(item)
            if m is None:
                unmatched.append(item.raw_name)
            else:
                matched.append(m)
        return matched, unmatched

    def match_zone(self, raw_zone: str | None) -> DeliveryZone | None:
        """Match a delivery zone string in Arabic/English to an authoritative zone."""
        if not raw_zone:
            return None
        query = normalize_arabic(raw_zone)
        if not query:
            return None

        best_zone: DeliveryZone | None = None
        best_score = 0.0
        for zone in self.zones:
            candidates = [zone.name_ar, zone.name_en, *zone.aliases]
            for cand in candidates:
                cand_norm = normalize_arabic(cand)
                if not cand_norm:
                    continue
                if query == cand_norm:
                    score = 98.0
                elif (
                    min(len(query), len(cand_norm)) >= 3
                    and (cand_norm in query or query in cand_norm)
                ):
                    score = 90.0
                else:
                    score = float(fuzz.token_set_ratio(query, cand_norm))
                if score > best_score:
                    best_score = score
                    best_zone = zone
        if best_score < 65.0:
            return None
        return best_zone

    def search_menu_for_inquiry(self, query_text: str, top_k: int = 4) -> list[MenuCatalogItem]:
        """Return top matching catalog items for read-only customer price inquiries."""
        norm_q = normalize_arabic(query_text)
        scored: list[tuple[float, MenuCatalogItem]] = []
        for item in self.catalog:
            best = 0.0
            for cand in [item.name_ar, item.name_en, *item.aliases]:
                cand_norm = normalize_arabic(cand)
                if cand_norm and cand_norm in norm_q:
                    best = max(best, 95.0)
                else:
                    best = max(best, float(fuzz.partial_ratio(norm_q, cand_norm)))
            if best >= 62.0:
                scored.append((best, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def search_zones_for_inquiry(self, query_text: str) -> list[DeliveryZone]:
        """Return any delivery zones mentioned in an inquiry string."""
        norm_q = normalize_arabic(query_text)
        found: list[DeliveryZone] = []
        for zone in self.zones:
            if zone.zone_id == "PICKUP":
                continue
            for cand in [zone.name_ar, zone.name_en, *zone.aliases]:
                cand_norm = normalize_arabic(cand)
                if cand_norm and cand_norm in norm_q:
                    found.append(zone)
                    break
        return found
