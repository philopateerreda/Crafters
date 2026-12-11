"""Arabic/Levantine normalization and deterministic menu & delivery zone matching."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz

from contracts.schemas import (
    DeliveryZone,
    ExtractedItem,
    MatchedOrderLine,
    MenuCatalogItem,
)
from src.engine.money import quantize_jod, to_decimal

DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF]")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

COLLOQUIAL_REPLACEMENTS: list[tuple[str, str]] = [
    ("صواني", "صينيه"),
    ("فانيليا", "فانيلا"),
    ("بسبوسه", "هريسه"),
    ("محشي ورق عنب", "ورق دوالي"),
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


@lru_cache(maxsize=4096)
def normalize_arabic(text: str) -> str:
    """Normalize Arabic/Levantine text for deterministic matching (memoized pure function)."""
    if not text:
        return ""
    cleaned = text.translate(ARABIC_DIGITS).strip().lower()
    cleaned = DIACRITICS_RE.sub("", cleaned)
    cleaned = re.sub(r"([\u0600-\u06FF])\1{2,}", r"\1", cleaned)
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


AMBIGUOUS_CAKE_QUERIES: frozenset[str] = frozenset(
    {
        "كيك",
        "كيكه",
        "كيكات",
        "تورته",
        "cake",
        "cakes",
        "custom cake",
        "custom cakes",
        "birthday cake",
    }
)

AMBIGUOUS_SWEETS_QUERIES: frozenset[str] = frozenset(
    {
        "حلو",
        "حلويات",
        "حلويات عربيه",
        "شي حلو",
        "اشي حلو",
        "حاجه حلوه",
        "sweets",
        "sweet",
        "dessert",
        "desserts",
        "arabic sweets",
    }
)

AMBIGUOUS_FOOD_QUERIES: frozenset[str] = frozenset(
    {
        "مخبوزات",
        "اكل",
        "طبخ",
        "bakery",
        "food",
        "menu",
        "قائمه",
        "قائمه الطعام",
    }
)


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
        # Normalization is the expensive part of fuzzy matching; do it once per catalog.
        self._catalog_candidates: list[tuple[MenuCatalogItem, list[str]]] = [
            (
                item,
                [
                    norm
                    for cand in (item.name_ar, item.name_en, *item.aliases)
                    if (norm := normalize_arabic(cand))
                ],
            )
            for item in catalog_items
        ]
        self._zone_candidates: list[tuple[DeliveryZone, list[str]]] = [
            (
                zone,
                [
                    norm
                    for cand in (zone.name_ar, zone.name_en, *zone.aliases)
                    if (norm := normalize_arabic(cand))
                ],
            )
            for zone in delivery_zones
        ]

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

    def is_ambiguous_item_query(self, raw_name: str) -> list[MenuCatalogItem] | None:
        """Return candidate catalog options when `raw_name` is a generic category without SKU/flavor."""
        query = normalize_arabic(raw_name)
        for prefix in (
            "عاوز اشتري ",
            "عاوزه اشتري ",
            "بدي اشتري ",
            "اريد شراء ",
            "عاوز ",
            "عاوزه ",
            "عاوزها ",
            "اشتري ",
            "ابغي ",
            "ابغى ",
            "بدي ",
            "بدنا ",
            "اريد ",
            "اطلب ",
            "محتاج ",
            "محتاجه ",
            "لو سمحت ",
            "من فضلك ",
            "i would like to buy ",
            "i want to buy ",
            "i want ",
            "would like ",
            "to buy ",
            "buy ",
            "order ",
            "please ",
        ):
            p_norm = normalize_arabic(prefix)
            if query.startswith(f"{p_norm} "):
                query = query[len(p_norm) + 1 :].strip()
        if not query:
            return None
        if query in AMBIGUOUS_CAKE_QUERIES:
            cakes = [c for c in self.catalog if c.category == "custom_cakes"]
            preferred_ids = ["CAKE-CHOC-20", "CAKE-CHOC-10", "CAKE-VAN-20", "CAKE-REDV-20"]
            by_id = {c.item_id: c for c in cakes}
            ordered = [by_id[i] for i in preferred_ids if i in by_id]
            return ordered[:4] or cakes[:4]
        if query in AMBIGUOUS_SWEETS_QUERIES:
            preferred_ids = [
                "KUNAFA-KHISHNA-TRAY",
                "MAMOOL-DATE-KG",
                "BAKLAVA-PIST-KG",
                "CAKE-CHOC-20",
            ]
            ordered = [self._catalog_by_id[i] for i in preferred_ids if i in self._catalog_by_id]
            return ordered[:4] or self.catalog[:4]
        if query in AMBIGUOUS_FOOD_QUERIES:
            preferred_ids = [
                "CAKE-CHOC-20",
                "KUNAFA-KHISHNA-TRAY",
                "MAMOOL-DATE-KG",
                "MUSAKHAN-ROLLS-24",
            ]
            ordered = [self._catalog_by_id[i] for i in preferred_ids if i in self._catalog_by_id]
            return ordered[:4] or self.catalog[:4]
        return None

    def match_item(self, extracted: ExtractedItem) -> MatchedOrderLine | None:
        """Match a single extracted item to an authoritative catalog entry."""
        if self.is_ambiguous_item_query(extracted.raw_name) is not None:
            return None
        query = normalize_arabic(extracted.raw_name)
        if not query:
            return None

        best_item: MenuCatalogItem | None = None
        best_score = -1.0
        exclusions_norm = {normalize_arabic(a) for a in extracted.allergy_exclusions}
        wants_gf = (
            "جلوتين" in query
            or "قمح" in query
            or "gluten" in query
            or bool(exclusions_norm & {"gluten", "wheat", "جلوتين", "قمح"})
        )

        for item, candidates in self._catalog_candidates:
            item_best = 0.0
            for cand_norm in candidates:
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
        line_total = max(0.001, float(quantize_jod(to_decimal(unit_price) * to_decimal(qty))))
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
        for zone, candidates in self._zone_candidates:
            for cand_norm in candidates:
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

    @staticmethod
    def is_full_menu_request(query_text: str) -> bool:
        """True when the customer explicitly asks to see the complete/full menu."""
        norm_q = normalize_arabic(query_text)
        low_q = query_text.lower()
        markers = (
            "المنيو الكامل",
            "المنيو كامل",
            "منيو كامل",
            "القائمه الكامله",
            "القائمه كامله",
            "قائمه كامله",
            "كل القائمه",
            "كل الاصناف",
            "جميع الاصناف",
            "كل المنيو",
            "المنيو كله",
            "الاصناف كلها",
            "كل الاكلات",
            "كل الحلويات",
            "full menu",
            "all items",
            "entire menu",
            "complete menu",
            "whole menu",
        )
        return any(m in norm_q or m in low_q for m in markers)

    @classmethod
    def is_menu_browse_request(cls, query_text: str) -> bool:
        """True when the customer asks to browse the menu generally (full or overview)."""
        if cls.is_full_menu_request(query_text):
            return True
        norm_q = normalize_arabic(query_text)
        low_q = query_text.lower()
        browse_markers = (
            "اصناف ايه",
            "عندكم اصناف",
            "عندكو اصناف",
            "شو عندكم",
            "شو في عندكم",
            "عندكم ايه",
            "عندكو ايه",
            "المنيو",
            "القائمه",
            "قائمه الاسعار",
            "what do you have",
            "your menu",
            "show menu",
        )
        return any(m in norm_q or m in low_q for m in browse_markers) or low_q.strip() in {
            "menu",
            "catalog",
        }

    def search_menu_for_inquiry(self, query_text: str, top_k: int = 4) -> list[MenuCatalogItem]:
        """Return top matching catalog items for read-only customer price inquiries."""
        norm_q = normalize_arabic(query_text)

        if self.is_full_menu_request(query_text):
            return list(self.catalog)

        if self.is_menu_browse_request(query_text):
            # Diverse cross-category overview (up to 2 signature items per category)
            featured_ids = [
                "CAKE-CHOC-20",
                "CAKE-REDV-20",
                "CHEESE-SAN-SEB",
                "TIRA-TRAY",
                "KUNAFA-NAEMA-TRAY",
                "MAMOOL-DATE-KG",
                "CINNAMON-BOX-9",
                "COOKIES-CHOC-12",
                "FATAYER-MIX-30",
                "SFEEHA-MEAT-24",
                "DAWALI-POT-KG",
                "MANSAF-JAMEED-6",
            ]
            picked = [self._catalog_by_id[i] for i in featured_ids if i in self._catalog_by_id]
            if picked:
                return picked[: max(top_k, 12)]
            seen_per_cat: dict[str, int] = {}
            fallback: list[MenuCatalogItem] = []
            for item in self.catalog:
                cnt = seen_per_cat.get(item.category, 0)
                if cnt < 2:
                    seen_per_cat[item.category] = cnt + 1
                    fallback.append(item)
                if len(fallback) >= max(top_k, 12):
                    break
            return fallback

        amb = self.is_ambiguous_item_query(query_text)
        if amb is not None:
            return amb[:top_k]
        # Generic cake mention inside a longer phrase like "how much are your cakes?"
        if any(w in norm_q.split() for w in ("كيك", "كيكه", "كيكات", "cake", "cakes")) and not any(
            fl in norm_q
            for fl in (
                "شوكو",
                "شوكولاته",
                "فانيلا",
                "ريد فيلفت",
                "فستق",
                "لوتس",
                "تشيز",
                "سيباستيان",
                "جلوتين",
                "chocolate",
                "vanilla",
                "velvet",
                "pistachio",
                "lotus",
                "cheese",
                "gluten",
            )
        ):
            cakes = self.is_ambiguous_item_query("cake")
            if cakes:
                return cakes[:top_k]

        scored: list[tuple[float, MenuCatalogItem]] = []
        for item, candidates in self._catalog_candidates:
            best = 0.0
            for cand_norm in candidates:
                if cand_norm in norm_q:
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
        for zone, candidates in self._zone_candidates:
            if zone.zone_id == "PICKUP":
                continue
            for cand_norm in candidates:
                if cand_norm in norm_q:
                    found.append(zone)
                    break
        return found
