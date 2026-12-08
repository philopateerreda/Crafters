"""Deterministic oven capacity, lead-time validation, and nearest-slot scheduler."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from contracts.schemas import MatchedOrderLine, MenuCatalogItem, OvenSlotCheckResult
from src.engine.menu_matcher import ARABIC_DIGITS, normalize_arabic

WEEKDAY_MAP: dict[str, int] = {
    "الاثنين": 0,
    "الثلاثاء": 1,
    "الاربعاء": 2,
    "الخميس": 3,
    "الجمعه": 4,
    "السبت": 5,
    "الاحد": 6,
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

OPERATING_SLOT_HOURS = [8, 10, 12, 14, 16, 18]  # 2-hour windows: 08-10 .. 18-20


class OvenScheduler:
    """Pure-Python oven capacity & lead-time calculator in Asia/Amman timezone."""

    def __init__(
        self,
        timezone_name: str = "Asia/Amman",
        max_oven_units_per_slot: int = 6,
    ) -> None:
        self.tz = self._resolve_tz(timezone_name)
        self.max_oven_units = max_oven_units_per_slot

    @staticmethod
    def _resolve_tz(timezone_name: str) -> tzinfo:
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            return timezone(timedelta(hours=3), name="Asia/Amman")

    def current_time(self, reference_now: datetime | None = None) -> datetime:
        """Return timezone-aware current timestamp."""
        if reference_now is None:
            return datetime.now(self.tz)
        if reference_now.tzinfo is None:
            return reference_now.replace(tzinfo=self.tz)
        return reference_now.astimezone(self.tz)

    def parse_requested_window(
        self,
        date_raw: str | None,
        time_raw: str | None,
        reference_now: datetime | None = None,
    ) -> tuple[datetime, datetime]:
        """Parse Arabic/English date & time expressions into a 2-hour window."""
        now = self.current_time(reference_now)
        raw_date_digits = (date_raw or "").translate(ARABIC_DIGITS)
        raw_time_digits = (time_raw or "").translate(ARABIC_DIGITS)
        date_norm = normalize_arabic(date_raw or "")
        time_norm = normalize_arabic(time_raw or "")

        # Resolve relative lead-time expressions first ("بعد ساعة", "بعد ساعتين", "in 1 hour")
        combined_time = f"{date_norm} {time_norm}".strip()
        combined_raw_low = f"{raw_date_digits} {raw_time_digits}".lower()
        rel_hours: float | None = None
        rel_ar = re.search(
            r"(?:بعد|خلال)\s*(?:(ساعتين)|(ساعه)|(نص\s*ساعه|نصف\s*ساعه)|(\d+)\s*(?:ساعه|ساعات))",
            combined_time,
        )
        if rel_ar:
            if rel_ar.group(1):
                rel_hours = 2.0
            elif rel_ar.group(2):
                rel_hours = 1.0
            elif rel_ar.group(3):
                rel_hours = 0.5
            elif rel_ar.group(4):
                rel_hours = float(rel_ar.group(4))
        else:
            rel_en = re.search(r"\bin\s+(?:(an?|one)|(two)|(\d+(?:\.\d+)?))\s+hours?\b", combined_raw_low)
            if rel_en:
                if rel_en.group(1):
                    rel_hours = 1.0
                elif rel_en.group(2):
                    rel_hours = 2.0
                elif rel_en.group(3):
                    rel_hours = float(rel_en.group(3))

        if rel_hours is not None:
            slot_start = (now + timedelta(hours=rel_hours)).replace(second=0, microsecond=0)
            slot_end = slot_start + timedelta(hours=2)
            return slot_start, slot_end

        # Resolve target date (check ISO YYYY-MM-DD before punctuation stripping)
        target_date = (now + timedelta(days=1)).date()  # sensible bakery default: tomorrow
        iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", raw_date_digits)
        if iso_match:
            target_date = datetime.strptime(iso_match.group(1), "%Y-%m-%d").date()
        elif date_norm:
            if "اليوم" in date_norm or "today" in date_norm:
                target_date = now.date()
            elif "بعد بكرا" in date_norm or "بعد غد" in date_norm:
                target_date = (now + timedelta(days=2)).date()
            elif "بكرا" in date_norm or "غدا" in date_norm or "tomorrow" in date_norm:
                target_date = (now + timedelta(days=1)).date()
            else:
                for day_name, weekday_idx in WEEKDAY_MAP.items():
                    if day_name in date_norm:
                        days_ahead = (weekday_idx - now.weekday()) % 7
                        if days_ahead == 0:
                            days_ahead = 7
                        target_date = (now + timedelta(days=days_ahead)).date()
                        break

        # Resolve 2-hour window start hour (check HH:MM before punctuation stripping)
        slot_hour = 16  # Default: العصر 16:00-18:00
        is_explicit_am = any(
            m in combined_time or m in combined_raw_low
            for m in ("صباح", "الصبح", "morning", " am")
        ) or bool(re.search(r"\d\s*am\b", combined_raw_low))
        is_explicit_pm = any(
            m in combined_time or m in combined_raw_low
            for m in ("العصر", "عصر", "مسا", "المسا", "مساء", "بعد الظهر", " pm")
        ) or bool(re.search(r"\d\s*pm\b", combined_raw_low))

        hour_match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\b", raw_time_digits)
        if hour_match:
            parsed_hour = int(hour_match.group(1))
            parsed_min = int(hour_match.group(2) or 0)
            if (is_explicit_pm and 1 <= parsed_hour <= 11) or (not is_explicit_am and parsed_hour < 8):
                parsed_hour += 12
            parsed_decimal = parsed_hour + (parsed_min / 60.0)
            # Snap to nearest valid 2-hour operating slot start
            slot_hour = min(OPERATING_SLOT_HOURS, key=lambda h: abs(h - parsed_decimal))
        elif "الصبح" in combined_time or "صباح" in combined_time or "morning" in combined_time:
            slot_hour = 10
        elif "الظهر" in combined_time or "noon" in combined_time:
            slot_hour = 12
        elif "بعد الظهر" in combined_time:
            slot_hour = 14
        elif "العصر" in combined_time or "عصر" in combined_time or "afternoon" in combined_time:
            slot_hour = 16
        elif any(
            w in combined_time
            for w in ("المسا", "مساء", "مسا", "ليل", "evening")
        ):
            slot_hour = 18

        slot_start = datetime(
            target_date.year, target_date.month, target_date.day, slot_hour, 0, tzinfo=self.tz
        )
        slot_end = slot_start + timedelta(hours=2)
        return slot_start, slot_end

    def compute_requirements(
        self,
        lines: list[MatchedOrderLine],
        catalog_lookup: dict[str, MenuCatalogItem],
    ) -> tuple[int, float]:
        """Return (required_oven_units, min_lead_hours_required) for an order."""
        total_units = 0
        max_prep_hours = 4.0
        for line in lines:
            cat = catalog_lookup.get(line.item_id)
            if cat is not None:
                total_units += math.ceil(cat.oven_units * max(1.0, line.quantity))
                max_prep_hours = max(max_prep_hours, float(cat.prep_hours))
            else:
                total_units += max(1, math.ceil(line.quantity))
        return max(1, total_units), max_prep_hours

    def evaluate_slot(
        self,
        lines: list[MatchedOrderLine],
        catalog_lookup: dict[str, MenuCatalogItem],
        date_raw: str | None,
        time_raw: str | None,
        existing_bookings: list[dict[str, Any]],
        reference_now: datetime | None = None,
    ) -> OvenSlotCheckResult:
        """Evaluate requested slot against lead time and oven bookings; suggest alternatives if conflicted."""
        now = self.current_time(reference_now)
        slot_start, slot_end = self.parse_requested_window(
            date_raw=date_raw, time_raw=time_raw, reference_now=now
        )
        req_units, min_lead_hours = self.compute_requirements(lines, catalog_lookup)

        used_units = self._used_units_in_window(slot_start, existing_bookings)
        hours_until = (slot_start - now).total_seconds() / 3600.0
        lead_time_ok = hours_until >= min_lead_hours
        capacity_ok = (used_units + req_units) <= self.max_oven_units

        conflict_reasons: list[str] = []
        if not lead_time_ok:
            conflict_reasons.append(
                f"Insufficient lead time ({hours_until:.1f}h available < {min_lead_hours:.1f}h required)"
            )
        if not capacity_ok:
            conflict_reasons.append(
                f"Oven capacity exceeded ({used_units}+{req_units} > {self.max_oven_units} units)"
            )

        available = lead_time_ok and capacity_ok
        suggested: list[dict[str, Any]] = []
        if not available:
            suggested = self._find_nearest_available_slots(
                start_from=max(slot_start, now + timedelta(hours=min_lead_hours)),
                req_units=req_units,
                min_lead_hours=min_lead_hours,
                existing_bookings=existing_bookings,
                now=now,
                limit=3,
            )

        return OvenSlotCheckResult(
            requested_slot_start=slot_start.isoformat(),
            requested_slot_end=slot_end.isoformat(),
            available=available,
            required_oven_units=req_units,
            used_oven_units=used_units,
            max_oven_units=self.max_oven_units,
            lead_time_ok=lead_time_ok,
            min_lead_hours_required=min_lead_hours,
            conflict_reason="; ".join(conflict_reasons) if conflict_reasons else None,
            suggested_slots=suggested,
        )

    def _used_units_in_window(
        self,
        slot_start: datetime,
        existing_bookings: list[dict[str, Any]],
    ) -> int:
        slot_end = slot_start + timedelta(hours=2)
        used = 0
        for booking in existing_bookings:
            try:
                b_start = datetime.fromisoformat(str(booking["slot_start"]))
                b_end = datetime.fromisoformat(str(booking["slot_end"]))
                if b_start.tzinfo is None:
                    b_start = b_start.replace(tzinfo=self.tz)
                if b_end.tzinfo is None:
                    b_end = b_end.replace(tzinfo=self.tz)
            except (KeyError, ValueError, TypeError):
                continue
            if str(booking.get("status", "confirmed")) != "confirmed":
                continue
            if b_start < slot_end and b_end > slot_start:
                used += int(booking.get("required_oven_units") or 1)
        return used

    def _find_nearest_available_slots(
        self,
        start_from: datetime,
        req_units: int,
        min_lead_hours: float,
        existing_bookings: list[dict[str, Any]],
        now: datetime,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        import math

        suggestions: list[dict[str, Any]] = []
        base_date = start_from.date()
        requires_split_batches = req_units > self.max_oven_units
        for day_offset in range(0, 8):
            day = base_date + timedelta(days=day_offset)
            for hour in OPERATING_SLOT_HOURS:
                cand_start = datetime(day.year, day.month, day.day, hour, 0, tzinfo=self.tz)
                if (cand_start - now).total_seconds() / 3600.0 < min_lead_hours:
                    continue
                used = self._used_units_in_window(cand_start, existing_bookings)
                free_units = self.max_oven_units - used
                fits_single_slot = (used + req_units) <= self.max_oven_units
                fits_split_start = requires_split_batches and free_units >= 2
                if fits_single_slot or fits_split_start:
                    cand_end = cand_start + timedelta(hours=2)
                    suggestions.append(
                        {
                            "slot_start": cand_start.isoformat(),
                            "slot_end": cand_end.isoformat(),
                            "used_oven_units": used,
                            "free_oven_units": free_units,
                            "split_batches_needed": (
                                math.ceil(req_units / self.max_oven_units)
                                if requires_split_batches
                                else 1
                            ),
                        }
                    )
                    if len(suggestions) >= limit:
                        return suggestions
        return suggestions
