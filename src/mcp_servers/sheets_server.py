"""FastMCP Server 1: Google Sheets API + SQLite mirror for Menu, Inventory, Orders & History."""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from contracts.mcp_contracts import (
    DeductInventoryRequest,
    DeductInventoryResponse,
    UpsertOrderRequest,
    UpsertOrderResponse,
)
from contracts.schemas import IngredientRequirement
from src.config import Settings, get_active_settings
from src.engine.inventory import InventoryEngine
from src.sqlite_utils import connect_sqlite, ensure_wal_mode

logger = logging.getLogger(__name__)


class SheetsBackend:
    """Real Google Sheets API client paired with local SQLite transactional mirror."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_path = settings.sqlite_db_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._json_cache: dict[str, tuple[tuple[int, int], Any]] = {}
        self._init_schema()
        self.seed_defaults_if_empty()

    def _read_json_cached(self, path: Path) -> Any:
        """Read a JSON artifact with mtime+size invalidation (immutable in steady state)."""
        st = path.stat()
        version = (st.st_mtime_ns, st.st_size)
        cached = self._json_cache.get(str(path))
        if cached is not None and cached[0] == version:
            return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        self._json_cache[str(path)] = (version, data)
        return data

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            ensure_wal_mode(conn)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS inventory_stock (
                    ingredient_id TEXT PRIMARY KEY,
                    name_ar TEXT NOT NULL,
                    name_en TEXT NOT NULL,
                    unit TEXT NOT NULL,
                    available_qty REAL NOT NULL,
                    reorder_threshold REAL NOT NULL,
                    unit_cost_jod REAL NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS orders_mirror (
                    order_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    customer_phone TEXT NOT NULL,
                    customer_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    delivery_mode TEXT NOT NULL,
                    delivery_zone TEXT,
                    delivery_address TEXT,
                    scheduled_slot_start TEXT,
                    scheduled_slot_end TEXT,
                    lines_json TEXT NOT NULL,
                    pricing_json TEXT NOT NULL,
                    allergy_flag INTEGER NOT NULL DEFAULT 0,
                    allergy_notes TEXT,
                    owner_notes TEXT,
                    invoice_path TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_orders_phone
                    ON orders_mirror(customer_phone, updated_at DESC);

                CREATE INDEX IF NOT EXISTS idx_orders_status
                    ON orders_mirror(status, updated_at DESC);

                CREATE TABLE IF NOT EXISTS procurement_lists (
                    procurement_id TEXT PRIMARY KEY,
                    target_date TEXT NOT NULL,
                    items_json TEXT NOT NULL,
                    estimated_cost_jod REAL NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS inventory_deductions (
                    order_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    deducted_at TEXT NOT NULL
                );
                """
            )

    def seed_defaults_if_empty(self) -> None:
        """Seed inventory stock from recipes_bom.json and demo historical order if empty."""
        now_iso = datetime.now(UTC).isoformat()
        bom_path = self.settings.resolve_path(self.settings.recipes_bom_path)
        if bom_path.exists():
            engine = InventoryEngine.from_file(bom_path)
            with contextlib.closing(self._connect()) as conn, conn:
                count = int(conn.execute("SELECT COUNT(*) FROM inventory_stock").fetchone()[0])
                if count == 0:
                    for ing_id, meta in engine.ingredients_meta.items():
                        conn.execute(
                            """
                            INSERT INTO inventory_stock (
                                ingredient_id, name_ar, name_en, unit,
                                available_qty, reorder_threshold, unit_cost_jod, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                ing_id,
                                meta["name_ar"],
                                meta["name_en"],
                                meta["unit"],
                                float(meta["initial_stock"]),
                                float(meta["reorder_threshold"]),
                                float(meta["unit_cost_jod"]),
                                now_iso,
                            ),
                        )
                # Seed a synthetic prior order for repeat-last-order scenarios (0790000001..0790000002)
                order_count = int(conn.execute("SELECT COUNT(*) FROM orders_mirror").fetchone()[0])
                if order_count == 0:
                    demo_lines = [
                        {
                            "item_id": "MAMOOL-WALNUT-KG",
                            "name_ar": "معمول بالجوز البلدي (كيلو)",
                            "name_en": "Walnut Maamoul Cookies (1 kg)",
                            "raw_query": "معمول بالجوز",
                            "match_score": 98.0,
                            "quantity": 1.0,
                            "unit": "kg",
                            "unit_price_jod": 14.0,
                            "line_total_jod": 14.0,
                            "is_custom_cake": False,
                            "servings": None,
                            "custom_inscription": None,
                            "allergy_exclusions": [],
                            "contains_allergens": ["gluten", "dairy", "tree_nuts", "walnut"],
                        },
                        {
                            "item_id": "KUNAFA-KHISHNA-TRAY",
                            "name_ar": "صينية كنافة خشنة بالجبنة النابلسية (كبيرة)",
                            "name_en": "Coarse Nabulsi Cheese Kunafa Tray (Large)",
                            "raw_query": "صينية كنافة",
                            "match_score": 97.0,
                            "quantity": 1.0,
                            "unit": "tray",
                            "unit_price_jod": 15.0,
                            "line_total_jod": 15.0,
                            "is_custom_cake": False,
                            "servings": None,
                            "custom_inscription": None,
                            "allergy_exclusions": [],
                            "contains_allergens": ["gluten", "dairy", "tree_nuts", "pistachio"],
                        },
                    ]
                    demo_pricing = {
                        "subtotal_jod": 29.0,
                        "delivery_fee_jod": 2.0,
                        "total_jod": 31.0,
                        "deposit_required_jod": 9.5,
                        "deposit_reason": "30% deposit required for orders >= 25 JOD (rounded to nearest 0.5 JOD)",
                        "remaining_on_delivery_jod": 21.5,
                        "discount_applied_jod": 0.0,
                    }
                    conn.execute(
                        """
                        INSERT INTO orders_mirror (
                            order_id, thread_id, customer_phone, customer_name, status,
                            delivery_mode, delivery_zone, delivery_address,
                            scheduled_slot_start, scheduled_slot_end,
                            lines_json, pricing_json, allergy_flag, allergy_notes,
                            owner_notes, invoice_path, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "ORD-HIST-001",
                            "seed-thread-001",
                            "0790000001",
                            "أم عمر",
                            "completed",
                            "delivery",
                            "طبربور",
                            "شارع طارق الرئيسي",
                            "2026-11-25T16:00:00+03:00",
                            "2026-11-25T18:00:00+03:00",
                            json.dumps(demo_lines, ensure_ascii=False),
                            json.dumps(demo_pricing, ensure_ascii=False),
                            0,
                            None,
                            "Seed historical completed order",
                            None,
                            "2026-11-25T15:00:00+03:00",
                        ),
                    )
                    # Also seed one active confirmed Thursday order for Owner Ops & Cancel flows
                    thurs_lines = [
                        {
                            "item_id": "CAKE-CHOC-20",
                            "name_ar": "كيكة شوكولاتة بلجيكية (20 شخص)",
                            "name_en": "Belgian Chocolate Cake (20 Servings)",
                            "raw_query": "كيكة شوكو",
                            "match_score": 99.0,
                            "quantity": 1.0,
                            "unit": "cake",
                            "unit_price_jod": 32.0,
                            "line_total_jod": 32.0,
                            "is_custom_cake": True,
                            "servings": 20,
                            "custom_inscription": "ألف مبروك التخرج",
                            "allergy_exclusions": [],
                            "contains_allergens": ["gluten", "dairy", "eggs", "soy"],
                        }
                    ]
                    thurs_pricing = {
                        "subtotal_jod": 32.0,
                        "delivery_fee_jod": 3.5,
                        "total_jod": 35.5,
                        "deposit_required_jod": 10.5,
                        "deposit_reason": "30% deposit required for custom cake & order >= 25 JOD",
                        "remaining_on_delivery_jod": 25.0,
                        "discount_applied_jod": 0.0,
                    }
                    conn.execute(
                        """
                        INSERT INTO orders_mirror (
                            order_id, thread_id, customer_phone, customer_name, status,
                            delivery_mode, delivery_zone, delivery_address,
                            scheduled_slot_start, scheduled_slot_end,
                            lines_json, pricing_json, allergy_flag, allergy_notes,
                            owner_notes, invoice_path, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "ORD-THURS-002",
                            "seed-thread-002",
                            "0790000002",
                            "سارة الحسن",
                            "confirmed",
                            "delivery",
                            "عبدون",
                            "قرب الدوار الرابع",
                            "2026-12-03T16:00:00+03:00",
                            "2026-12-03T18:00:00+03:00",
                            json.dumps(thurs_lines, ensure_ascii=False),
                            json.dumps(thurs_pricing, ensure_ascii=False),
                            0,
                            None,
                            "Seed confirmed Thursday order",
                            None,
                            now_iso,
                        ),
                    )
                conn.commit()

    def _get_gspread_spreadsheet(self) -> Any | None:
        sa_path = self.settings.google_service_account_json
        sheet_id = self.settings.google_sheets_spreadsheet_id
        if not sa_path or not sheet_id or not Path(sa_path).exists():
            return None
        try:
            import gspread

            gc = gspread.service_account(filename=sa_path)
            return gc.open_by_key(sheet_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Google Sheets client unavailable (%s); using SQLite mirror.", exc)
            return None

    def read_menu_catalog(self) -> list[dict[str, Any]]:
        """Read authoritative menu catalog."""
        path = self.settings.resolve_path(self.settings.menu_catalog_path)
        return list(self._read_json_cached(path))

    def read_delivery_zones(self) -> list[dict[str, Any]]:
        """Read authoritative delivery zones."""
        path = self.settings.resolve_path(self.settings.delivery_zones_path)
        return list(self._read_json_cached(path))

    def read_inventory_stock(self) -> dict[str, float]:
        """Read current inventory quantities from Google Sheets or local SQLite mirror."""
        ss = self._get_gspread_spreadsheet()
        if ss is not None:
            try:
                ws = ss.worksheet("Inventory")
                records = ws.get_all_records()
                if records:
                    return {
                        str(r["ingredient_id"]): float(r["available_qty"])
                        for r in records
                        if "ingredient_id" in r
                    }
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed reading Sheets Inventory tab (%s); using local mirror.", exc)

        with contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT ingredient_id, available_qty FROM inventory_stock"
            ).fetchall()
        return {str(r["ingredient_id"]): float(r["available_qty"]) for r in rows}

    def read_customer_last_order(self, customer_phone: str) -> dict[str, Any] | None:
        """Fetch customer's most recent order (for repeat-last-order or cancel/edit)."""
        with contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(
                """
                SELECT * FROM orders_mirror
                WHERE customer_phone = ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (customer_phone,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_order_dict(row)

    def list_orders(self, status: str | None = None) -> list[dict[str, Any]]:
        """List orders from SQLite mirror optionally filtered by status."""
        with contextlib.closing(self._connect()) as conn, conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM orders_mirror WHERE status = ? ORDER BY updated_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM orders_mirror ORDER BY updated_at DESC"
                ).fetchall()
        return [self._row_to_order_dict(r) for r in rows]

    @staticmethod
    def _row_to_order_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "order_id": row["order_id"],
            "thread_id": row["thread_id"],
            "customer_phone": row["customer_phone"],
            "customer_name": row["customer_name"],
            "status": row["status"],
            "delivery_mode": row["delivery_mode"],
            "delivery_zone": row["delivery_zone"],
            "delivery_address": row["delivery_address"],
            "scheduled_slot_start": row["scheduled_slot_start"],
            "scheduled_slot_end": row["scheduled_slot_end"],
            "lines": json.loads(row["lines_json"]),
            "pricing": json.loads(row["pricing_json"]),
            "allergy_flag": bool(row["allergy_flag"]),
            "allergy_notes": row["allergy_notes"],
            "owner_notes": row["owner_notes"],
            "invoice_path": row["invoice_path"],
            "updated_at": row["updated_at"],
        }

    def upsert_order(self, req: UpsertOrderRequest) -> UpsertOrderResponse:
        """Persist or update an order in Google Sheets (if configured) and SQLite mirror."""
        now_iso = datetime.now(UTC).isoformat()
        lines_json = json.dumps([line.model_dump() for line in req.lines], ensure_ascii=False)
        pricing_json = json.dumps(req.pricing.model_dump(), ensure_ascii=False)
        backend = "sqlite_local_mirror"

        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO orders_mirror (
                    order_id, thread_id, customer_phone, customer_name, status,
                    delivery_mode, delivery_zone, delivery_address,
                    scheduled_slot_start, scheduled_slot_end,
                    lines_json, pricing_json, allergy_flag, allergy_notes,
                    owner_notes, invoice_path, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(order_id) DO UPDATE SET
                    status=excluded.status,
                    delivery_mode=excluded.delivery_mode,
                    delivery_zone=excluded.delivery_zone,
                    delivery_address=excluded.delivery_address,
                    scheduled_slot_start=excluded.scheduled_slot_start,
                    scheduled_slot_end=excluded.scheduled_slot_end,
                    lines_json=excluded.lines_json,
                    pricing_json=excluded.pricing_json,
                    allergy_flag=excluded.allergy_flag,
                    allergy_notes=excluded.allergy_notes,
                    owner_notes=excluded.owner_notes,
                    invoice_path=excluded.invoice_path,
                    updated_at=excluded.updated_at
                """,
                (
                    req.order_id,
                    req.thread_id,
                    req.customer_phone,
                    req.customer_name,
                    req.status,
                    req.delivery_mode,
                    req.delivery_zone,
                    req.delivery_address,
                    req.scheduled_slot_start,
                    req.scheduled_slot_end,
                    lines_json,
                    pricing_json,
                    1 if req.allergy_flag else 0,
                    req.allergy_notes,
                    req.owner_notes,
                    req.invoice_path,
                    now_iso,
                ),
            )
            conn.commit()

        sheet_row_id = f"sqlite:{req.order_id}"
        ss = self._get_gspread_spreadsheet()
        if ss is not None:
            try:
                ws = ss.worksheet("Orders")
                row_values = [
                    req.order_id,
                    req.customer_name,
                    req.customer_phone,
                    req.status,
                    req.delivery_mode,
                    req.delivery_zone or "",
                    req.scheduled_slot_start or "",
                    req.pricing.total_jod,
                    req.pricing.deposit_required_jod,
                    ", ".join(f"{line.quantity}x {line.name_ar}" for line in req.lines),
                    req.owner_notes or "",
                    now_iso,
                ]
                ws.append_row(row_values, value_input_option="USER_ENTERED")
                backend = "google_sheets+sqlite"
                sheet_row_id = f"gsheet:{req.order_id}"
            except Exception as exc:  # noqa: BLE001
                logger.warning("Google Sheets append failed (%s); kept SQLite mirror.", exc)
        elif not self.settings.local_fallback:
            raise RuntimeError("Google Sheets credentials missing and LOCAL_FALLBACK=false")

        return UpsertOrderResponse(
            order_id=req.order_id,
            status=req.status,
            backend=backend,
            sheet_row_id=sheet_row_id,
            updated_at=now_iso,
        )

    def deduct_inventory_bom(self, req: DeductInventoryRequest) -> DeductInventoryResponse:
        """Deduct BOM ingredients from inventory stock after Owner approval.

        The stock update and the per-order idempotency marker commit in the SAME
        SQLite transaction, so a crash between the external write and the effects
        table can never double-deduct on replay.
        """
        now_iso = datetime.now(UTC).isoformat()
        low_alerts: list[str] = []
        deducted = 0

        with contextlib.closing(self._connect()) as conn, conn:
            prior = conn.execute(
                "SELECT payload_json FROM inventory_deductions WHERE order_id = ?",
                (req.order_id,),
            ).fetchone()
            if prior is not None:
                return DeductInventoryResponse.model_validate_json(str(prior["payload_json"]))

            for item in req.requirements:
                row = conn.execute(
                    "SELECT available_qty, reorder_threshold, name_ar FROM inventory_stock WHERE ingredient_id = ?",
                    (item.ingredient_id,),
                ).fetchone()
                if row is None:
                    continue
                new_qty = max(0.0, round(float(row["available_qty"]) - float(item.required_qty), 3))
                conn.execute(
                    "UPDATE inventory_stock SET available_qty = ?, updated_at = ? WHERE ingredient_id = ?",
                    (new_qty, now_iso, item.ingredient_id),
                )
                deducted += 1
                if new_qty <= float(row["reorder_threshold"]):
                    low_alerts.append(f"{row['name_ar']} ({new_qty} {item.unit})")

            response = DeductInventoryResponse(
                order_id=req.order_id,
                deducted_count=deducted,
                backend="sqlite_local_mirror",
                low_stock_alerts=low_alerts,
            )
            conn.execute(
                "INSERT INTO inventory_deductions (order_id, payload_json, deducted_at) VALUES (?, ?, ?)",
                (req.order_id, response.model_dump_json(), now_iso),
            )

        return response

    def record_procurement_list(
        self,
        procurement_id: str,
        target_date: str,
        items: list[IngredientRequirement],
        estimated_cost_jod: float,
    ) -> dict[str, Any]:
        """Persist an owner-approved procurement list."""
        now_iso = datetime.now(UTC).isoformat()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO procurement_lists (
                    procurement_id, target_date, items_json, estimated_cost_jod, status, created_at
                ) VALUES (?, ?, ?, ?, 'dispatched', ?)
                """,
                (
                    procurement_id,
                    target_date,
                    json.dumps([i.model_dump() for i in items], ensure_ascii=False),
                    estimated_cost_jod,
                    now_iso,
                ),
            )
            conn.commit()
        return {
            "procurement_id": procurement_id,
            "target_date": target_date,
            "item_count": len(items),
            "estimated_cost_jod": estimated_cost_jod,
            "status": "dispatched",
            "created_at": now_iso,
        }


sheets_mcp = FastMCP("microcraft-sheets-mcp")

_BACKEND_CACHE: dict[tuple[Any, ...], SheetsBackend] = {}
_CACHE_LOCK = threading.Lock()


def _backend() -> SheetsBackend:
    s = get_active_settings()
    key = (
        str(s.sqlite_db_path),
        str(s.menu_catalog_path),
        str(s.delivery_zones_path),
        str(s.recipes_bom_path),
        s.google_sheets_spreadsheet_id,
        s.google_service_account_json,
    )
    backend = _BACKEND_CACHE.get(key)
    if backend is None:
        with _CACHE_LOCK:
            backend = _BACKEND_CACHE.get(key)
            if backend is None:
                if len(_BACKEND_CACHE) > 32:
                    _BACKEND_CACHE.clear()
                backend = SheetsBackend(s)
                _BACKEND_CACHE[key] = backend
    return backend


@sheets_mcp.tool
def read_menu_catalog() -> list[dict[str, Any]]:
    """Read authoritative Jordanian bakery menu items and JOD prices."""
    return _backend().read_menu_catalog()


@sheets_mcp.tool
def read_delivery_zones() -> list[dict[str, Any]]:
    """Read authoritative Amman/Jordan delivery zones and fees."""
    return _backend().read_delivery_zones()


@sheets_mcp.tool
def read_inventory() -> dict[str, float]:
    """Read current ingredient inventory stock levels."""
    return _backend().read_inventory_stock()


@sheets_mcp.tool
def read_customer_last_order(customer_phone: str) -> dict[str, Any] | None:
    """Retrieve a customer's most recent order for repeat or escalation checks."""
    return _backend().read_customer_last_order(customer_phone)


@sheets_mcp.tool
def list_orders(status: str | None = None) -> list[dict[str, Any]]:
    """List bakery orders optionally filtered by status."""
    return _backend().list_orders(status=status)


@sheets_mcp.tool
def upsert_order(request: UpsertOrderRequest) -> UpsertOrderResponse:
    """Create or update an order record in Google Sheets and local SQLite mirror."""
    return _backend().upsert_order(request)


@sheets_mcp.tool
def deduct_inventory_bom(request: DeductInventoryRequest) -> DeductInventoryResponse:
    """Deduct Bill-of-Materials ingredient quantities after Owner confirmation."""
    return _backend().deduct_inventory_bom(request)


@sheets_mcp.tool
def record_procurement_list(
    procurement_id: str,
    target_date: str,
    items: list[IngredientRequirement],
    estimated_cost_jod: float,
) -> dict[str, Any]:
    """Persist an owner-approved procurement list."""
    return _backend().record_procurement_list(
        procurement_id=procurement_id,
        target_date=target_date,
        items=items,
        estimated_cost_jod=estimated_cost_jod,
    )


if __name__ == "__main__":
    sheets_mcp.run()
