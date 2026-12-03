"""Real FastMCP tool servers for Sheets, Calendar, Arabic PDF Invoices, and WhatsApp."""

from src.mcp_servers.calendar_server import CalendarBackend, calendar_mcp
from src.mcp_servers.invoice_server import InvoiceBackend, invoice_mcp
from src.mcp_servers.sheets_server import SheetsBackend, sheets_mcp
from src.mcp_servers.whatsapp_server import WhatsAppBackend, whatsapp_mcp

__all__ = [
    "CalendarBackend",
    "InvoiceBackend",
    "SheetsBackend",
    "WhatsAppBackend",
    "calendar_mcp",
    "invoice_mcp",
    "sheets_mcp",
    "whatsapp_mcp",
]
