"""Application settings and environment configuration for MicroCraft."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")
    local_fallback: bool = Field(default=True)
    strict_live_ai: bool = Field(default=False)

    sqlite_db_path: str = Field(default="data/runtime/microcraft.db")
    checkpoint_db_path: str = Field(default="data/runtime/langgraph_checkpoints.db")
    invoice_output_dir: str = Field(default="data/runtime/invoices")

    menu_catalog_path: str = Field(default="data/menu_catalog.json")
    recipes_bom_path: str = Field(default="data/recipes_bom.json")
    delivery_zones_path: str = Field(default="data/delivery_zones.json")

    # Tier 1: System 1
    system1_backend: str = Field(default="auto")
    laya_model_id: str = Field(default="convaiinnovations/laya")
    laya_device: str = Field(default="cpu")
    laya_alpha: float = Field(default=0.10)
    openjev_api_url: str = Field(default="https://api.codiv.ai/v1/systemone")
    openjev_api_key: str = Field(default="")

    # Tier 3: STT
    stt_primary_provider: str = Field(default="elevenlabs")
    elevenlabs_api_key: str = Field(default="")
    elevenlabs_scribe_model: str = Field(default="scribe_v2")
    openai_api_key: str = Field(default="")
    openai_stt_model: str = Field(default="gpt-4o-transcribe")
    whisper_model_size: str = Field(default="base")
    stt_min_confidence: float = Field(default=0.55)

    # Tier 3: System 2 LLM & Agent Planner
    gemini_api_key: str = Field(default="")
    gemini_primary_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_fallback_model: str = Field(default="gemini-3.8-flash")
    gemini_planner_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_fallback_models: str = Field(default="gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash")
    openjev_model: str = Field(default="openjev-latest")

    # Primary LLM provider chain:
    # Sandbase (DeepSeek V4.1 Flash) -> Coarena (DeepSeek V4.1 Flash 1017)
    # -> Cloudflare Workers AI -> Gemini -> deterministic fallback.
    llm_primary_provider: str = Field(default="sandbase")
    sandbase_api_key: str = Field(default="")
    sandbase_model: str = Field(default="deepseek/deepseek-v4.1-flash")
    sandbase_fallback_models: str = Field(
        default="deepseek/deepseek-v4.1-flash:free,deepseek/deepseek-v4.1-flash-economy"
    )
    sandbase_base_url: str = Field(default="https://api.sandbase.ai/v1")
    sandbase_timeout_sec: float = Field(default=20.0, ge=1.0)

    coarena_api_key: str = Field(default="")
    coarena_model: str = Field(default="deepseek-v4-1-flash-1017")
    coarena_fallback_models: str = Field(default="")
    coarena_base_url: str = Field(default="https://coarena.ai/api/v1")
    coarena_timeout_sec: float = Field(default=20.0, ge=1.0)

    cloudflare_account_id: str = Field(default="")
    cloudflare_api_token: str = Field(default="")
    cloudflare_model: str = Field(default="@cf/openai/gpt-oss-120b")
    cloudflare_fallback_models: str = Field(
        default="@cf/meta/llama-3.3-70b-instruct-fp8-fast,@cf/mistralai/mistral-small-3.1-24b-instruct"
    )
    cloudflare_base_url: str = Field(default="https://api.cloudflare.com/client/v4")
    llm_timeout_sec: float = Field(default=10.0, ge=1.0)

    # Telegram Bot API (Primary Channel)
    telegram_bot_token: str = Field(default="")
    telegram_mode: str = Field(default="polling")
    telegram_webhook_secret: str = Field(default="")
    telegram_webhook_url: str = Field(default="")
    telegram_api_base_url: str = Field(default="https://api.telegram.org")
    owner_telegram_chat_id: str = Field(default="")
    approval_reminder_min: int = Field(default=10, ge=1)
    telegram_max_text_chars: int = Field(default=2000, ge=100)
    telegram_rate_limit_per_min: int = Field(default=20, ge=1)
    telegram_max_audio_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    telegram_max_audio_duration_sec: int = Field(default=180, ge=5)

    # Agent Budgets & Watchdog
    agent_max_steps: int = Field(default=10, ge=1)
    agent_max_replans: int = Field(default=2, ge=0)
    agent_max_wall_sec: float = Field(default=45.0, ge=1.0)
    agent_max_tokens: int = Field(default=24000, ge=500)
    agent_max_cost_usd: float = Field(default=0.05, ge=0.001)
    agent_plan_rate_limit_per_min: int = Field(default=15, ge=1)

    # Proactive Scheduler (C1)
    proactive_scheduler_enabled: bool = Field(default=True)
    proactive_digest_hour: int = Field(default=7, ge=0, le=23)
    proactive_digest_minute: int = Field(default=30, ge=0, le=59)
    proactive_followup_hours: float = Field(default=2.0, ge=0.05)
    proactive_tick_interval_sec: float = Field(default=60.0, ge=0.1)

    # Demo & Privacy
    demo_mode: bool = Field(default=False)
    demo_owner_code: str = Field(default="")
    pseudonym_salt: str = Field(default="")

    # WhatsApp Cloud API (Secondary Channel)
    whatsapp_api_version: str = Field(default="v21.0")
    whatsapp_phone_number_id: str = Field(default="")
    whatsapp_access_token: str = Field(default="")
    whatsapp_verify_token: str = Field(default="microcraft-verify-token-example")
    whatsapp_app_secret: str = Field(default="")
    owner_whatsapp_number: str = Field(default="0790000999")
    bakery_name_ar: str = Field(default="مخبز وحلويات الجادور البيتي")
    bakery_name_en: str = Field(default="MicroCraft Artisan Bakery")

    # Google Workspace
    google_service_account_json: str = Field(default="")
    google_sheets_spreadsheet_id: str = Field(default="")
    google_calendar_id: str = Field(default="primary")
    timezone: str = Field(default="Asia/Amman")
    max_oven_units_per_slot: int = Field(default=6)

    # Observability
    otel_service_name: str = Field(default="microcraft-agent")
    otel_exporter_otlp_endpoint: str = Field(default="")
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a relative configuration path against PROJECT_ROOT."""
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path

    @property
    def sqlite_db_file(self) -> Path:
        return self.resolve_path(self.sqlite_db_path)

    @property
    def checkpoint_db_file(self) -> Path:
        return self.resolve_path(self.checkpoint_db_path)

    @property
    def invoice_dir_path(self) -> Path:
        return self.resolve_path(self.invoice_output_dir)

    @property
    def sandbase_model_chain(self) -> list[str]:
        """Ordered deduplicated list of configured Sandbase models."""
        primary = (self.sandbase_model or "").strip()
        extras = [m.strip() for m in self.sandbase_fallback_models.split(",") if m.strip()]
        return list(dict.fromkeys([*([primary] if primary else []), *extras]))

    @property
    def coarena_model_chain(self) -> list[str]:
        """Ordered deduplicated list of configured Coarena models."""
        primary = (self.coarena_model or "").strip()
        extras = [m.strip() for m in self.coarena_fallback_models.split(",") if m.strip()]
        return list(dict.fromkeys([*([primary] if primary else []), *extras]))

    @property
    def cloudflare_model_chain(self) -> list[str]:
        """Ordered deduplicated list of configured Cloudflare Workers AI models."""
        primary = (self.cloudflare_model or "").strip()
        extras = [m.strip() for m in self.cloudflare_fallback_models.split(",") if m.strip()]
        return list(dict.fromkeys([*([primary] if primary else []), *extras]))

    @property
    def gemini_model_chain(self) -> list[str]:
        """Ordered deduplicated list of configured Gemini models + fallbacks."""
        extras = [m.strip() for m in self.gemini_fallback_models.split(",") if m.strip()]
        return list(
            dict.fromkeys([self.gemini_primary_model, self.gemini_fallback_model, *extras])
        )

    @property
    def gemini_planner_chain(self) -> list[str]:
        """Ordered deduplicated list of configured Gemini planner models + fallbacks."""
        extras = [m.strip() for m in self.gemini_fallback_models.split(",") if m.strip()]
        return list(
            dict.fromkeys([self.gemini_planner_model, self.gemini_primary_model, self.gemini_fallback_model, *extras])
        )

    def ensure_runtime_dirs(self) -> None:
        """Create parent directories for SQLite databases and generated invoices."""
        self.sqlite_db_file.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_db_file.parent.mkdir(parents=True, exist_ok=True)
        self.invoice_dir_path.mkdir(parents=True, exist_ok=True)


_ACTIVE_SETTINGS: Settings | None = None


def set_active_settings(settings: Settings | None) -> None:
    """Override active runtime settings (useful for isolated tests & multi-instance runners)."""
    global _ACTIVE_SETTINGS
    _ACTIVE_SETTINGS = settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    settings = Settings()
    settings.ensure_runtime_dirs()
    return settings


def get_active_settings() -> Settings:
    """Return active overridden settings if set, else default cached Settings."""
    if _ACTIVE_SETTINGS is not None:
        _ACTIVE_SETTINGS.ensure_runtime_dirs()
        return _ACTIVE_SETTINGS
    return get_settings()
