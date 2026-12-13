"""Application configuration loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Minimal runtime settings — single configured LLM, STT, Telegram, and SQLite."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    sqlite_db_path: str = Field(default="data/runtime/microcraft.db")
    invoice_output_dir: str = Field(default="data/runtime/invoices")
    menu_catalog_path: str = Field(default="data/menu_catalog.json")
    recipes_bom_path: str = Field(default="data/recipes_bom.json")
    delivery_zones_path: str = Field(default="data/delivery_zones.json")

    # Single explicit OpenAI-compatible override (optional; bypasses provider chain when all 3 set)
    llm_api_key: str = Field(default="")
    llm_base_url: str = Field(default="")
    llm_model: str = Field(default="")
    llm_timeout_sec: float = Field(default=60.0, ge=1.0)
    llm_primary_provider: str = Field(default="gemini")

    # Live provider chain (ordered by speed & Arabic tool-calling accuracy; zero offline fallbacks)
    gemini_api_key: str = Field(default="")
    gemini_base_url: str = Field(default="https://generativelanguage.googleapis.com/v1beta/openai")
    gemini_models: str = Field(default="gemini-3.5-flash-lite,gemini-3-flash-preview")
    gemini_reasoning_effort: str = Field(default="low")

    groq_api_key: str = Field(default="")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1")
    groq_models: str = Field(
        default="qwen/qwen3.8-27b,openai/gpt-oss-120b,openai/gpt-oss-20b"
    )

    codiv_api_key: str = Field(default="")
    openjev_api_key: str = Field(default="")
    codiv_base_url: str = Field(default="https://api.codiv.ai/v1")
    codiv_model: str = Field(default="diffusiongemma-26b")

    sandbase_api_key: str = Field(default="")
    sandbase_base_url: str = Field(default="https://api.sandbase.ai/v1")
    sandbase_model: str = Field(default="deepseek/deepseek-v4.1-flash")

    coarena_api_key: str = Field(default="")
    coarena_base_url: str = Field(default="https://coarena.ai/api/v1")
    coarena_model: str = Field(default="deepseek-v4-1-flash-1017")

    openai_api_key: str = Field(default="")
    openai_model: str = Field(default="gpt-4o-mini")

    # Single STT provider (ElevenLabs Scribe v2; no fallback)
    elevenlabs_api_key: str = Field(default="")
    elevenlabs_scribe_model: str = Field(default="scribe_v2")

    # Telegram Bot API
    telegram_bot_token: str = Field(default="")
    telegram_mode: str = Field(default="polling")
    telegram_webhook_secret: str = Field(default="")
    telegram_webhook_url: str = Field(default="")
    telegram_api_base_url: str = Field(default="https://api.telegram.org")
    owner_telegram_chat_id: str = Field(default="")

    # Bakery settings
    bakery_name_ar: str = Field(default="مخبز وحلويات الجادور البيتي")
    bakery_name_en: str = Field(default="MicroCraft Artisan Bakery")
    timezone: str = Field(default="Asia/Amman")
    max_oven_units_per_slot: int = Field(default=6, ge=1)
    max_tool_rounds: int = Field(default=5, ge=1)

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def sqlite_db_file(self) -> Path:
        return self.resolve_path(self.sqlite_db_path)

    @property
    def invoice_dir_path(self) -> Path:
        return self.resolve_path(self.invoice_output_dir)

    @property
    def resolved_llm_targets(self) -> list[tuple[str, str, str, str]]:
        """Return ordered live (provider, base_url, api_key, model) targets.

        If explicit LLM_BASE_URL + LLM_API_KEY + LLM_MODEL are set, returns only that target.
        Otherwise returns configured live providers prioritized by speed & Arabic accuracy:
        Gemini (3.x Flash) -> Groq (qwen3.8-27b -> gpt-oss-120b -> gpt-oss-20b) -> Codiv -> Sandbase.
        """
        if self.llm_api_key.strip() and self.llm_base_url.strip() and self.llm_model.strip():
            return [
                (
                    "custom",
                    self.llm_base_url.strip().rstrip("/"),
                    self.llm_api_key.strip(),
                    self.llm_model.strip(),
                )
            ]

        by_provider: dict[str, list[tuple[str, str, str, str]]] = {}

        gemini_key = self.gemini_api_key.strip().strip("<>")
        if gemini_key:
            gemini_base = self.gemini_base_url.strip().rstrip("/")
            by_provider["gemini"] = [
                ("gemini", gemini_base, gemini_key, m.strip())
                for m in self.gemini_models.split(",")
                if m.strip()
            ]

        groq_key = self.groq_api_key.strip().strip("<>")
        if groq_key:
            groq_base = self.groq_base_url.strip().rstrip("/")
            by_provider["groq"] = [
                ("groq", groq_base, groq_key, m.strip())
                for m in self.groq_models.split(",")
                if m.strip()
            ]

        codiv_key = (self.codiv_api_key or self.openjev_api_key).strip().strip("<>")
        if codiv_key and self.codiv_model.strip():
            by_provider["codiv"] = [
                ("codiv", self.codiv_base_url.strip().rstrip("/"), codiv_key, self.codiv_model.strip())
            ]

        sb_key = self.sandbase_api_key.strip().strip("<>")
        if sb_key and self.sandbase_model.strip():
            by_provider["sandbase"] = [
                ("sandbase", self.sandbase_base_url.strip().rstrip("/"), sb_key, self.sandbase_model.strip())
            ]

        coa_key = self.coarena_api_key.strip().strip("<>")
        if coa_key and self.coarena_model.strip():
            by_provider["coarena"] = [
                ("coarena", self.coarena_base_url.strip().rstrip("/"), coa_key, self.coarena_model.strip())
            ]

        oa_key = self.openai_api_key.strip().strip("<>")
        if oa_key and self.openai_model.strip():
            by_provider["openai"] = [
                ("openai", "https://api.openai.com/v1", oa_key, self.openai_model.strip())
            ]

        primary = self.llm_primary_provider.strip().lower()
        order = list(dict.fromkeys([primary, "gemini", "groq", "codiv", "sandbase"]))
        targets: list[tuple[str, str, str, str]] = []
        for prov in order:
            targets.extend(by_provider.get(prov, []))
        return targets

    @property
    def resolved_llm(self) -> tuple[str, str, str]:
        """Return primary (base_url, api_key, model) tuple (or empty strings if unconfigured)."""
        targets = self.resolved_llm_targets
        if not targets:
            return ("", "", "")
        _, base_url, api_key, model = targets[0]
        return (base_url, api_key, model)

    def ensure_runtime_dirs(self) -> None:
        self.sqlite_db_file.parent.mkdir(parents=True, exist_ok=True)
        self.invoice_dir_path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_runtime_dirs()
    return settings
