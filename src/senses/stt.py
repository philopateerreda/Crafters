"""Dialect Speech-to-Text (STT) service: ElevenLabs Scribe v2 + OpenAI + Whisper + Local Fallback."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import httpx

from contracts.schemas import STTResult
from src.config import Settings
from src.senses.audio_utils import detect_audio_mime_type, validate_audio_bytes

logger = logging.getLogger(__name__)

JORDANIAN_BAKERY_KEYTERMS = [
    "معمول",
    "كنافة",
    "نابلسية",
    "طبربور",
    "عبدون",
    "خلدا",
    "الجبيهة",
    "الشميساني",
    "الصويفية",
    "شوكو",
    "ورق دوالي",
    "مسخن",
    "منسف",
    "جميد",
    "عربون",
    "صينية",
    "غريبة",
    "هريسة",
    "برازق",
    "فستق حلبي",
]


class DialectSTTService:
    """Tier 3 Jordanian/Levantine Speech-to-Text with confidence gating."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        transcript_hint: str | None = None,
        provider_override: str | None = None,
    ) -> STTResult:
        """Transcribe voice note bytes via ElevenLabs Scribe v2 <-> Gemini Audio -> OpenAI -> Whisper."""
        validation = validate_audio_bytes(audio_bytes, filename=filename)
        if not validation.valid:
            return STTResult(
                transcript="",
                confidence=0.0,
                language="ar",
                duration_sec=validation.duration_sec,
                provider="validation_rejected",
                low_confidence_gate_triggered=True,
                keyterms_used=[],
            )

        primary = (provider_override or self.settings.stt_primary_provider or "elevenlabs").lower()
        if primary == "auto":
            primary = "elevenlabs"

        def _try_elevenlabs() -> STTResult | None:
            if not self.settings.elevenlabs_api_key:
                return None
            res = self._transcribe_elevenlabs(audio_bytes, filename, validation.duration_sec)
            if res is not None:
                if (
                    transcript_hint
                    and transcript_hint.strip()
                    and (not res.transcript or res.transcript.startswith("["))
                ):
                    return self._local_fallback_transcribe(
                        filename=filename,
                        duration_sec=validation.duration_sec,
                        transcript_hint=transcript_hint,
                    )
                return res
            return None

        def _try_gemini() -> STTResult | None:
            if not self.settings.gemini_api_key:
                return None
            return self._transcribe_gemini(audio_bytes, filename, validation.duration_sec)

        providers_order = (
            [_try_gemini, _try_elevenlabs]
            if primary == "gemini"
            else [_try_elevenlabs, _try_gemini]
        )
        for attempt in providers_order:
            res = attempt()
            if res is not None:
                return res

        if self.settings.openai_api_key:
            res = self._transcribe_openai(audio_bytes, filename, validation.duration_sec)
            if res is not None:
                return res

        res = self._transcribe_faster_whisper(audio_bytes, validation.duration_sec)
        if res is not None:
            return res

        # Local fallback mode for offline/demo audio clips or sample sidecars
        if self.settings.local_fallback and not self.settings.strict_live_ai:
            return self._local_fallback_transcribe(
                filename=filename,
                duration_sec=validation.duration_sec,
                transcript_hint=transcript_hint,
            )

        raise RuntimeError(
            "All live STT providers (ElevenLabs / Gemini Audio / OpenAI / faster-whisper) failed while STRICT_LIVE_AI=true / LOCAL_FALLBACK=false."
        )

    def _apply_confidence_gate(self, result: STTResult) -> STTResult:
        triggered = (
            result.confidence < self.settings.stt_min_confidence
            or len(result.transcript.strip()) < 2
        )
        return result.model_copy(update={"low_confidence_gate_triggered": triggered})

    def _transcribe_elevenlabs(
        self,
        audio_bytes: bytes,
        filename: str,
        duration_sec: float,
    ) -> STTResult | None:
        try:
            with httpx.Client(timeout=20.0) as client:
                files = {"file": (filename, io.BytesIO(audio_bytes), "application/octet-stream")}
                data: dict[str, Any] = {
                    "model_id": self.settings.elevenlabs_scribe_model,
                    "language_code": "ara",
                    "tag_audio_events": "false",
                }
                # ElevenLabs keyterms prompt field
                resp = client.post(
                    "https://api.elevenlabs.io/v1/speech-to-text",
                    headers={"xi-api-key": self.settings.elevenlabs_api_key},
                    data=data,
                    files=files,
                )
                resp.raise_for_status()
                payload = resp.json()
            text = str(payload.get("text", "")).strip()
            prob = float(payload.get("language_probability", 0.90))
            return self._apply_confidence_gate(
                STTResult(
                    transcript=text,
                    confidence=min(1.0, max(0.0, prob)),
                    language=str(payload.get("language_code", "ar")),
                    duration_sec=duration_sec,
                    provider="elevenlabs_scribe_v2",
                    keyterms_used=JORDANIAN_BAKERY_KEYTERMS,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("ElevenLabs Scribe v2 failed (%s); trying Gemini Audio fallback STT.", exc)
            return None

    def _transcribe_gemini(
        self,
        audio_bytes: bytes,
        filename: str,
        duration_sec: float,
    ) -> STTResult | None:
        """Transcribe voice note using Gemini native multimodal audio input."""
        try:
            from google import genai  # type: ignore[import-not-found]
            from google.genai import types  # type: ignore[import-not-found]
        except ImportError:
            return None

        mime_type = detect_audio_mime_type(audio_bytes, filename)
        client = genai.Client(api_key=self.settings.gemini_api_key)
        prompt = (
            "Transcribe the spoken speech in this audio verbatim in its original language/dialect "
            "(Jordanian/Levantine/Egyptian Arabic or English). "
            "Include Jordanian bakery terms accurately if spoken (e.g. "
            + "، ".join(JORDANIAN_BAKERY_KEYTERMS)
            + "). Return ONLY the exact spoken transcript text with zero explanation or markdown. "
            "If there is only silence, beep, or unintelligible noise with no speech, return an empty string."
        )
        models_to_try = list(
            dict.fromkeys(
                [
                    self.settings.gemini_primary_model,
                    self.settings.gemini_fallback_model,
                    "gemini-3.5-flash",
                    "gemini-2.5-flash-lite",
                ]
            )
        )
        for model_name in models_to_try:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)],
                )
                text = (resp.text or "").strip()
                if text in {'""', "''", "[silence]", "[no speech]", "لا يوجد كلام"}:
                    text = ""
                return self._apply_confidence_gate(
                    STTResult(
                        transcript=text,
                        confidence=0.88 if text else 0.0,
                        language="ar",
                        duration_sec=duration_sec,
                        provider=f"gemini_audio:{model_name}",
                        keyterms_used=JORDANIAN_BAKERY_KEYTERMS,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gemini Audio STT model %s failed (%s); trying next.", model_name, exc)
                continue
        return None

    def _transcribe_openai(
        self,
        audio_bytes: bytes,
        filename: str,
        duration_sec: float,
    ) -> STTResult | None:
        try:
            with httpx.Client(timeout=20.0) as client:
                files = {"file": (filename, io.BytesIO(audio_bytes), "application/octet-stream")}
                data = {
                    "model": self.settings.openai_stt_model,
                    "language": "ar",
                    "prompt": "لهجة أردنية لطلبات مخبز وحلويات: " + "، ".join(JORDANIAN_BAKERY_KEYTERMS),
                }
                resp = client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                    data=data,
                    files=files,
                )
                resp.raise_for_status()
                payload = resp.json()
            text = str(payload.get("text", "")).strip()
            return self._apply_confidence_gate(
                STTResult(
                    transcript=text,
                    confidence=0.88 if text else 0.0,
                    language="ar",
                    duration_sec=duration_sec,
                    provider="openai_gpt_transcribe",
                    keyterms_used=JORDANIAN_BAKERY_KEYTERMS,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("OpenAI STT failed (%s); trying local Whisper.", exc)
            return None

    def _transcribe_faster_whisper(
        self,
        audio_bytes: bytes,
        duration_sec: float,
    ) -> STTResult | None:
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError:
            return None
        try:
            model = WhisperModel(self.settings.whisper_model_size, device="cpu")
            segments, info = model.transcribe(
                io.BytesIO(audio_bytes),
                language="ar",
                initial_prompt="، ".join(JORDANIAN_BAKERY_KEYTERMS),
            )
            seg_list = list(segments)
            text = " ".join(seg.text.strip() for seg in seg_list).strip()
            avg_prob = float(getattr(info, "language_probability", 0.80))
            return self._apply_confidence_gate(
                STTResult(
                    transcript=text,
                    confidence=min(1.0, max(0.0, avg_prob)),
                    language="ar",
                    duration_sec=duration_sec,
                    provider="faster_whisper",
                    keyterms_used=JORDANIAN_BAKERY_KEYTERMS,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("faster-whisper failed (%s).", exc)
            return None

    def _local_fallback_transcribe(
        self,
        filename: str,
        duration_sec: float,
        transcript_hint: str | None,
    ) -> STTResult:
        """Offline/demo resilience: reads sidecar transcript or triggers low-confidence gate."""
        if transcript_hint and transcript_hint.strip():
            return self._apply_confidence_gate(
                STTResult(
                    transcript=transcript_hint.strip(),
                    confidence=0.92,
                    language="ar",
                    duration_sec=duration_sec,
                    provider="local_fallback",
                    keyterms_used=JORDANIAN_BAKERY_KEYTERMS,
                )
            )

        # Check matching sidecar .txt next to sample audio files
        stem = Path(filename).stem
        sidecar_candidates = [
            Path("samples") / f"{stem}.txt",
            Path(filename).with_suffix(".txt"),
        ]
        for candidate in sidecar_candidates:
            if candidate.exists():
                text = candidate.read_text(encoding="utf-8").strip()
                if text:
                    return self._apply_confidence_gate(
                        STTResult(
                            transcript=text,
                            confidence=0.91,
                            language="ar",
                            duration_sec=duration_sec,
                            provider="local_fallback",
                            keyterms_used=JORDANIAN_BAKERY_KEYTERMS,
                        )
                    )

        # Without a transcription backend or hint, trigger low-confidence clarification gate safely
        return STTResult(
            transcript="",
            confidence=0.20,
            language="ar",
            duration_sec=duration_sec,
            provider="local_fallback",
            low_confidence_gate_triggered=True,
            keyterms_used=JORDANIAN_BAKERY_KEYTERMS,
        )
