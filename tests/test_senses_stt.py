"""Tests for DialectSTTService including ElevenLabs -> Gemini Audio fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from contracts.schemas import STTResult
from src.config import Settings
from src.senses.audio_utils import generate_sample_wav
from src.senses.stt import DialectSTTService


def test_elevenlabs_failure_falls_back_to_gemini_audio(tmp_path: Path) -> None:
    wav_path = generate_sample_wav(tmp_path / "voice.wav", duration_sec=1.0)
    audio_bytes = wav_path.read_bytes()
    settings = Settings(
        _env_file=None,
        elevenlabs_api_key="dummy-el-key",
        gemini_api_key="dummy-gem-key",
        openai_api_key="",
        local_fallback=True,
        strict_live_ai=True,
    )
    stt = DialectSTTService(settings)

    fake_gemini_res = STTResult(
        transcript="بدي صينية كنافة بكرا العصر توصيل عبدون",
        confidence=0.88,
        language="ar",
        duration_sec=1.0,
        provider="gemini_audio:gemini-3.5-flash-lite",
    )

    with (
        patch.object(stt, "_transcribe_elevenlabs", return_value=None) as mock_el,
        patch.object(stt, "_transcribe_gemini", return_value=fake_gemini_res) as mock_gem,
    ):
        res = stt.transcribe_bytes(audio_bytes, filename="voice.wav")

    mock_el.assert_called_once()
    mock_gem.assert_called_once()
    assert res.provider == "gemini_audio:gemini-3.5-flash-lite"
    assert "كنافة" in res.transcript
    assert res.low_confidence_gate_triggered is False


def test_stt_provider_override_gemini_runs_first(tmp_path: Path) -> None:
    wav_path = generate_sample_wav(tmp_path / "voice2.wav", duration_sec=1.0)
    audio_bytes = wav_path.read_bytes()
    settings = Settings(
        _env_file=None,
        elevenlabs_api_key="dummy-el-key",
        gemini_api_key="dummy-gem-key",
        local_fallback=True,
        strict_live_ai=True,
    )
    stt = DialectSTTService(settings)
    fake_gemini_res = STTResult(
        transcript="قديش كيلو المعمول؟",
        confidence=0.88,
        language="ar",
        duration_sec=1.0,
        provider="gemini_audio:gemini-3.5-flash-lite",
    )
    with (
        patch.object(stt, "_transcribe_elevenlabs", return_value=None) as mock_el,
        patch.object(stt, "_transcribe_gemini", return_value=fake_gemini_res) as mock_gem,
    ):
        res = stt.transcribe_bytes(audio_bytes, filename="voice2.wav", provider_override="gemini")

    mock_gem.assert_called_once()
    mock_el.assert_not_called()
    assert res.provider == "gemini_audio:gemini-3.5-flash-lite"
