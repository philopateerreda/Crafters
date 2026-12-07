"""Audio validation, duration/silence checks, and synthetic WAV clip generation."""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path

from pydantic import BaseModel

SUPPORTED_AUDIO_EXTENSIONS = {".ogg", ".opus", ".wav", ".mp3", ".m4a", ".webm", ".amr"}


class AudioValidationResult(BaseModel):
    """Validation metadata for an uploaded or WhatsApp voice note."""

    valid: bool
    format_detected: str
    size_bytes: int
    duration_sec: float = 0.0
    is_silent: bool = False
    error: str | None = None


def validate_audio_bytes(data: bytes, filename: str = "voice.ogg") -> AudioValidationResult:
    """Validate audio container header, size, duration, and basic silence."""
    size_bytes = len(data)
    ext = Path(filename).suffix.lower()
    if size_bytes < 44:
        return AudioValidationResult(
            valid=False,
            format_detected=ext or "unknown",
            size_bytes=size_bytes,
            error="Audio payload too small or empty",
        )
    if size_bytes > 25 * 1024 * 1024:
        return AudioValidationResult(
            valid=False,
            format_detected=ext or "unknown",
            size_bytes=size_bytes,
            error="Audio payload exceeds 25 MB limit",
        )

    # Check container magic bytes
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 16000
                sampwidth = wf.getsampwidth()
                duration = round(frames / float(rate), 3)
                raw_pcm = wf.readframes(min(frames, rate * 5))
                is_silent = False
                if sampwidth == 2 and len(raw_pcm) >= 2:
                    sample_count = len(raw_pcm) // 2
                    samples = struct.unpack(f"<{sample_count}h", raw_pcm[: sample_count * 2])
                    rms = math.sqrt(sum(s * s for s in samples) / max(1, sample_count))
                    is_silent = rms < 3.0
                return AudioValidationResult(
                    valid=duration >= 0.15 and not is_silent,
                    format_detected="wav",
                    size_bytes=size_bytes,
                    duration_sec=duration,
                    is_silent=is_silent,
                    error="Audio recording appears silent" if is_silent else None,
                )
        except Exception as exc:  # noqa: BLE001
            return AudioValidationResult(
                valid=False,
                format_detected="wav",
                size_bytes=size_bytes,
                error=f"Malformed WAV header: {exc}",
            )

    if data[:4] == b"OggS":
        return AudioValidationResult(
            valid=True,
            format_detected="ogg_opus",
            size_bytes=size_bytes,
            duration_sec=max(1.0, round(size_bytes / 4000.0, 2)),
            is_silent=False,
        )

    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return AudioValidationResult(
            valid=True,
            format_detected="mp3",
            size_bytes=size_bytes,
            duration_sec=max(1.0, round(size_bytes / 8000.0, 2)),
            is_silent=False,
        )

    if ext in SUPPORTED_AUDIO_EXTENSIONS:
        return AudioValidationResult(
            valid=True,
            format_detected=ext.lstrip("."),
            size_bytes=size_bytes,
            duration_sec=max(1.0, round(size_bytes / 6000.0, 2)),
            is_silent=False,
        )

    return AudioValidationResult(
        valid=False,
        format_detected=ext or "unknown",
        size_bytes=size_bytes,
        error="Unsupported audio container format",
    )


def detect_audio_mime_type(audio_bytes: bytes, filename: str = "voice.wav") -> str:
    """Detect audio MIME type from container magic bytes or file extension."""
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return "audio/wav"
    if audio_bytes[:4] == b"OggS":
        return "audio/ogg"
    if audio_bytes[:5] == b"#!AMR":
        return "audio/amr"
    if audio_bytes[:3] == b"ID3" or (
        len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0
    ):
        return "audio/mp3"
    ext = Path(filename).suffix.lower()
    mime_map = {
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".opus": "audio/ogg",
        ".mp3": "audio/mp3",
        ".m4a": "audio/mp4",
        ".webm": "audio/webm",
        ".amr": "audio/amr",
    }
    return mime_map.get(ext, "audio/wav")


def generate_sample_wav(
    output_path: str | Path,
    duration_sec: float = 1.5,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
) -> Path:
    """Generate a non-silent PCM WAV sample file for testing & README demo."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(duration_sec * sample_rate)
    amplitude = 6000
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_frames):
            val = int(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return path
