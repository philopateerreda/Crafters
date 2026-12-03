"""Senses layer: Dialect STT and audio validation utilities."""

from src.senses.audio_utils import AudioValidationResult, generate_sample_wav, validate_audio_bytes
from src.senses.stt import DialectSTTService

__all__ = [
    "AudioValidationResult",
    "DialectSTTService",
    "generate_sample_wav",
    "validate_audio_bytes",
]
