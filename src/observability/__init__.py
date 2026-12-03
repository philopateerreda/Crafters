"""Structured logging and OpenTelemetry observability for MicroCraft."""

from src.observability.tracing import configure_observability, get_tracer

__all__ = ["configure_observability", "get_tracer"]
