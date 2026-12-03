"""Tier 1 open-source System 1 triage, routing policy, and calibration."""

from src.system1.calibration import compute_brier_score, compute_ece, compute_macro_f1
from src.system1.policy import ALLERGY_REGEX, detect_allergy_triggers, evaluate_routing_policy
from src.system1.router import System1Router

__all__ = [
    "ALLERGY_REGEX",
    "System1Router",
    "compute_brier_score",
    "compute_ece",
    "compute_macro_f1",
    "detect_allergy_triggers",
    "evaluate_routing_policy",
]
