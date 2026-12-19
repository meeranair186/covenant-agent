"""Covenant extraction: regex baseline and tool-calling LLM agent."""

from __future__ import annotations

import logging

from covenant_monitor.config import get_settings
from covenant_monitor.models import Agreement, Covenant

log = logging.getLogger(__name__)


def extract_covenants(agreement: Agreement, method: str = "auto") -> list[Covenant]:
    """Extract covenants with ``rule``, ``llm`` or ``auto`` (LLM if a key is set)."""
    from covenant_monitor.extraction.agent import extract_with_llm
    from covenant_monitor.extraction.rule_extractor import extract_rule_based

    if method == "auto":
        method = "llm" if get_settings().llm_available else "rule"
    if method == "rule":
        return extract_rule_based(agreement)
    if method == "llm":
        return extract_with_llm(agreement).covenants
    raise ValueError(f"Unknown extraction method: {method}")
