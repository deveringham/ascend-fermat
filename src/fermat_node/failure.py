"""Failure hints from server logs (spec §9.4).

STUB: the pattern table is intentionally empty and must be written by the
maintainer from real node logs (spec §19 item 5). Until then every server
failure gets the generic hint "crash", which counts against the candidate.
"""

from __future__ import annotations

import re

# Hints that mean the node, not the candidate, is at fault.
INFRA_HINTS: frozenset[str] = frozenset()

# (hint, compiled regex); first match wins. To be filled in from captured logs.
PATTERNS: list[tuple[str, re.Pattern[str]]] = []


def classify(log_text: str) -> str:
    for hint, rx in PATTERNS:
        if rx.search(log_text):
            return hint
    return "crash"


def is_infra(hint: str | None) -> bool:
    return hint in INFRA_HINTS
