"""Exact-match answer extraction and grading for LogTrace."""

from __future__ import annotations

import re
from dataclasses import dataclass

_FINAL_RE = re.compile(r"final\s+answer\s*[:=]\s*`?\*{0,2}([^`\n\*]+?)\*{0,2}`?\s*\.?\s*$", re.I | re.M)
_INT_RE = re.compile(r"-?\d+")


@dataclass(frozen=True)
class GradeResult:
    correct: bool
    formatted: bool
    extracted: str | None


def strip_think(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def normalize_answer(raw: str, family: str) -> str:
    s = raw.strip().strip("`*'\" .")
    if family == "kv_tx":
        if s.upper() in ("NULL", "NONE", "UNSET", "DELETED", "MISSING"):
            return "NULL"
        m = _INT_RE.search(s)
        return str(int(m.group(0))) if m else s.upper()
    if family == "rbac_audit":
        up = s.upper()
        if "DENY" in up or "DENIED" in up:
            return "DENY"
        if "ALLOW" in up or "ALLOWED" in up:
            return "ALLOW"
        return up
    if family == "incident_rca":
        # Format: service/event_id or just event_id/service normalized uppercase
        return re.sub(r"\s+", "", s).upper()
    if family == "flag_rollout":
        return re.sub(r"\s+", "_", s).upper()
    return s.upper()


def grade_prediction(text: str, gold: str, family: str) -> GradeResult:
    visible = strip_think(text)
    matches = list(_FINAL_RE.finditer(visible))
    if matches:
        raw_ans = matches[-1].group(1).strip()
        norm = normalize_answer(raw_ans, family)
        return GradeResult(correct=(norm == normalize_answer(gold, family)), formatted=True, extracted=norm)
    # Fallback: check last non-empty line
    lines = [ln.strip() for ln in visible.splitlines() if ln.strip()]
    if not lines:
        return GradeResult(correct=False, formatted=False, extracted=None)
    norm = normalize_answer(lines[-1], family)
    return GradeResult(correct=(norm == normalize_answer(gold, family)), formatted=False, extracted=norm)
