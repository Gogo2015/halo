"""Deterministic answer extraction and exact-match scoring for diagtrace."""

from __future__ import annotations

from dataclasses import dataclass
import re

_FINAL_LINE_RE = re.compile(
    r"(?:final\s+answer|answer)\s*[:=]\s*`?\*{0,2}([^`\n\*]+?)\*{0,2}`?\s*\.?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_INT_RE = re.compile(r"-?\d+")
_BITS3_RE = re.compile(r"\b([01]{3})\b")
_STATE_RE = re.compile(r"\b(S[0-9]|IDLE|INIT|SYNC|EXEC|WAIT|DONE)\b", re.IGNORECASE)


def _normalize_candidate(raw: str, family: str) -> str | None:
    text = raw.strip().strip("`*_ .,:;()[]{}")
    if family in ("flowchart", "dag_path"):
        matches = _INT_RE.findall(text)
        return matches[-1] if matches else None
    if family == "circuit":
        compact = re.sub(r"[\s,_-]+", "", text)
        if re.fullmatch(r"[01]{3}", compact):
            return compact
        m = _BITS3_RE.findall(text)
        return m[-1] if m else None
    if family == "fsm":
        m = _STATE_RE.findall(text)
        return m[-1].upper() if m else None
    raise ValueError(f"Unknown family: {family!r}")


@dataclass(frozen=True)
class GradeResult:
    correct: bool
    extracted: str | None
    formatted: bool


def extract_answer_with_format(response: str, family: str) -> tuple[str | None, bool]:
    if not response or not response.strip():
        return None, False
    if "<|start|>assistant to=user<|message|>" in response:
        response = response.split("<|start|>assistant to=user<|message|>")[-1]
    response = response.replace("<|eot|>", "").replace("<|eom|>", "").strip()

    final_matches = _FINAL_LINE_RE.findall(response)
    for raw in reversed(final_matches):
        parsed = _normalize_candidate(raw, family)
        if parsed is not None:
            return parsed, True

    boxed_matches = _BOXED_RE.findall(response)
    for raw in reversed(boxed_matches):
        parsed = _normalize_candidate(raw, family)
        if parsed is not None:
            return parsed, False

    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    if lines:
        parsed = _normalize_candidate(lines[-1], family)
        if parsed is not None:
            return parsed, False
    return None, False


def extract_answer(response: str, family: str) -> str | None:
    pred, _ = extract_answer_with_format(response, family)
    return pred


def grade_prediction(response: str, expected: str, family: str) -> GradeResult:
    pred, formatted = extract_answer_with_format(response, family)
    if pred is None:
        return GradeResult(correct=False, extracted=None, formatted=formatted)
    return GradeResult(
        correct=pred.strip().upper() == expected.strip().upper(),
        extracted=pred,
        formatted=formatted,
    )


def grade_response(response: str, expected: str, family: str) -> tuple[bool, str | None]:
    res = grade_prediction(response, expected, family)
    return res.correct, res.extracted
