"""Answer extraction, exact-match scoring and the budget metrics. Standard library only."""

from __future__ import annotations

import math
import re
import statistics

BUDGETS = (64, 128, 256, 512, 1024, 2048)
_ANSWER = re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE)
_NUMBER = re.compile(r"^-?\d[\d,]*(?:\.\d+)?")


def split_completion(
    ids: list[int], eos_ids: set[int], open_id: int | None, close_id: int | None
) -> tuple[list[int], list[int], bool]:
    """One generated row as ``(reasoning ids, visible ids, truncated)``. The row ends before its first end
    token, and is truncated when it has none. Reasoning runs through the first ``close_id``. A row that opens
    its reasoning with ``open_id`` and never closes it is all reasoning, so a draft answer inside an
    unfinished thought is never read as the reply."""
    end = next((k for k, t in enumerate(ids) if t in eos_ids), None)
    body = ids if end is None else ids[:end]
    if close_id in body:
        cut = body.index(close_id) + 1
    elif body and body[0] == open_id:
        cut = len(body)
    else:
        cut = 0
    return body[:cut], body[cut:], end is None


def split_at_final_channel(
    ids: list[int], eos_ids: set[int], final_header: list[int]
) -> tuple[list[int], list[int], bool]:
    """One generated harmony row (gpt-oss) as ``(reasoning ids, visible ids, truncated)``. The row ends before
    its first end token, and is truncated when it has none. Everything through the last ``final_header``, the
    token sequence that opens the final channel, is reasoning: the analysis channel and the headers around it.
    A row with no such header never reached its answer and is all reasoning."""
    end = next((k for k, t in enumerate(ids) if t in eos_ids), None)
    body = ids if end is None else ids[:end]
    width = len(final_header)
    starts = [k for k in range(len(body) - width + 1) if body[k : k + width] == final_header]
    cut = starts[-1] + width if starts else len(body)
    return body[:cut], body[cut:], end is None


def extract_answer(text: str) -> str | None:
    """The value on the last ``Answer:`` line of the visible reply, or None when there is no such line or the
    last one holds no value (a reply cut right after ``Answer:``)."""
    found = _ANSWER.findall(text)
    lines = found[-1].strip().splitlines() if found else []
    if not lines:
        return None
    value = re.sub(r"\\[()\[\]]", "", lines[0])  # LaTeX math delimiters around the value, as gpt-oss writes them
    return value.strip().strip("*`'\"$ ").rstrip(".").strip("*`'\"$ ")


def is_correct(predicted: str | None, gold: str, answer_type: str) -> bool:
    if predicted is None:
        return False
    pred = predicted.strip()
    if answer_type == "int":
        match = _NUMBER.match(pred.replace("−", "-"))
        if not match:
            return False
        try:
            return float(match.group().replace(",", "")) == float(gold)
        except ValueError:
            return False
    if answer_type == "coord":
        return re.sub(r"[\s()]", "", pred.replace("−", "-")) == re.sub(r"[\s()]", "", gold)
    if answer_type == "time":
        match = re.match(r"^(\d{1,2}):(\d{2})\b", pred)
        return bool(match) and f"{int(match.group(1)):02d}:{match.group(2)}" == gold
    if answer_type == "date":
        return pred[:10] == gold
    # "str": a name, a weekday or a digit string in another base
    return re.sub(r"[^a-z0-9]", "", pred.lower()) == re.sub(r"[^a-z0-9]", "", gold.lower())


def budget_reward(
    correct: bool,
    completion_tokens: int,
    *,
    accuracy_floor: float = 0.0,
    discrete: bool = False,
) -> float:
    """What one reply adds to ``budget_avg_acc``, optionally shifted above ``accuracy_floor`` so wrong replies
    always sit far below slow-but-correct ones.

    At ``accuracy_floor=0.0, discrete=False`` (default): 1 for a correct reply of at most the smallest budget,
    down by one budget's share for each doubling of length, and 0 for a wrong one. With ``discrete=True``, uses
    exact budget steps so same-bucket length jitter produces zero advantage spread.
    """
    if not correct:
        return 0.0
    if discrete:
        base = sum(completion_tokens <= b for b in BUDGETS) / len(BUDGETS)
    else:
        doublings_left = math.log2(2 * BUDGETS[-1]) - math.log2(max(completion_tokens, 1))
        base = min(1.0, max(0.0, doublings_left / len(BUDGETS)))
    return accuracy_floor + (1.0 - accuracy_floor) * base


def summarize(records: list[dict]) -> dict:
    """Metrics over one pass. Each record has ``correct``, ``completion_tokens``, ``thinking_tokens``,
    ``truncated``, ``family`` and ``level``.

    ``acc_at[B]`` counts an item only if it is correct and its whole completion, reasoning included, took at
    most B tokens. ``budget_avg_acc`` is the mean of ``acc_at`` over BUDGETS, the headline number: it goes up
    when the model is right, and when it is right in fewer tokens.
    """
    n = len(records)
    if n == 0:
        raise ValueError("no records to summarize")

    def block(rows: list[dict]) -> dict:
        acc_at = {b: sum(r["correct"] and r["completion_tokens"] <= b for r in rows) / len(rows) for b in BUDGETS}
        return {
            "n": len(rows),
            "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "mean_completion_tokens": statistics.fmean(r["completion_tokens"] for r in rows),
            "median_completion_tokens": statistics.median(r["completion_tokens"] for r in rows),
            "mean_thinking_tokens": statistics.fmean(r["thinking_tokens"] for r in rows),
            "truncated": sum(r["truncated"] for r in rows) / len(rows),
            "no_answer_line": sum(r.get("predicted") is None for r in rows) / len(rows),
            "acc_at": acc_at,
            "budget_avg_acc": statistics.fmean(acc_at.values()),
        }

    out = block(records)
    out["by_family"] = {
        f: block([r for r in records if r["family"] == f]) for f in sorted({r["family"] for r in records})
    }
    out["by_level"] = {
        str(lv): block([r for r in records if r["level"] == lv]) for lv in sorted({r["level"] for r in records})
    }
    return out


def across_seeds(per_seed: dict[int, dict]) -> dict:
    """Mean and sample standard deviation of the top-level numbers over seeds."""
    keys = ["accuracy", "budget_avg_acc", "mean_completion_tokens", "mean_thinking_tokens", "truncated"]
    out = {}
    for key in keys:
        values = [s[key] for s in per_seed.values()]
        out[key] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "values": values,
        }
    out["acc_at"] = {str(b): statistics.fmean(s["acc_at"][b] for s in per_seed.values()) for b in BUDGETS}
    return out
