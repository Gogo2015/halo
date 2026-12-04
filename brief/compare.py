"""Compare two runs of the eval on the same items: paired differences with a bootstrap interval.

    python brief/compare.py <run_eval output dir A> <run_eval output dir B>

Each item's score is averaged over the seeds of its run, then A minus B is taken item by item. The interval
resamples the items, since the items, not the sampling seeds, are the larger source of noise.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brief.scoring import BUDGETS  # noqa: E402

RESAMPLES = 10_000


def item_scores(records: list[dict]) -> dict[str, dict[str, float]]:
    """Per item id: its budget-averaged score and its accuracy, each a mean over the records of that item."""
    budget, correct = {}, {}
    for r in records:
        budget.setdefault(r["id"], []).append(
            statistics.fmean(r["correct"] and r["completion_tokens"] <= b for b in BUDGETS))
        correct.setdefault(r["id"], []).append(r["correct"])
    return {i: {"budget_avg_acc": statistics.fmean(budget[i]), "accuracy": statistics.fmean(correct[i])}
            for i in budget}


def paired_difference(a: dict[str, dict], b: dict[str, dict], metric: str, seed: int = 0) -> dict:
    """Mean of A minus B over the shared items, with a 95% percentile interval over resampled items."""
    if set(a) != set(b):
        raise ValueError(f"the runs do not hold the same items: {len(set(a) ^ set(b))} differ")
    diffs = [a[i][metric] - b[i][metric] for i in sorted(a)]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(RESAMPLES))
    return {"difference": statistics.fmean(diffs), "low": means[int(0.025 * RESAMPLES)],
            "high": means[int(0.975 * RESAMPLES)], "items": len(diffs)}


def load(directory: str) -> list[dict]:
    files = sorted(Path(directory).glob("completions_seed*.jsonl"))
    if not files:
        raise SystemExit(f"no completions_seed*.jsonl in {directory}")
    return [json.loads(line) for f in files for line in f.open(encoding="utf-8")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    a, b = item_scores(load(args.a)), item_scores(load(args.b))
    print(json.dumps({metric: paired_difference(a, b, metric) for metric in ("budget_avg_acc", "accuracy")},
                     indent=1))


if __name__ == "__main__":
    main()
