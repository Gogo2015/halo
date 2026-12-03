"""Write the fixed eval sets. Deterministic: the same command gives byte-identical files.

    python brief/build_sets.py            # writes brief/data/*.jsonl

    eval_dev.jsonl        eval families, for choosing settings. Never reported as the result.
    eval_test.jsonl       eval families, the headline set.
    infamily_test.jsonl   train families at unseen seeds, a secondary point.

Training problems come from ``make_items(TRAIN_FAMILIES, seed >= TRAIN_SEED_START, ..., exclude=all hashes here)``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brief.tasks import EVAL_FAMILIES, TRAIN_FAMILIES, make_items  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
DEV_SEED, TEST_SEED, INFAMILY_SEED, TRAIN_SEED_START = 1001, 2002, 3003, 4004


def build() -> dict[str, list[dict]]:
    dev = make_items(EVAL_FAMILIES, DEV_SEED, per_cell=6)
    test = make_items(EVAL_FAMILIES, TEST_SEED, per_cell=20, exclude={i["hash"] for i in dev})
    infamily = make_items(TRAIN_FAMILIES, INFAMILY_SEED, per_cell=10)
    return {"eval_dev": dev, "eval_test": test, "infamily_test": infamily}


def main() -> None:
    DATA.mkdir(exist_ok=True)
    for name, items in build().items():
        path = DATA / f"{name}.jsonl"
        # newline="\n": the same bytes on every OS
        path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8",
                        newline="\n")
        print(f"{path}: {len(items)} items")


if __name__ == "__main__":
    main()
