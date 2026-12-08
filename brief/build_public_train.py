"""Build a contamination-checked GSM8K training item list for sampling concise math solutions.

    python brief/build_public_train.py --out /mnt/halo/data/gsm8k_train_items.jsonl --n 600 --seed 4004

Draws strictly from ``openai/gsm8k`` ``main`` ``train`` split and verifies zero exact or normalized overlap with
all 1,319 ``test`` rows and with all fixed eval sets in ``brief/data/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def main() -> None:
    from datasets import load_dataset  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="JSONL file to write")
    ap.add_argument("--n", type=int, default=600, help="number of GSM8K train items to draw")
    ap.add_argument("--seed", type=int, default=4004)
    args = ap.parse_args()

    train_ds = load_dataset("openai/gsm8k", "main", split="train")
    test_ds = load_dataset("openai/gsm8k", "main", split="test")
    forbidden = {normalize(row["question"]) for row in test_ds}
    for p in (HERE / "data").glob("*.jsonl"):
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                forbidden.add(normalize(json.loads(line)["prompt"]))

    eligible = [i for i, row in enumerate(train_ds) if normalize(row["question"]) not in forbidden]
    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(eligible, min(args.n, len(eligible))))

    rows = []
    for idx in chosen:
        row = train_ds[idx]
        prompt = row["question"].strip()
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        rows.append(
            {
                "id": f"gsm8k_train-{idx}",
                "family": "gsm8k_train",
                "level": 1,
                "prompt": prompt,
                "answer": gold,
                "answer_type": "number",
                "hash": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(out), "n": len(rows), "excluded_vs_test": len(train_ds) - len(eligible)}))


if __name__ == "__main__":
    main()
