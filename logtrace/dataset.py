"""Deterministic split construction, disjointness verification, and Halo-native Parquet export for LogTrace."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

from logtrace.generators import FAMILIES, LogItem, generate_item

SPLIT_SPECS: dict[str, dict[str, int | float]] = {
    "train_sft": {"start_seed": 0, "count": 4000, "ood_frac": 0.0},
    "train_grpo": {"start_seed": 50_000, "count": 1200, "ood_frac": 0.0},
    "eval_dev": {"start_seed": 100_000, "count": 200, "ood_frac": 0.25},
    "eval_test": {"start_seed": 200_000, "count": 400, "ood_frac": 0.25},
    "eval_fast": {"start_seed": 200_000, "count": 48, "ood_frac": 0.25},
}


def split_trace(item: LogItem) -> tuple[str, str]:
    marker = "Final answer:"
    idx = item.trace.rfind(marker)
    reasoning = item.trace[:idx].strip() if idx != -1 else item.trace.strip()
    return reasoning, f"Final answer: {item.answer}"


def build_split_items(
    split: str,
    *,
    count: int | None = None,
    fresh_seed: int | None = None,
    ood_frac: float | None = None,
    families: tuple[str, ...] = FAMILIES,
) -> list[LogItem]:
    if split == "eval_fast" and fresh_seed is None and count is None:
        full = build_split_items("eval_test", families=families)
        n = 48
        return [full[(k * len(full)) // n] for k in range(n)]

    if fresh_seed is not None:
        base_seed = fresh_seed
        total = count or 200
        frac = 0.25 if ood_frac is None else ood_frac
    else:
        spec = SPLIT_SPECS[split]
        base_seed = int(spec["start_seed"])
        total = int(spec["count"]) if count is None else count
        frac = float(spec["ood_frac"]) if ood_frac is None else ood_frac

    n_fams = len(families)
    per_fam_base = total // n_fams
    remainder = total % n_fams
    items: list[LogItem] = []
    seen_hashes: set[str] = set()
    seed_cursor = base_seed

    for fi, fam in enumerate(families):
        fam_total = per_fam_base + (1 if fi < remainder else 0)
        fam_ood = int(round(fam_total * frac))
        fam_id = fam_total - fam_ood
        for is_ood, target in ((False, fam_id), (True, fam_ood)):
            built = 0
            while built < target:
                item = generate_item(fam, seed_cursor, ood=is_ood)
                seed_cursor += 1
                if item.spec_hash in seen_hashes:
                    continue
                seen_hashes.add(item.spec_hash)
                items.append(item)
                built += 1
    return items


def assert_disjoint_splits(splits: dict[str, Iterable[LogItem]]) -> dict[str, int]:
    seen_hashes: dict[str, str] = {}
    seen_ids: dict[str, str] = {}
    counts: dict[str, int] = {}
    for name, items in splits.items():
        n = 0
        for item in items:
            n += 1
            if item.spec_hash in seen_hashes:
                raise AssertionError(f"Duplicate spec_hash {item.spec_hash} in {name!r} and {seen_hashes[item.spec_hash]!r}")
            if item.item_id in seen_ids:
                raise AssertionError(f"Duplicate item_id {item.item_id} in {name!r} and {seen_ids[item.item_id]!r}")
            seen_hashes[item.spec_hash] = name
            seen_ids[item.item_id] = name
        counts[name] = n
    return counts


def to_sft_row(item: LogItem) -> dict:
    reasoning, final_answer = split_trace(item)
    return {
        "messages": [
            {"role": "user", "reasoning_content": None, "content": item.prompt},
            {"role": "assistant", "reasoning_content": reasoning, "content": final_answer},
        ],
        "item_id": item.item_id,
        "family": item.family,
        "ood": item.ood,
        "answer": item.answer,
        "spec_hash": item.spec_hash,
    }


def build_replay_sft_rows(*, gsm8k_n: int = 320, arc_n: int = 160) -> list[dict]:
    """General-capability replay rows from public TRAIN splits only (zero test overlap)."""
    from datasets import load_dataset  # noqa: PLC0415

    rows: list[dict] = []
    if gsm8k_n > 0:
        ds = load_dataset("openai/gsm8k", "main", split="train")
        for i in range(gsm8k_n):
            row = ds[(i * len(ds)) // gsm8k_n]
            parts = row["answer"].split("####")
            cot = parts[0].strip()
            ans = parts[-1].strip().replace(",", "")
            prompt = (
                f"{row['question']}\n"
                "Solve step by step briefly, then put the final numeric answer on the last line as: Final answer: <number>"
            )
            rows.append(
                {
                    "messages": [
                        {"role": "user", "reasoning_content": None, "content": prompt},
                        {"role": "assistant", "reasoning_content": cot, "content": f"Final answer: {ans}"},
                    ],
                    "item_id": f"replay_gsm8k_{i:04d}",
                    "family": "replay_gsm8k",
                    "ood": False,
                    "answer": ans,
                    "spec_hash": f"replay_gsm8k_{i:04d}",
                }
            )
    if arc_n > 0:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
        for i in range(arc_n):
            row = ds[(i * len(ds)) // arc_n]
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(labels, texts, strict=True))
            ans = str(row["answerKey"]).strip()
            prompt = (
                f"{row['question']}\n\nChoices:\n{opts}\n\n"
                "Choose the single best option label and end with: Final answer: <LABEL>"
            )
            rows.append(
                {
                    "messages": [
                        {"role": "user", "reasoning_content": None, "content": prompt},
                        {"role": "assistant", "reasoning_content": f"Evaluate each option carefully; option {ans} is correct.", "content": f"Final answer: {ans}"},
                    ],
                    "item_id": f"replay_arc_{i:04d}",
                    "family": "replay_arc",
                    "ood": False,
                    "answer": ans,
                    "spec_hash": f"replay_arc_{i:04d}",
                }
            )
    return rows


def export_all_splits(out_dir: Path, *, gsm8k_replay: int = 320, arc_replay: int = 160) -> dict:
    import random  # noqa: PLC0415

    from datasets import Dataset  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {name: build_split_items(name) for name in ("train_sft", "train_grpo", "eval_dev", "eval_test")}
    counts = assert_disjoint_splits(splits)

    sft_rows = [to_sft_row(it) for it in splits["train_sft"]]
    replay_rows = build_replay_sft_rows(gsm8k_n=gsm8k_replay, arc_n=arc_replay)
    all_sft = sft_rows + replay_rows
    random.Random(42).shuffle(all_sft)

    Dataset.from_list(all_sft).to_parquet(str(out_dir / "train_sft.parquet"))
    for eval_name in ("eval_dev", "eval_test"):
        erows = [
            {
                "item_id": it.item_id,
                "family": it.family,
                "ood": it.ood,
                "log_format": it.log_format,
                "prompt": it.prompt,
                "answer": it.answer,
                "trace": it.trace,
                "spec_hash": it.spec_hash,
            }
            for it in splits[eval_name]
        ]
        Dataset.from_list(erows).to_parquet(str(out_dir / f"{eval_name}.parquet"))

    manifest = {
        "counts": counts,
        "replay_rows": {"gsm8k": gsm8k_replay, "arc_challenge": arc_replay},
        "total_sft_rows": len(all_sft),
        "disjoint_verified": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Export fixed GSM8K (120) and ARC-Challenge (160) test slices as plain JSON for stdlib-only vLLM containers.
    from datasets import load_dataset  # noqa: PLC0415

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_rows = [{"question": gsm_ds[(i * len(gsm_ds)) // 120]["question"], "answer": gsm_ds[(i * len(gsm_ds)) // 120]["answer"]} for i in range(120)]
    (out_dir / "regress_gsm8k_120.json").write_text(json.dumps(gsm_rows, indent=2), encoding="utf-8")

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_rows = [
        {
            "question": arc_ds[(i * len(arc_ds)) // 160]["question"],
            "choices": arc_ds[(i * len(arc_ds)) // 160]["choices"],
            "answerKey": arc_ds[(i * len(arc_ds)) // 160]["answerKey"],
        }
        for i in range(160)
    ]
    (out_dir / "regress_arc_160.json").write_text(json.dumps(arc_rows, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and export LogTrace splits as Halo Parquet files.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gsm8k-replay", type=int, default=320)
    parser.add_argument("--arc-replay", type=int, default=160)
    args = parser.parse_args()
    print(json.dumps(export_all_splits(args.out_dir, gsm8k_replay=args.gsm8k_replay, arc_replay=args.arc_replay), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
