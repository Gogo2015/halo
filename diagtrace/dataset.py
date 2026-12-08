"""Deterministic split construction, disjointness verification, and Halo-native Parquet export for diagtrace."""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Iterable
from pathlib import Path

from diagtrace.generators import FAMILIES, DiagramItem, generate_item

# Disjoint seed ranges so training, GRPO sampling, dev, and test never share a seed (and spec_hash is asserted 0%).
SPLIT_SPECS: dict[str, dict[str, int | float]] = {
    "train_sft": {"start_seed": 0, "count": 4000, "ood_frac": 0.0},
    "train_grpo": {"start_seed": 50_000, "count": 1000, "ood_frac": 0.0},
    "eval_dev": {"start_seed": 100_000, "count": 200, "ood_frac": 0.25},
    "eval_test": {"start_seed": 200_000, "count": 400, "ood_frac": 0.25},
    "eval_fast": {"start_seed": 200_000, "count": 48, "ood_frac": 0.25},
}


def muse_system_prompt(reasoning_effort: str = "low") -> str:
    """Exact default Muse Glimmer system block at ``reasoning_effort``, ensuring byte-identical prompts across SFT,
    VLM Offline GRPO (where ``reasoning_effort_field`` is unsupported), vLLM, and HF eval."""
    return f"You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: {reasoning_effort}."


def split_trace(item: DiagramItem) -> tuple[str, str]:
    """Split a gold ``DiagramItem.trace`` into native ``to=self`` reasoning and ``to=user`` final answer."""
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
) -> list[DiagramItem]:
    """Generate a balanced, deterministic list of DiagramItems for ``split`` (or a fresh seed offset)."""
    if split == "eval_fast" and fresh_seed is None and count is None:
        # Evenly strided 48-item slice of eval_test (36 ID + 12 OOD, 12 per family) for fast reproduction.
        full = build_split_items("eval_test", families=families)
        n = 48
        return [full[(k * len(full)) // n] for k in range(n)]

    if fresh_seed is not None:
        base_seed = fresh_seed
        total = count or 200
        frac = 0.25 if ood_frac is None else ood_frac
    else:
        if split not in SPLIT_SPECS:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_SPECS)}")
        spec = SPLIT_SPECS[split]
        base_seed = int(spec["start_seed"])
        total = int(spec["count"]) if count is None else count
        frac = float(spec["ood_frac"]) if ood_frac is None else ood_frac

    n_fams = len(families)
    per_fam_base = total // n_fams
    remainder = total % n_fams
    items: list[DiagramItem] = []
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


def assert_disjoint_splits(splits: dict[str, Iterable[DiagramItem]]) -> dict[str, int]:
    """Verify zero spec_hash or item_id overlap across all provided splits."""
    seen_hashes: dict[str, str] = {}
    seen_ids: dict[str, str] = {}
    counts: dict[str, int] = {}
    for name, items in splits.items():
        n = 0
        for item in items:
            n += 1
            if item.spec_hash in seen_hashes:
                raise AssertionError(
                    f"Duplicate spec_hash {item.spec_hash} in split {name!r} and {seen_hashes[item.spec_hash]!r}"
                )
            if item.item_id in seen_ids:
                raise AssertionError(
                    f"Duplicate item_id {item.item_id} in split {name!r} and {seen_ids[item.item_id]!r}"
                )
            seen_hashes[item.spec_hash] = name
            seen_ids[item.item_id] = name
        counts[name] = n
    return counts


def _png_bytes(item: DiagramItem) -> bytes:
    buf = io.BytesIO()
    item.image.save(buf, format="PNG")
    return buf.getvalue()


def to_sft_row(item: DiagramItem, *, reasoning_effort: str = "low") -> dict:
    """One Halo raw-VLM SFT row using Muse Glimmer's native ``to=self`` (``reasoning_content``) and ``to=user`` channels."""
    reasoning, final_answer = split_trace(item)
    return {
        "messages": [
            {
                "role": "system",
                "reasoning_content": None,
                "content": [{"type": "text", "text": muse_system_prompt(reasoning_effort)}],
            },
            {
                "role": "user",
                "reasoning_content": None,
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": item.prompt},
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": reasoning,
                "content": [
                    {"type": "text", "text": final_answer},
                ],
            },
        ],
        "images": [{"bytes": _png_bytes(item), "path": None}],
        "item_id": item.item_id,
        "family": item.family,
        "ood": item.ood,
        "theme": item.theme,
        "answer": item.answer,
        "spec_hash": item.spec_hash,
    }


def _completion_message(entry: str | dict) -> dict:
    if isinstance(entry, dict):
        reasoning = (entry.get("reasoning") or "").strip() or None
        text = (entry.get("text") or "").strip()
    else:
        reasoning = None
        text = str(entry)
    return {
        "role": "assistant",
        "reasoning_content": reasoning,
        "content": [{"type": "text", "text": text}],
    }


def to_grpo_group_row(
    item: DiagramItem,
    completions: list[str | dict],
    rewards: list[float],
    *,
    reasoning_effort: str = "low",
) -> dict:
    """One Halo VLM Offline GRPO group row matching ``tests/common/offline_grpo_vlm.py`` and Muse Glimmer channels."""
    if len(completions) != len(rewards) or len(completions) < 2:
        raise ValueError("Offline GRPO group needs >=2 completions with matching rewards")
    return {
        "prompt": [
            {
                "role": "system",
                "content": [{"type": "text", "text": muse_system_prompt(reasoning_effort)}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": item.prompt},
                ],
            },
        ],
        "completions": [[_completion_message(entry)] for entry in completions],
        "rewards": [float(r) for r in rewards],
        "images": [{"bytes": _png_bytes(item), "path": None}],
        "item_id": item.item_id,
        "family": item.family,
        "spec_hash": item.spec_hash,
    }


def build_replay_sft_rows(
    *, gsm8k_n: int = 160, chartqa_n: int = 160, reasoning_effort: str = "low"
) -> list[dict]:
    """General-capability replay rows from public TRAIN splits only (zero test overlap) to prevent regression."""
    from datasets import load_dataset  # noqa: PLC0415

    sys_msg = {
        "role": "system",
        "reasoning_content": None,
        "content": [{"type": "text", "text": muse_system_prompt(reasoning_effort)}],
    }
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
                        sys_msg,
                        {"role": "user", "reasoning_content": None, "content": [{"type": "text", "text": prompt}]},
                        {
                            "role": "assistant",
                            "reasoning_content": cot,
                            "content": [{"type": "text", "text": f"Final answer: {ans}"}],
                        },
                    ],
                    "images": [],
                    "item_id": f"replay_gsm8k_{i:04d}",
                    "family": "replay_gsm8k",
                    "ood": False,
                    "theme": "text",
                    "answer": ans,
                    "spec_hash": f"replay_gsm8k_{i:04d}",
                }
            )

    if chartqa_n > 0:
        ds = load_dataset("HuggingFaceM4/ChartQA", split="train")
        for i in range(chartqa_n):
            row = ds[(i * len(ds)) // chartqa_n]
            img = row["image"].convert("RGB")
            img.thumbnail((896, 896))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            golds = row["label"] if isinstance(row["label"], list) else [row["label"]]
            ans = str(golds[0]).strip()
            prompt = (
                f"{row['query']}\n"
                "Answer concisely based on the chart, and put the final answer on the last line as: Final answer: <answer>"
            )
            rows.append(
                {
                    "messages": [
                        sys_msg,
                        {
                            "role": "user",
                            "reasoning_content": None,
                            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
                        },
                        {
                            "role": "assistant",
                            "reasoning_content": f"Read the chart carefully for: {row['query']}\nThe value shown is {ans}.",
                            "content": [{"type": "text", "text": f"Final answer: {ans}"}],
                        },
                    ],
                    "images": [{"bytes": buf.getvalue(), "path": None}],
                    "item_id": f"replay_chartqa_{i:04d}",
                    "family": "replay_chartqa",
                    "ood": False,
                    "theme": "chart",
                    "answer": ans,
                    "spec_hash": f"replay_chartqa_{i:04d}",
                }
            )

    return rows


def export_sft_parquet(
    items: list[DiagramItem],
    out_path: Path,
    *,
    extra_rows: list[dict] | None = None,
    reasoning_effort: str = "low",
    seed: int = 42,
) -> Path:
    import random  # noqa: PLC0415

    from datasets import Dataset, Sequence  # noqa: PLC0415
    from datasets import Image as HFImage  # noqa: PLC0415

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [to_sft_row(item, reasoning_effort=reasoning_effort) for item in items]
    if extra_rows:
        rows.extend(extra_rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    ds = Dataset.from_list(rows).cast_column("images", Sequence(HFImage()))
    ds.to_parquet(str(out_path))
    return out_path


def export_eval_parquet(items: list[DiagramItem], out_path: Path) -> Path:
    from datasets import Dataset  # noqa: PLC0415
    from datasets import Image as HFImage  # noqa: PLC0415

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "item_id": item.item_id,
            "family": item.family,
            "ood": item.ood,
            "theme": item.theme,
            "seed": item.seed,
            "prompt": item.prompt,
            "answer": item.answer,
            "trace": item.trace,
            "spec_hash": item.spec_hash,
            "image": {"bytes": _png_bytes(item), "path": None},
        }
        for item in items
    ]
    ds = Dataset.from_list(rows).cast_column("image", HFImage())
    ds.to_parquet(str(out_path))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic diagtrace Parquet splits.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=4000)
    parser.add_argument("--grpo-prompt-count", type=int, default=1000)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--replay-gsm8k", type=int, default=0)
    parser.add_argument("--replay-chartqa", type=int, default=0)
    args = parser.parse_args()

    sft_items = build_split_items("train_sft", count=args.train_count)
    grpo_items = build_split_items("train_grpo", count=args.grpo_prompt_count)
    dev_items = build_split_items("eval_dev")
    test_items = build_split_items("eval_test")

    counts = assert_disjoint_splits(
        {"train_sft": sft_items, "train_grpo": grpo_items, "eval_dev": dev_items, "eval_test": test_items}
    )
    replay_rows = build_replay_sft_rows(
        gsm8k_n=args.replay_gsm8k, chartqa_n=args.replay_chartqa, reasoning_effort=args.reasoning_effort
    )
    export_sft_parquet(
        sft_items,
        args.out_dir / "train_sft.parquet",
        extra_rows=replay_rows,
        reasoning_effort=args.reasoning_effort,
    )
    export_eval_parquet(grpo_items, args.out_dir / "train_grpo_prompts.parquet")
    export_eval_parquet(dev_items, args.out_dir / "eval_dev.parquet")
    export_eval_parquet(test_items, args.out_dir / "eval_test.parquet")

    summary = {
        "counts": counts,
        "replay_gsm8k": args.replay_gsm8k,
        "replay_chartqa": args.replay_chartqa,
        "reasoning_effort": args.reasoning_effort,
        "disjoint_spec_hashes": True,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
