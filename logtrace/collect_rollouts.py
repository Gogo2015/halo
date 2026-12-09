"""Collect verified on-policy text rollouts from a served Nemotron LoRA adapter and export Halo Offline GRPO Parquet.

Sources (strictly train-only; zero overlap with eval_dev / eval_test / test splits):
1. ID-format LogTrace prompts (`train_grpo`, seeds 50000+; zero OOD syslog syntax leakage).
2. openai/gsm8k train split (verifiable exact numeric math, prevents math regression).
3. allenai/ai2_arc ARC-Challenge train split (verifiable multiple-choice reasoning).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logtrace.dataset import build_split_items  # noqa: E402
from logtrace.generators import FAMILIES, LogItem, generate_item  # noqa: E402
from logtrace.grading import grade_prediction  # noqa: E402
from logtrace.regress import _extract_arc_label, _extract_gsm8k_num, _nums_equal  # noqa: E402


def _post_json(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:  # noqa: S310
        return json.load(resp)


def _completion_message(entry: dict) -> dict:
    return {
        "role": "assistant",
        "reasoning_content": entry["reasoning"] or None,
        "content": entry["text"],
    }


def _score_logtrace(text: str, reasoning: str, item: LogItem) -> tuple[float, bool]:
    grade_in = text if text.strip() else reasoning
    res = grade_prediction(grade_in, item.answer, item.family)
    if res.correct and res.formatted and text.strip():
        return 1.0, True
    if res.correct:
        return 0.85, True
    return 0.0, False


def _score_gsm8k(text: str, reasoning: str, gold: str) -> tuple[float, bool]:
    grade_in = text if text.strip() else reasoning
    pred = _extract_gsm8k_num(grade_in)
    if not _nums_equal(pred, gold):
        return 0.0, False
    has_fmt = "final answer:" in text.lower()
    return (1.0 if (has_fmt and text.strip()) else 0.85), True


def _score_arc(text: str, reasoning: str, gold: str, valid_labels: list[str]) -> tuple[float, bool]:
    grade_in = text if text.strip() else reasoning
    pred = _extract_arc_label(grade_in, valid_labels)
    if pred != gold:
        return 0.0, False
    has_fmt = "final answer:" in text.lower()
    return (1.0 if (has_fmt and text.strip()) else 0.85), True


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect on-policy rollouts for LogTrace Halo Offline GRPO.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--count", type=int, default=1200, help="Number of ID logtrace train_grpo prompts.")
    parser.add_argument("--long-id", action="store_true", help="Generate longer-horizon ID (kv_structured) prompts (seeds 900000+).")
    parser.add_argument("--families", default="kv_tx,kv_tx,rbac_audit,flag_rollout", help="Family weights for --long-id sampling.")
    parser.add_argument("--gsm8k-n", type=int, default=0)
    parser.add_argument("--arc-n", type=int, default=0)
    parser.add_argument("--gsm8k-json", type=Path, default=None)
    parser.add_argument("--arc-json", type=Path, default=None)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    tasks: list[dict] = []

    if args.count > 0:
        if args.long_id:
            fams = [f.strip() for f in args.families.split(",") if f.strip()]
            seen_h: set[str] = set()
            seed_cur = 900_000
            items: list[LogItem] = []
            for idx in range(args.count):
                fam = fams[idx % len(fams)]
                while True:
                    it = generate_item(fam, seed_cur, ood=False, long_id=True)
                    seed_cur += 1
                    if it.spec_hash not in seen_h:
                        seen_h.add(it.spec_hash)
                        items.append(it)
                        break
        else:
            items = build_split_items("train_grpo", count=args.count)
        for idx, item in enumerate(items):
            tasks.append(
                {
                    "kind": "logtrace",
                    "family": item.family,
                    "item_id": item.item_id,
                    "spec_hash": item.spec_hash,
                    "prompt_text": item.prompt,
                    "item": item,
                    "seed": 700_000 + idx,
                }
            )

    if args.gsm8k_n > 0:
        if args.gsm8k_json and args.gsm8k_json.is_file():
            gsm_rows = json.loads(args.gsm8k_json.read_text(encoding="utf-8"))[: args.gsm8k_n]
        else:
            from datasets import load_dataset  # noqa: PLC0415

            gsm_ds = load_dataset("openai/gsm8k", "main", split="train")
            stride = max(1, len(gsm_ds) // args.gsm8k_n)
            gsm_rows = [gsm_ds[(i * stride + 5) % len(gsm_ds)] for i in range(args.gsm8k_n)]
        for i, row in enumerate(gsm_rows):
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            prompt = (
                f"{row['question']}\n"
                "Solve step by step briefly, then put the final numeric answer on the last line as: Final answer: <number>"
            )
            tasks.append(
                {
                    "kind": "gsm8k",
                    "family": "gsm8k_train",
                    "item_id": f"grpo_gsm8k_{i:04d}",
                    "spec_hash": f"grpo_gsm8k_{i:04d}",
                    "prompt_text": prompt,
                    "gold": gold,
                    "seed": 800_000 + i,
                }
            )

    if args.arc_n > 0:
        if args.arc_json and args.arc_json.is_file():
            arc_rows = json.loads(args.arc_json.read_text(encoding="utf-8"))[: args.arc_n]
        else:
            from datasets import load_dataset  # noqa: PLC0415

            arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
            stride = max(1, len(arc_ds) // args.arc_n)
            arc_rows = [arc_ds[(i * stride + 3) % len(arc_ds)] for i in range(args.arc_n)]
        for i, row in enumerate(arc_rows):
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True))
            prompt = (
                f"{row['question']}\n\nChoices:\n{opts}\n\n"
                "Choose the single best option label and end with: Final answer: <LABEL>"
            )
            tasks.append(
                {
                    "kind": "arc",
                    "family": "arc_train",
                    "item_id": f"grpo_arc_{i:04d}",
                    "spec_hash": f"grpo_arc_{i:04d}",
                    "prompt_text": prompt,
                    "gold": str(row["answerKey"]).strip().upper(),
                    "labels": [str(lbl).upper() for lbl in labels],
                    "seed": 850_000 + i,
                }
            )

    def sample_task(task: dict) -> dict:
        body = {
            "model": args.served_model,
            "messages": [{"role": "user", "content": task["prompt_text"]}],
            "n": args.k,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": task["seed"],
        }
        resp = _post_json(f"{args.base_url.rstrip('/')}/chat/completions", body)
        completions: list[dict] = []
        rewards: list[float] = []
        correct_flags: list[bool] = []
        for choice in resp["choices"]:
            msg = choice["message"]
            text = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            if task["kind"] == "logtrace":
                reward, ok = _score_logtrace(text, reasoning, task["item"])
            elif task["kind"] == "gsm8k":
                reward, ok = _score_gsm8k(text, reasoning, task["gold"])
            else:
                reward, ok = _score_arc(text, reasoning, task["gold"], task["labels"])
            completions.append({"reasoning": reasoning, "text": text})
            rewards.append(reward)
            correct_flags.append(ok)
        return {"task": task, "completions": completions, "rewards": rewards, "correct": correct_flags}

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(sample_task, tasks))

    kept_rows: list[dict] = []
    all_fams = (*FAMILIES, "gsm8k_train", "arc_train")
    stats = {fam: {"total": 0, "pass1": 0, "passk": 0, "kept": 0} for fam in all_fams}
    for rec in results:
        task = rec["task"]
        st = stats[task["family"]]
        st["total"] += 1
        st["pass1"] += int(rec["correct"][0])
        st["passk"] += int(any(rec["correct"]))
        if max(rec["rewards"]) > min(rec["rewards"]):
            st["kept"] += 1
            kept_rows.append(
                {
                    "prompt": [{"role": "user", "reasoning_content": None, "content": task["prompt_text"]}],
                    "completions": [[_completion_message(entry)] for entry in rec["completions"]],
                    "rewards": [float(r) for r in rec["rewards"]],
                    "item_id": task["item_id"],
                    "family": task["family"],
                    "spec_hash": task["spec_hash"],
                }
            )

    random.Random(42).shuffle(kept_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".jsonl":
        with args.out.open("w", encoding="utf-8") as fh:
            for row in kept_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    elif kept_rows:
        from datasets import Dataset  # noqa: PLC0415

        Dataset.from_list(kept_rows).to_parquet(str(args.out))

    summary = {
        "served_model": args.served_model,
        "prompts": len(tasks),
        "k": args.k,
        "kept_non_degenerate_groups": len(kept_rows),
        "kept_completions": len(kept_rows) * args.k,
        "elapsed_s": round(time.time() - t0, 1),
        "by_family": {
            fam: {
                "total": st["total"],
                "pass1": round(st["pass1"] / max(st["total"], 1), 4),
                "passk": round(st["passk"] / max(st["total"], 1), 4),
                "kept_groups": st["kept"],
            }
            for fam, st in stats.items()
            if st["total"] > 0
        },
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
