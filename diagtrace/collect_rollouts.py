"""Collect verified on-policy VLM + text rollouts from a served LoRA model and export Halo Offline GRPO Parquet.

Sources (all strictly train-only; zero overlap with eval_dev / eval_test / test splits):
1. Visually augmented ID diagtrace diagrams (train_grpo seeds 50000+, ID topologies + TRAIN_THEMES only).
2. HuggingFaceM4/ChartQA train split (verifiable 5%-tolerance chart reading).
3. openai/gsm8k train split (verifiable exact numeric math, prevents pure-text regression).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diagtrace.dataset import _completion_message, build_split_items, muse_system_prompt  # noqa: E402
from diagtrace.generators import FAMILIES, DiagramItem  # noqa: E402
from diagtrace.grading import grade_prediction  # noqa: E402
from diagtrace.regress import _chartqa_match, _extract_gsm8k_num, _nums_equal  # noqa: E402


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _pil_to_data_uri(img: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_pil_to_png_bytes(img)).decode("ascii")


def augment_diagram_image(img: Image.Image, seed: int) -> Image.Image:
    """Apply deterministic training-only visual perturbations to ID diagrams (never touches OOD themes/topologies)."""
    rng = random.Random(seed)
    out = img.convert("RGB")
    mode = rng.choice(("scale_jpeg", "grayscale_contrast", "invert_dim", "tint_blur", "clean"))
    if mode == "clean":
        return out
    if mode == "scale_jpeg":
        scale = rng.uniform(0.72, 0.88)
        w, h = out.size
        small = out.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.BILINEAR)
        out = small.resize((w, h), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(55, 80))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if mode == "grayscale_contrast":
        out = ImageOps.grayscale(out).convert("RGB")
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.75, 1.45))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.82, 1.12))
        return out
    if mode == "invert_dim":
        out = ImageOps.invert(out)
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.80, 1.20))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.85, 1.10))
        return out
    # tint_blur: mild channel shift + slight downscale
    r, g, b = out.split()
    r = r.point(lambda p, f=rng.uniform(0.86, 1.04): min(255, int(p * f)))
    g = g.point(lambda p, f=rng.uniform(0.86, 1.04): min(255, int(p * f)))
    b = b.point(lambda p, f=rng.uniform(0.86, 1.04): min(255, int(p * f)))
    out = Image.merge("RGB", (r, g, b))
    w, h = out.size
    small = out.resize((int(w * 0.82), int(h * 0.82)), Image.Resampling.BILINEAR)
    return small.resize((w, h), Image.Resampling.BICUBIC)


def _post_json(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:  # noqa: S310
        return json.load(resp)


def _make_grpo_row(
    *,
    prompt_text: str,
    image: Image.Image | None,
    completions: list[dict],
    rewards: list[float],
    item_id: str,
    family: str,
    spec_hash: str,
    reasoning_effort: str,
) -> dict:
    user_content: list[dict] = []
    images_col: list[dict] = []
    if image is not None:
        user_content.append({"type": "image"})
        images_col.append({"bytes": _pil_to_png_bytes(image), "path": None})
    user_content.append({"type": "text", "text": prompt_text})
    return {
        "prompt": [
            {
                "role": "system",
                "content": [{"type": "text", "text": muse_system_prompt(reasoning_effort)}],
            },
            {
                "role": "user",
                "content": user_content,
            },
        ],
        "completions": [[_completion_message(entry)] for entry in completions],
        "rewards": [float(r) for r in rewards],
        "images": images_col,
        "item_id": item_id,
        "family": family,
        "spec_hash": spec_hash,
    }


def _score_diagtrace(text: str, reasoning: str, item: DiagramItem) -> tuple[float, bool]:
    grade_input = text if text.strip() else reasoning
    res = grade_prediction(grade_input, item.answer, item.family)
    if res.correct and res.formatted and text.strip():
        return 1.0, True
    if res.correct:
        return 0.85, True
    return 0.0, False


def _score_gsm8k(text: str, reasoning: str, gold: str) -> tuple[float, bool]:
    grade_input = text if text.strip() else reasoning
    pred = _extract_gsm8k_num(grade_input)
    ok = _nums_equal(pred, gold)
    if not ok:
        return 0.0, False
    has_fmt = "final answer:" in text.lower()
    return (1.0 if (has_fmt and text.strip()) else 0.85), True


def _score_chartqa(text: str, reasoning: str, golds: list[str]) -> tuple[float, bool]:
    grade_input = text if text.strip() else reasoning
    ok, _ = _chartqa_match(grade_input, golds)
    if not ok:
        return 0.0, False
    has_fmt = "final answer:" in text.lower()
    return (1.0 if (has_fmt and text.strip()) else 0.85), True


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect on-policy VLM + text rollouts for Halo Offline GRPO.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--count", type=int, default=1200, help="Number of ID diagtrace train_grpo prompts.")
    parser.add_argument("--augment-diagrams", action="store_true", help="Apply visual domain perturbations to ID diagrams.")
    parser.add_argument("--chartqa-n", type=int, default=400, help="Number of ChartQA train prompts.")
    parser.add_argument("--gsm8k-n", type=int, default=400, help="Number of GSM8K train prompts.")
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from datasets import Dataset, Sequence, load_dataset  # noqa: PLC0415
    from datasets import Image as HFImage  # noqa: PLC0415

    t0 = time.time()
    tasks: list[dict] = []

    # 1. Diagtrace ID train_grpo prompts (disjoint seeds 50000+; ID topology + TRAIN_THEMES only)
    if args.count > 0:
        items = build_split_items("train_grpo", count=args.count)
        for idx, item in enumerate(items):
            img = augment_diagram_image(item.image, seed=900_000 + idx) if args.augment_diagrams else item.image
            tasks.append(
                {
                    "kind": "diagtrace",
                    "family": item.family,
                    "item_id": item.item_id,
                    "spec_hash": item.spec_hash,
                    "prompt_text": item.prompt,
                    "image": img,
                    "item": item,
                    "seed": 700_000 + idx,
                }
            )

    # 2. ChartQA train split (skip the first 160 stride indices used in SFT replay by using offset +3)
    if args.chartqa_n > 0:
        cqa_ds = load_dataset("HuggingFaceM4/ChartQA", split="train")
        stride = max(1, len(cqa_ds) // args.chartqa_n)
        for i in range(args.chartqa_n):
            row = cqa_ds[(i * stride + 3) % len(cqa_ds)]
            img = row["image"].convert("RGB")
            img.thumbnail((672, 672))
            prompt_text = (
                f"{row['query']}\n"
                "Inspect the chart carefully and put the final answer on the last line as: Final answer: <value>"
            )
            golds = row["label"] if isinstance(row["label"], list) else [row["label"]]
            tasks.append(
                {
                    "kind": "chartqa",
                    "family": "chartqa_train",
                    "item_id": f"grpo_chartqa_{i:04d}",
                    "spec_hash": f"grpo_chartqa_{i:04d}",
                    "prompt_text": prompt_text,
                    "image": img,
                    "golds": [str(g) for g in golds],
                    "seed": 800_000 + i,
                }
            )

    # 3. GSM8K train split (offset +5 from SFT replay)
    if args.gsm8k_n > 0:
        gsm_ds = load_dataset("openai/gsm8k", "main", split="train")
        stride = max(1, len(gsm_ds) // args.gsm8k_n)
        for i in range(args.gsm8k_n):
            row = gsm_ds[(i * stride + 5) % len(gsm_ds)]
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            prompt_text = (
                f"{row['question']}\n"
                "Solve step by step briefly, then put the final numeric answer on the last line as: Final answer: <number>"
            )
            tasks.append(
                {
                    "kind": "gsm8k",
                    "family": "gsm8k_train",
                    "item_id": f"grpo_gsm8k_{i:04d}",
                    "spec_hash": f"grpo_gsm8k_{i:04d}",
                    "prompt_text": prompt_text,
                    "image": None,
                    "gold": gold,
                    "seed": 850_000 + i,
                }
            )

    def sample_task(task: dict) -> dict:
        user_content: list[dict] = []
        if task["image"] is not None:
            user_content.append({"type": "image_url", "image_url": {"url": _pil_to_data_uri(task["image"])}})
        user_content.append({"type": "text", "text": task["prompt_text"]})
        body: dict = {
            "model": args.served_model,
            "messages": [{"role": "user", "content": user_content}],
            "n": args.k,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": task["seed"],
        }
        if args.reasoning_effort:
            body["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
        resp = _post_json(f"{args.base_url.rstrip('/')}/chat/completions", body)
        completions: list[dict] = []
        rewards: list[float] = []
        correct_flags: list[bool] = []
        for choice in resp["choices"]:
            msg = choice["message"]
            text = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            if task["kind"] == "diagtrace":
                reward, is_ok = _score_diagtrace(text, reasoning, task["item"])
            elif task["kind"] == "chartqa":
                reward, is_ok = _score_chartqa(text, reasoning, task["golds"])
            else:
                reward, is_ok = _score_gsm8k(text, reasoning, task["gold"])
            completions.append({"reasoning": reasoning, "text": text})
            rewards.append(reward)
            correct_flags.append(is_ok)
        return {
            "task": task,
            "completions": completions,
            "rewards": rewards,
            "correct": correct_flags,
        }

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(sample_task, tasks))

    kept_rows: list[dict] = []
    all_fams = (*FAMILIES, "chartqa_train", "gsm8k_train")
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
                _make_grpo_row(
                    prompt_text=task["prompt_text"],
                    image=task["image"],
                    completions=rec["completions"],
                    rewards=rec["rewards"],
                    item_id=task["item_id"],
                    family=task["family"],
                    spec_hash=task["spec_hash"],
                    reasoning_effort=args.reasoning_effort,
                )
            )

    # Deterministic shuffle of kept groups so families interleave evenly during Offline GRPO
    random.Random(42).shuffle(kept_rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if kept_rows:
        ds = Dataset.from_list(kept_rows).cast_column("images", Sequence(HFImage()))
        ds.to_parquet(str(args.out))

    summary = {
        "served_model": args.served_model,
        "augment_diagrams": bool(args.augment_diagrams),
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
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
