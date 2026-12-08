"""General-capability regression checks (GSM8K text math + ChartQA real-world VLM chart reading)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _post_json(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:  # noqa: S310
        return json.load(resp)


def _strip_reasoning(text: str) -> str:
    if "<|start|>assistant to=user<|message|>" in text:
        text = text.split("<|start|>assistant to=user<|message|>")[-1]
    return text.replace("<|eot|>", "").replace("<|eom|>", "").strip()


def _extract_gsm8k_num(text: str) -> str | None:
    text = _strip_reasoning(text)
    m = re.search(r"(?:final\s+answer|answer|####)\s*[:=]?\s*\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", text, re.I)
    if m:
        return m.group(1).replace(",", "")
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "") if nums else None


def _nums_equal(a: str | None, b: str | None, rel_tol: float = 0.0) -> bool:
    if a is None or b is None:
        return False
    try:
        fa, fb = float(a), float(b)
    except ValueError:
        return a.strip().lower() == b.strip().lower()
    if rel_tol == 0.0:
        return abs(fa - fb) <= 1e-6
    return abs(fa - fb) <= max(1e-6, rel_tol * abs(fb))


def _chartqa_match(pred_text: str, golds: list[str]) -> tuple[bool, str | None]:
    text = _strip_reasoning(pred_text)
    m = re.search(r"(?:final\s+answer|answer)\s*[:=]\s*`?\*{0,2}([^`\n\*]+?)\*{0,2}`?\s*\.?\s*$", text, re.I | re.M)
    cand = (m.group(1) if m else (text.splitlines()[-1] if text.splitlines() else "")).strip().strip(" .,%$*")
    for gold in golds:
        g = str(gold).strip().strip(" .,%$*")
        if cand.lower() == g.lower():
            return True, cand
        # Standard ChartQA relaxed accuracy (5% numeric tolerance)
        pn = _NUM_RE.findall(cand.replace(",", ""))
        gn = _NUM_RE.findall(g.replace(",", ""))
        if pn and gn and _nums_equal(pn[-1], gn[-1], rel_tol=0.05):
            return True, cand
    return False, cand


def _eval_gsm8k(args: argparse.Namespace) -> dict:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [ds[(i * len(ds)) // args.gsm8k_n] for i in range(args.gsm8k_n)]

    def ask(pair):
        idx, row = pair
        prompt = (
            f"{row['question']}\n"
            f"Solve step by step briefly, then put the final numeric answer on the last line as: Final answer: <number>"
        )
        body: dict = {
            "model": args.served_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "temperature": 0.0,
            "seed": idx,
        }
        if args.reasoning_effort:
            body["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
        resp = _post_json(f"{args.base_url.rstrip('/')}/chat/completions", body)
        text = resp["choices"][0]["message"].get("content") or ""
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        pred = _extract_gsm8k_num(text)
        return {"gold": gold, "pred": pred, "correct": _nums_equal(pred, gold)}

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        recs = list(pool.map(ask, enumerate(rows)))
    acc = sum(r["correct"] for r in recs) / max(len(recs), 1)
    return {"n": len(recs), "accuracy": round(acc, 4)}


def _eval_chartqa(args: argparse.Namespace) -> dict:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("HuggingFaceM4/ChartQA", split="test")
    rows = [ds[(i * len(ds)) // args.chartqa_n] for i in range(args.chartqa_n)]

    def ask(pair):
        idx, row = pair
        img = row["image"].convert("RGB")
        # Resize very large charts safely so image token count stays modest
        img.thumbnail((896, 896))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        prompt = (
            f"{row['query']}\n"
            f"Answer concisely based on the chart, and put the final answer on the last line as: Final answer: <answer>"
        )
        body: dict = {
            "model": args.served_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": uri}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "seed": 10000 + idx,
        }
        if args.reasoning_effort:
            body["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
        resp = _post_json(f"{args.base_url.rstrip('/')}/chat/completions", body)
        text = resp["choices"][0]["message"].get("content") or ""
        golds = row["label"] if isinstance(row["label"], list) else [row["label"]]
        ok, pred = _chartqa_match(text, golds)
        return {"gold": golds, "pred": pred, "correct": ok}

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        recs = list(pool.map(ask, enumerate(rows)))
    acc = sum(r["correct"] for r in recs) / max(len(recs), 1)
    return {"n": len(recs), "accuracy": round(acc, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="General regression checks (GSM8K + ChartQA) via vLLM.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--served-model", default="served")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--gsm8k-n", type=int, default=120)
    parser.add_argument("--chartqa-n", type=int, default=160)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    result = {
        "served_model": args.served_model,
        "reasoning_effort": args.reasoning_effort,
        "gsm8k": _eval_gsm8k(args) if args.gsm8k_n > 0 else None,
        "chartqa": _eval_chartqa(args) if args.chartqa_n > 0 else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
