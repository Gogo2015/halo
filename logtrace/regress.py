"""General-capability regression checks (GSM8K math + ARC-Challenge reasoning) via vLLM."""

from __future__ import annotations

import argparse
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


def _extract_gsm8k_num(text: str) -> str | None:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    m = re.search(r"(?:final\s+answer|answer|####)\s*[:=]?\s*\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", text, re.I)
    if m:
        return m.group(1).replace(",", "")
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "") if nums else None


def _nums_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= 1e-6
    except ValueError:
        return a.strip().lower() == b.strip().lower()


def _extract_arc_label(text: str, valid_labels: list[str]) -> str | None:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    m = re.search(r"(?:final\s+answer|answer)\s*[:=]\s*`?\*{0,2}([A-Ea-e1-5])\*{0,2}`?", text, re.I)
    if m:
        return m.group(1).upper()
    for tok in reversed(re.findall(r"\b([A-E1-5])\b", text.upper())):
        if tok in valid_labels:
            return tok
    return None


def _eval_gsm8k(args: argparse.Namespace) -> dict:
    if args.gsm8k_json and args.gsm8k_json.is_file():
        rows = json.loads(args.gsm8k_json.read_text(encoding="utf-8"))[: args.gsm8k_n]
    else:
        from datasets import load_dataset  # noqa: PLC0415

        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [ds[(i * len(ds)) // args.gsm8k_n] for i in range(args.gsm8k_n)]

    def ask(pair: tuple[int, dict]) -> bool:
        idx, row = pair
        prompt = (
            f"{row['question']}\n"
            "Solve step by step briefly, then put the final numeric answer on the last line as: Final answer: <number>"
        )
        body = {
            "model": args.served_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "temperature": 0.0,
            "seed": 1000 + idx,
        }
        resp = _post_json(f"{args.base_url.rstrip('/')}/chat/completions", body)
        msg = resp["choices"][0]["message"]
        text = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "")
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        return _nums_equal(_extract_gsm8k_num(text), gold)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        hits = list(pool.map(ask, enumerate(rows)))
    return {"n": len(hits), "accuracy": round(sum(hits) / max(len(hits), 1), 4)}


def _eval_arc(args: argparse.Namespace) -> dict:
    if args.arc_json and args.arc_json.is_file():
        rows = json.loads(args.arc_json.read_text(encoding="utf-8"))[: args.arc_n]
    else:
        from datasets import load_dataset  # noqa: PLC0415

        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        rows = [ds[(i * len(ds)) // args.arc_n] for i in range(args.arc_n)]

    def ask(pair: tuple[int, dict]) -> bool:
        idx, row = pair
        labels = [str(lbl).upper() for lbl in row["choices"]["label"]]
        opts = "\n".join(f"{lbl}. {t}" for lbl, t in zip(labels, row["choices"]["text"], strict=True))
        prompt = (
            f"{row['question']}\n\nChoices:\n{opts}\n\n"
            "Choose the single best option label and end with: Final answer: <LABEL>"
        )
        body = {
            "model": args.served_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "temperature": 0.0,
            "seed": 5000 + idx,
        }
        resp = _post_json(f"{args.base_url.rstrip('/')}/chat/completions", body)
        msg = resp["choices"][0]["message"]
        text = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "")
        pred = _extract_arc_label(text, labels)
        return pred == str(row["answerKey"]).strip().upper()

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        hits = list(pool.map(ask, enumerate(rows)))
    return {"n": len(hits), "accuracy": round(sum(hits) / max(len(hits), 1), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="General regression checks (GSM8K + ARC-Challenge) via vLLM.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--served-model", default="served")
    parser.add_argument("--gsm8k-n", type=int, default=120)
    parser.add_argument("--arc-n", type=int, default=160)
    parser.add_argument("--gsm8k-json", type=Path, default=None)
    parser.add_argument("--arc-json", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    result = {
        "served_model": args.served_model,
        "gsm8k": _eval_gsm8k(args) if args.gsm8k_n > 0 else None,
        "arc_challenge": _eval_arc(args) if args.arc_n > 0 else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
