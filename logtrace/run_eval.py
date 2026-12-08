"""Single-command evaluator for LogTrace on nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (base or LoRA)."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logtrace.dataset import build_split_items  # noqa: E402
from logtrace.generators import FAMILIES, LogItem  # noqa: E402
from logtrace.grading import grade_prediction  # noqa: E402

DEFAULT_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DEFAULT_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"


def _post_json(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:  # noqa: S310
        return json.load(resp)


class MockBackend:
    def generate(self, items: list[LogItem], seed: int, max_new_tokens: int) -> list[dict]:
        rng = random.Random(seed)
        return [
            {
                "text": f"Final answer: {it.answer if rng.random() < 0.7 else 'WRONG'}",
                "reasoning": "trace",
                "completion_tokens": 32,
            }
            for it in items
        ]


class ServedBackend:
    def __init__(self, args: argparse.Namespace):
        self.args = args

    def _ask_one(self, numbered: tuple[int, LogItem], seed: int, max_new_tokens: int) -> dict:
        idx, item = numbered
        body: dict = {
            "model": self.args.served_model,
            "messages": [{"role": "user", "content": item.prompt}],
            "max_tokens": max_new_tokens,
            "temperature": 0.0 if self.args.greedy else self.args.temperature,
            "top_p": 1.0 if self.args.greedy else self.args.top_p,
            "seed": seed * 1_000_000 + idx,
        }
        resp = _post_json(f"{self.args.base_url.rstrip('/')}/chat/completions", body)
        msg = resp["choices"][0]["message"]
        usage = resp.get("usage") or {}
        return {
            "text": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "completion_tokens": int(usage.get("completion_tokens") or 0),
        }

    def generate(self, items: list[LogItem], seed: int, max_new_tokens: int) -> list[dict]:
        with ThreadPoolExecutor(max_workers=self.args.concurrency) as pool:
            return list(pool.map(lambda p: self._ask_one(p, seed, max_new_tokens), enumerate(items)))


class HFBackend:
    """Single-GPU Transformers + PEFT backend inside Halo's training image (zero extra installs)."""

    def __init__(self, args: argparse.Namespace):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415

        self.torch = torch
        self.args = args
        rev = args.revision or None
        self.tok = AutoTokenizer.from_pretrained(args.model, revision=rev)
        if self.tok.pad_token is None:
            self.tok.pad_token = "<unk>"
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=rev, dtype=torch.bfloat16, device_map="auto"
        )
        finalize_loaded_model(self.model)
        if args.adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, args.adapter)
        self.model.eval()

    def generate(self, items: list[LogItem], seed: int, max_new_tokens: int) -> list[dict]:
        torch = self.torch
        torch.manual_seed(seed)
        results: list[dict] = []
        bs = self.args.batch_size
        gen_kwargs: dict = {"max_new_tokens": max_new_tokens, "pad_token_id": self.tok.pad_token_id}
        if self.args.greedy:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs.update({"do_sample": True, "temperature": self.args.temperature, "top_p": self.args.top_p})

        for start in range(0, len(items), bs):
            chunk = items[start : start + bs]
            prompts = [
                self.tok.apply_chat_template(
                    [{"role": "user", "content": it.prompt}], tokenize=False, add_generation_prompt=True
                )
                for it in chunk
            ]
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            t0 = time.time()
            with torch.inference_mode():
                out = self.model.generate(**enc, **gen_kwargs)
            prompt_w = enc["input_ids"].shape[1]
            print(  # noqa: T201
                f"seed {seed} rows {start + len(chunk)}/{len(items)}: {out.shape[1] - prompt_w} steps in {time.time() - t0:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            for row in out[:, prompt_w:]:
                trimmed = [tid for tid in row.tolist() if tid != self.tok.pad_token_id]
                raw = self.tok.decode(trimmed, skip_special_tokens=False)
                for tok_str in ("<|im_end|>", "<|endoftext|>", "<unk>"):
                    raw = raw.replace(tok_str, "")
                if "</think>" in raw:
                    r_part, a_part = raw.split("</think>", 1)
                    reasoning = r_part.replace("<think>", "").strip()
                    text = a_part.strip()
                else:
                    reasoning, text = "", raw.strip()
                results.append({"text": text, "reasoning": reasoning, "completion_tokens": len(trimmed)})
        return results


def summarize_seed(items: list[LogItem], outputs: list[dict]) -> tuple[dict, list[dict]]:
    records = []
    for item, out in zip(items, outputs, strict=True):
        grade_in = out["text"] if out["text"].strip() else out.get("reasoning", "")
        grade = grade_prediction(grade_in, item.answer, item.family)
        records.append(
            {
                "item_id": item.item_id,
                "family": item.family,
                "ood": item.ood,
                "log_format": item.log_format,
                "gold": item.answer,
                "pred": grade.extracted,
                "correct": grade.correct,
                "formatted": grade.formatted and bool(out["text"].strip()),
                "completion_tokens": out["completion_tokens"],
                "text": out["text"],
                "reasoning": out.get("reasoning", ""),
            }
        )

    def _acc(rows: list[dict]) -> float:
        return sum(r["correct"] for r in rows) / max(len(rows), 1)

    id_rows = [r for r in records if not r["ood"]]
    ood_rows = [r for r in records if r["ood"]]
    return (
        {
            "n": len(records),
            "overall_acc": round(_acc(records), 4),
            "id_acc": round(_acc(id_rows), 4) if id_rows else None,
            "ood_acc": round(_acc(ood_rows), 4) if ood_rows else None,
            "format_rate": round(sum(r["formatted"] for r in records) / max(len(records), 1), 4),
            "avg_completion_tokens": round(sum(r["completion_tokens"] for r in records) / max(len(records), 1), 1),
            "by_family": {fam: round(_acc([r for r in records if r["family"] == fam]), 4) for fam in FAMILIES},
            "by_family_ood": {
                fam: round(_acc([r for r in ood_rows if r["family"] == fam]), 4)
                for fam in FAMILIES
                if any(r["family"] == fam for r in ood_rows)
            },
        },
        records,
    )


def aggregate_seeds(seed_summaries: list[dict]) -> dict:
    def _mean_sd(key: str) -> dict:
        vals = [s[key] for s in seed_summaries if s[key] is not None]
        if not vals:
            return {"mean": None, "sd": None}
        return {"mean": round(statistics.fmean(vals), 4), "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0}

    return {
        "n_items": seed_summaries[0]["n"],
        "n_seeds": len(seed_summaries),
        "overall_acc": _mean_sd("overall_acc"),
        "id_acc": _mean_sd("id_acc"),
        "ood_acc": _mean_sd("ood_acc"),
        "format_rate": _mean_sd("format_rate"),
        "avg_completion_tokens": round(statistics.fmean(s["avg_completion_tokens"] for s in seed_summaries), 1),
        "by_family_mean": {fam: round(statistics.fmean(s["by_family"][fam] for s in seed_summaries), 4) for fam in FAMILIES},
        "per_seed": seed_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Nemotron-3.5-Lightning on LogTrace.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--set", default="eval_test", choices=("eval_dev", "eval_test", "eval_fast"))
    parser.add_argument("--fresh-seed", type=int, default=None)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--backend", default="hf", choices=("hf", "served", "mock"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--served-model", default="served")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    items = build_split_items(args.set, count=args.count, fresh_seed=args.fresh_seed)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    backend = MockBackend() if args.backend == "mock" else (ServedBackend(args) if args.backend == "served" else HFBackend(args))

    t0 = time.time()
    seed_summaries = []
    all_records: dict[str, list[dict]] = {}
    for seed in seeds:
        outputs = backend.generate(items, seed, args.max_new_tokens)
        summary, records = summarize_seed(items, outputs)
        summary["seed"] = seed
        seed_summaries.append(summary)
        all_records[str(seed)] = records

    result = {
        "model": args.model,
        "adapter": args.adapter,
        "set": f"fresh_{args.fresh_seed}" if args.fresh_seed is not None else args.set,
        "backend": args.backend,
        "greedy": args.greedy,
        "elapsed_s": round(time.time() - t0, 1),
        **aggregate_seeds(seed_summaries),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        with args.out.with_suffix(".predictions.jsonl").open("w", encoding="utf-8") as fh:
            for seed_key, recs in all_records.items():
                for rec in recs:
                    fh.write(json.dumps({"seed": int(seed_key), **rec}) + "\n")
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
