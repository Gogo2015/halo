"""Score a model on the budget eval. One command, base model or adapter.

    python brief/run_eval.py --model google/gemma-4-26B-A4B-it
    python brief/run_eval.py --model google/gemma-4-26B-A4B-it --adapter <hub repo or path>
    python brief/run_eval.py --model google/gemma-4-26B-A4B-it --fresh-seed 777      # new items, same kind

It prints one JSON summary and writes every completion to ``--out`` (outside the repository by default), so
failures can be read one by one. The headline number is ``budget_avg_acc`` (see brief/scoring.py). Sampling
settings are fixed here so that the base model and a tuned model are always scored the same way.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brief.scoring import across_seeds, extract_answer, is_correct, summarize  # noqa: E402
from brief.tasks import EVAL_FAMILIES, TRAIN_FAMILIES, make_items  # noqa: E402

HERE = Path(__file__).resolve().parent
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
THOUGHT_CLOSE = "<channel|>"  # Gemma 4 closes its reasoning channel with this token


def load_items(args) -> list[dict]:
    if args.fresh_seed is not None:
        families = TRAIN_FAMILIES if args.set == "infamily_test" else EVAL_FAMILIES
        fixed = {json.loads(line)["hash"] for p in (HERE / "data").glob("*.jsonl") for line in p.open()}
        items = make_items(families, args.fresh_seed, args.per_cell, exclude=fixed)
    else:
        items = [json.loads(line) for line in (HERE / "data" / f"{args.set}.jsonl").open()]
    if args.limit and args.limit < len(items):  # evenly spaced, so a small debug run still spans every family
        return [items[k * len(items) // args.limit] for k in range(args.limit)]
    return items


class MockBackend:
    """No model: answers right with probability 0.7 and makes up token counts. For testing the plumbing."""

    def generate(self, items, seed, max_new_tokens):
        rng = random.Random(seed)
        out = []
        for item in items:
            right = rng.random() < 0.7
            tokens = rng.randint(20, 900)
            out.append({"text": f"Answer: {item['answer'] if right else 'unknown'}", "reasoning": "",
                        "completion_tokens": tokens, "thinking_tokens": tokens // 2, "truncated": False})
        return out


class HFBackend:
    """transformers ``generate`` on one GPU, with an optional PEFT adapter."""

    def __init__(self, args):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.args = torch, args
        self.tok = AutoTokenizer.from_pretrained(args.model)
        self.tok.padding_side = "left"
        if args.chat_template:
            self.tok.chat_template = Path(args.chat_template).read_text()
        self.model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
        if args.adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, args.adapter)
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        close = self.tok.convert_tokens_to_ids(THOUGHT_CLOSE)
        self.close_id = close if isinstance(close, int) and close != self.tok.unk_token_id else None

    def render(self, item) -> str:
        kwargs = {"enable_thinking": self.args.thinking == "on"}
        if self.args.effort != "none":
            kwargs["reasoning_effort"] = self.args.effort
        return self.tok.apply_chat_template([{"role": "user", "content": item["prompt"]}], tokenize=False,
                                            add_generation_prompt=True, **kwargs)

    def generate(self, items, seed, max_new_tokens):
        torch = self.torch
        torch.manual_seed(seed)
        order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt"]))
        results = [None] * len(items)
        for start in range(0, len(order), self.args.batch_size):
            idx = order[start : start + self.args.batch_size]
            enc = self.tok([self.render(items[i]) for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            with torch.inference_mode():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, **SAMPLING)
            for row, i in zip(out[:, enc["input_ids"].shape[1]:].tolist(), idx, strict=True):
                end = next((k for k, t in enumerate(row) if t in self.eos_ids), None)
                ids = row if end is None else row[:end]
                cut = ids.index(self.close_id) + 1 if self.close_id in ids else 0
                results[i] = {"text": self.tok.decode(ids[cut:], skip_special_tokens=True),
                              "reasoning": self.tok.decode(ids[:cut], skip_special_tokens=True),
                              "completion_tokens": len(ids), "thinking_tokens": cut, "truncated": end is None}
        return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hub ID or path of the base model")
    ap.add_argument("--adapter", default=None, help="PEFT adapter: Hub ID or path")
    ap.add_argument("--set", default="eval_test", choices=["eval_dev", "eval_test", "infamily_test"])
    ap.add_argument("--fresh-seed", type=int, default=None, help="generate new items instead of reading the fixed set")
    ap.add_argument("--per-cell", type=int, default=20, help="fresh items per (family, level)")
    ap.add_argument("--limit", type=int, default=0, help="score only N evenly spaced items (debugging)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--thinking", default="on", choices=["on", "off"])
    ap.add_argument("--effort", default="none", choices=["none", "low", "medium", "high"],
                    help="reasoning-effort line; needs a chat template that renders one")
    ap.add_argument("--chat-template", default=None, help="jinja file to use instead of the model's own template")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--backend", default="hf", choices=["hf", "mock"])
    ap.add_argument("--out", default="/tmp/brief_eval", help="directory for completions and the summary")
    args = ap.parse_args()

    items = load_items(args)
    backend = MockBackend() if args.backend == "mock" else HFBackend(args)
    tag = "-".join([Path(args.adapter or args.model).name, args.set if args.fresh_seed is None else f"fresh{args.fresh_seed}",
                    f"think_{args.thinking}", f"effort_{args.effort}"])
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = {}
    for seed in args.seeds:
        started = time.time()
        generations = backend.generate(items, seed, args.max_new_tokens)
        records = []
        for item, gen in zip(items, generations, strict=True):
            predicted = extract_answer(gen["text"])
            records.append({**{k: item[k] for k in ("id", "family", "level", "prompt", "answer", "answer_type")},
                            **gen, "predicted": predicted,
                            "correct": is_correct(predicted, item["answer"], item["answer_type"])})
        (out_dir / f"completions_seed{seed}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        per_seed[seed] = summarize(records)
        per_seed[seed]["seconds"] = round(time.time() - started, 1)

    summary = {
        "model": args.model, "adapter": args.adapter, "set": args.set, "fresh_seed": args.fresh_seed,
        "n_items": len(items), "seeds": args.seeds, "thinking": args.thinking, "effort": args.effort,
        "chat_template": args.chat_template, "max_new_tokens": args.max_new_tokens, "sampling": SAMPLING,
        "across_seeds": across_seeds(per_seed), "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    head = summary["across_seeds"]
    print(json.dumps({"out": str(out_dir), "n_items": len(items), "seeds": args.seeds,
                      "budget_avg_acc": head["budget_avg_acc"], "accuracy": head["accuracy"],
                      "mean_completion_tokens": head["mean_completion_tokens"],
                      "mean_thinking_tokens": head["mean_thinking_tokens"], "acc_at": head["acc_at"]}, indent=1))


if __name__ == "__main__":
    main()
