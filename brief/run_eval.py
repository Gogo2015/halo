"""Score a model on the budget eval. One command, base model or adapter.

    python brief/run_eval.py --model google/gemma-4-26B-A4B-it
    python brief/run_eval.py --model google/gemma-4-26B-A4B-it --adapter <hub repo or path>
    python brief/run_eval.py --model google/gemma-4-26B-A4B-it --fresh-seed 777      # new items, same kind
    python brief/run_eval.py --model <name> --backend served --base-url http://<host>:8000/v1 --thinking off
    python brief/run_eval.py --model openai/gpt-oss-20b --backend served_raw --effort low    # reasoning, served

It prints one JSON summary and writes every completion to ``--out`` (outside the repository by default), so
failures can be read one by one. The headline number is ``budget_avg_acc`` (see brief/scoring.py). Sampling
settings are fixed here so that the base model and a tuned model are always scored the same way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brief.scoring import (  # noqa: E402
    BUDGETS,
    across_seeds,
    extract_answer,
    is_correct,
    split_at_final_channel,
    split_completion,
    summarize,
)
from brief.tasks import EVAL_FAMILIES, FAMILIES, LEVELS, TRAIN_FAMILIES, make_items  # noqa: E402

HERE = Path(__file__).resolve().parent
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
THOUGHT_OPEN, THOUGHT_CLOSE = "<|channel>", "<channel|>"  # Gemma 4 opens and closes its reasoning channel with these
FINAL_HEADER = "<|channel|>final<|message|>"  # gpt-oss (harmony) opens the reply the user reads with this
# The same sampling for a server, with the two settings a server may default otherwise switched off.
SERVED_SAMPLING = {k: SAMPLING[k] for k in ("temperature", "top_p", "top_k")} | {
    "min_p": 0.0,
    "repetition_penalty": 1.0,
}


def load_items(args) -> list[dict]:
    if args.fresh_seed is not None:
        families = TRAIN_FAMILIES if args.set == "infamily_test" else EVAL_FAMILIES
        if args.families:
            families = {name: FAMILIES[name] for name in args.families}
        fixed = {json.loads(line)["hash"] for p in (HERE / "data").glob("*.jsonl") for line in p.open()}
        items = make_items(families, args.fresh_seed, args.per_cell, exclude=fixed, levels=tuple(args.levels))
    else:
        items = [json.loads(line) for line in (HERE / "data" / f"{args.set}.jsonl").open()]
    if args.ids:
        missing = sorted(set(args.ids) - {item["id"] for item in items})
        if missing:
            raise SystemExit(f"--ids names {len(missing)} items this run does not hold, the first {missing[0]}")
        items = [item for item in items if item["id"] in set(args.ids)]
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
            out.append(
                {
                    "text": f"Answer: {item['answer'] if right else 'unknown'}",
                    "reasoning": "",
                    "completion_tokens": tokens,
                    "thinking_tokens": tokens // 2,
                    "truncated": False,
                }
            )
        return out


class TokenizerBackend:
    """What the backends that hold the model's tokenizer share: the prompt a problem renders to, and how a
    generated row splits into reasoning and the reply."""

    def __init__(self, args, eos_token_id: int | list[int]):
        # The chat-served backend and the CPU tests run where transformers is not installed.
        from transformers import AutoTokenizer  # noqa: PLC0415

        self.args = args
        self.tok = AutoTokenizer.from_pretrained(args.model)
        self.tok.padding_side = "left"
        if args.chat_template:
            self.tok.chat_template = Path(args.chat_template).read_text()
        self.eos_ids = set(eos_token_id if isinstance(eos_token_id, list) else [eos_token_id])
        self.open_id, self.close_id = (
            t if isinstance(t, int) and t != self.tok.unk_token_id else None
            for t in map(self.tok.convert_tokens_to_ids, (THOUGHT_OPEN, THOUGHT_CLOSE))
        )
        # Only a harmony tokenizer holds <|channel|> as one token. Its rows split at the final channel.
        self.final_header = (
            self.tok.encode(FINAL_HEADER, add_special_tokens=False) if "<|channel|>" in self.tok.get_vocab() else None
        )
        if self.final_header and args.thinking == "off":
            raise SystemExit("gpt-oss always reasons and its template ignores a thinking switch: set --effort instead")

    def render(self, item) -> str:
        kwargs = {"enable_thinking": self.args.thinking == "on"}
        if self.args.effort != "none":
            kwargs["reasoning_effort"] = self.args.effort
        system = [{"role": "system", "content": self.args.system_prompt}] if self.args.system_prompt else []
        return self.tok.apply_chat_template(
            [*system, {"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )

    def split(self, ids: list[int]) -> tuple[list[int], list[int], bool]:
        if self.final_header:
            return split_at_final_channel(ids, self.eos_ids, self.final_header)
        return split_completion(ids, self.eos_ids, self.open_id, self.close_id)

    def records(self, rows) -> list[dict]:
        """The scored record of each ``(reasoning ids, visible ids, truncated)`` row."""
        return [
            {
                "text": self.tok.decode(visible, skip_special_tokens=True),
                # harmony reasoning keeps its channel headers, so analysis can be told from a tool call
                "reasoning": self.tok.decode(thought, skip_special_tokens=not self.final_header),
                "completion_tokens": len(thought) + len(visible),
                "thinking_tokens": len(thought),
                "truncated": truncated,
            }
            for thought, visible, truncated in rows
        ]


class HFBackend(TokenizerBackend):
    """transformers ``generate`` on one GPU, with an optional PEFT adapter."""

    def __init__(self, args):
        # A batch's cache grows every step, and the default allocator runs out of memory near a full GPU.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # The served backends and the CPU tests run where torch, Halo and PEFT are not installed.
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM  # noqa: PLC0415

        from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415

        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
        # Halo's rule for any load that reaches a forward: recompute the non-persistent buffers (RoPE tables,
        # Gemma's embed_scale) in fp32, as its training loads do.
        finalize_loaded_model(self.model)
        if args.adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, args.adapter)
        self.model.eval()
        super().__init__(args, self.model.generation_config.eos_token_id)

    def generate_prompts(self, prompts, seed, max_new_tokens):
        """One ``(reasoning ids, visible ids, truncated)`` per rendered prompt, in the order given."""
        torch = self.torch
        torch.manual_seed(seed)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results = [None] * len(prompts)
        for start in range(0, len(order), self.args.batch_size):
            idx = order[start : start + self.args.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(
                self.model.device
            )
            began = time.time()
            with torch.inference_mode():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, **SAMPLING)
            steps = out.shape[1] - enc["input_ids"].shape[1]
            print(
                f"seed {seed} rows {start + len(idx)}/{len(order)}: {steps} steps in {time.time() - began:.0f}s, "
                f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                file=sys.stderr,
                flush=True,
            )
            for row, i in zip(out[:, enc["input_ids"].shape[1] :].tolist(), idx, strict=True):
                results[i] = self.split(row)
        return results

    def generate(self, items, seed, max_new_tokens):
        return self.records(self.generate_prompts([self.render(item) for item in items], seed, max_new_tokens))


def post_json(url: str, body: dict) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as response:  # noqa: S310 - the address is the caller's
        return json.load(response)


def ask_each(ask, items, seed, max_new_tokens, in_flight: int) -> list:
    """``ask(item, request seed, max_new_tokens)`` for every item, ``in_flight`` at a time, in the order given.
    Each request gets its own seed, derived from the sampling seed and the item's place."""
    with ThreadPoolExecutor(in_flight) as pool:
        return list(
            pool.map(
                lambda numbered: ask(numbered[1], seed * 1_000_000 + numbered[0], max_new_tokens), enumerate(items)
            )
        )


class RawServedBackend(TokenizerBackend):
    """A model behind an OpenAI-compatible completions endpoint (vLLM). The prompt is rendered here and sent as
    token ids, and the reply comes back as token ids, so a row is split and counted as the transformers backend
    does it, reasoning included. ``--batch-size`` is the number of requests in flight."""

    def __init__(self, args):
        from transformers import GenerationConfig  # noqa: PLC0415

        super().__init__(args, GenerationConfig.from_pretrained(args.model).eos_token_id)

    def ask_prompt(self, prompt: str, seed: int, max_new_tokens: int):
        body = {
            "model": self.args.served_model,
            "prompt": self.tok.encode(prompt, add_special_tokens=False),
            "max_tokens": max_new_tokens,
            "seed": seed,
            **SERVED_SAMPLING,
            "stop_token_ids": sorted(self.eos_ids),
            "return_token_ids": True,
        }
        choice = post_json(f"{self.args.base_url}/completions", body)["choices"][0]
        ids = choice["token_ids"]
        # A finished row can come back without its end token, and split() tells a cut row by the missing one.
        if choice["finish_reason"] != "length" and not self.eos_ids.intersection(ids):
            ids = [*ids, min(self.eos_ids)]
        return self.split(ids)

    def ask(self, item, seed, max_new_tokens):
        return self.ask_prompt(self.render(item), seed, max_new_tokens)

    def generate_prompts(self, prompts, seed, max_new_tokens):
        return ask_each(self.ask_prompt, prompts, seed, max_new_tokens, self.args.batch_size)

    def generate(self, items, seed, max_new_tokens):
        return self.records(self.generate_prompts([self.render(item) for item in items], seed, max_new_tokens))


class ServedBackend:
    """A model behind an OpenAI-compatible chat endpoint (vLLM), thinking off. The server renders the prompt and
    counts the tokens, and ``--batch-size`` is the number of requests in flight. Its ``usage`` figure counts the
    end token of a finished reply, which the transformers backend does not, so one token comes off there."""

    def __init__(self, args):
        self.args = args

    def ask(self, item, seed, max_new_tokens):
        system = [{"role": "system", "content": self.args.system_prompt}] if self.args.system_prompt else []
        body = {
            "model": self.args.served_model,
            "messages": [*system, {"role": "user", "content": item["prompt"]}],
            "max_tokens": max_new_tokens,
            "seed": seed,
            **SERVED_SAMPLING,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        reply = post_json(f"{self.args.base_url}/chat/completions", body)
        choice = reply["choices"][0]
        if choice["message"].get("reasoning"):
            raise RuntimeError("the server returned reasoning for a request with thinking off")
        truncated = choice["finish_reason"] == "length"
        return {
            "text": choice["message"]["content"] or "",
            "reasoning": "",
            "completion_tokens": reply["usage"]["completion_tokens"] - (0 if truncated else 1),
            "thinking_tokens": 0,
            "truncated": truncated,
        }

    def generate(self, items, seed, max_new_tokens):
        return ask_each(self.ask, items, seed, max_new_tokens, self.args.batch_size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hub ID or path of the base model")
    ap.add_argument("--adapter", default=None, help="PEFT adapter: Hub ID or path")
    ap.add_argument("--set", default="eval_test", choices=["eval_dev", "eval_test", "infamily_test"])
    ap.add_argument("--fresh-seed", type=int, default=None, help="generate new items instead of reading the fixed set")
    ap.add_argument("--per-cell", type=int, default=20, help="fresh items per (family, level)")
    ap.add_argument("--levels", type=int, nargs="+", default=list(LEVELS), help="levels of the fresh items")
    ap.add_argument(
        "--families",
        nargs="+",
        choices=sorted(FAMILIES),
        default=None,
        help="families of the fresh items, instead of the set's own",
    )
    ap.add_argument("--ids", nargs="+", default=None, help="score only the items with these ids")
    ap.add_argument("--system-prompt", default=None, help="system turn put before every problem")
    ap.add_argument("--limit", type=int, default=0, help="score only N evenly spaced items (debugging)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--thinking", default="on", choices=["on", "off"])
    ap.add_argument(
        "--effort",
        default="none",
        choices=["none", "low", "medium", "high"],
        help="reasoning-effort line; needs a chat template that renders one",
    )
    ap.add_argument("--chat-template", default=None, help="jinja file to use instead of the model's own template")
    ap.add_argument(
        "--max-new-tokens",
        type=int,
        default=max(BUDGETS) + 1,
        help="generation cap. The default is one past the largest budget: room for the end token of a "
        "reply that uses the whole budget, and no metric reads anything longer",
    )
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument(
        "--backend",
        default="hf",
        choices=["hf", "served", "served_raw", "mock"],
        help="served: the server's chat endpoint, thinking off. served_raw: its completions endpoint on token "
        "ids, with thinking, effort and the chat template applied here",
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="a served backend's endpoint")
    ap.add_argument("--served-model", default=None, help="model name the server answers to; --model when omitted")
    ap.add_argument("--name", default=None, help="the run's name in --out, in place of the model's or the adapter's")
    ap.add_argument("--out", default="/tmp/brief_eval", help="directory for completions and the summary")
    args = ap.parse_args()
    if args.fresh_seed is None and (args.families or args.levels != list(LEVELS)):
        ap.error("--levels and --families shape fresh items, so they need --fresh-seed")
    if args.backend == "served" and (args.thinking == "on" or args.adapter or args.chat_template):
        ap.error("the served backend scores thinking off; the server holds the adapter and the chat template")
    if args.backend == "served_raw" and args.adapter:
        ap.error("a served backend's server holds the adapter")
    args.served_model = args.served_model or args.model

    items = load_items(args)
    backends = {"mock": MockBackend, "served": ServedBackend, "served_raw": RawServedBackend, "hf": HFBackend}
    backend = MockBackend() if args.backend == "mock" else backends[args.backend](args)
    fresh = f"fresh{args.fresh_seed}" + ("_train" if args.set == "infamily_test" else "")
    # an adapter is named by its last two path parts: the run and its checkpoint
    name = "-".join(Path(args.adapter).parts[-2:]) if args.adapter else Path(args.model).name
    name = args.name or name
    tag = "-".join(
        [name, args.set if args.fresh_seed is None else fresh, f"think_{args.thinking}", f"effort_{args.effort}"]
    )
    if args.system_prompt:  # the summary holds the text; the directory name only keeps two prompts apart
        tag += f"-sys_{hashlib.sha256(args.system_prompt.encode()).hexdigest()[:8]}"
    if args.families or args.levels != list(LEVELS):
        tag += "-L" + "_".join(map(str, args.levels)) + ("-" + "_".join(args.families) if args.families else "")
    if args.limit:  # a slice must not overwrite the full run of the same model
        tag += f"-n{args.limit}"
    if args.backend.startswith("served"):  # the same model scored through another engine is another run
        tag += f"-{args.backend}"
    if args.ids:
        tag += f"-ids_{hashlib.sha256(' '.join(sorted(args.ids)).encode()).hexdigest()[:8]}"
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed = {}
    for seed in args.seeds:
        started = time.time()
        generations = backend.generate(items, seed, args.max_new_tokens)
        records = []
        for item, gen in zip(items, generations, strict=True):
            predicted = extract_answer(gen["text"])
            records.append(
                {
                    **{k: item[k] for k in ("id", "family", "level", "prompt", "answer", "answer_type")},
                    **gen,
                    "predicted": predicted,
                    # a reply cut at the cap never finished, whatever an earlier line of it says
                    "correct": not gen["truncated"] and is_correct(predicted, item["answer"], item["answer_type"]),
                }
            )
        (out_dir / f"completions_seed{seed}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        )
        per_seed[seed] = summarize(records)
        per_seed[seed]["seconds"] = round(time.time() - started, 1)

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "backend": args.backend,
        "set": args.set,
        "fresh_seed": args.fresh_seed,
        "n_items": len(items),
        "seeds": args.seeds,
        "thinking": args.thinking,
        "effort": args.effort,
        "chat_template": args.chat_template,
        "max_new_tokens": args.max_new_tokens,
        "sampling": SAMPLING,
        "system_prompt": args.system_prompt,
        "levels": args.levels,
        "families": args.families,
        "ids": args.ids,
        "across_seeds": across_seeds(per_seed),
        "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    head = summary["across_seeds"]
    print(
        json.dumps(
            {
                "out": str(out_dir),
                "n_items": len(items),
                "seeds": args.seeds,
                "budget_avg_acc": head["budget_avg_acc"],
                "accuracy": head["accuracy"],
                "mean_completion_tokens": head["mean_completion_tokens"],
                "mean_thinking_tokens": head["mean_thinking_tokens"],
                "acc_at": head["acc_at"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
