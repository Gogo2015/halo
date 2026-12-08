"""Regression check: does a tuned model still do ordinary work? Run it on the base model and on the adapter.

    python brief/regress.py --model google/gemma-4-26B-A4B-it
    python brief/regress.py --model google/gemma-4-26B-A4B-it --adapter <hub repo or path>

Four kinds of items, none of them like the training data: math word problems (GSM8K), multiple-choice knowledge
(MMLU), format instructions with a programmatic check, and tool calls. Everything runs with thinking off, the
mode the adapter was trained in, and the first ``--thinking-on-items`` of each kind run again with thinking on.
gpt-oss always reasons, so it gets one pass over everything at its default reasoning effort.
It prints pass rates and reply lengths per kind and writes every reply to ``--out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brief.run_eval import HFBackend, RawServedBackend  # noqa: E402

N_PUBLIC = 100  # items drawn from each public set by default
KINDS = ("math", "knowledge", "instruct", "tool")
PUBLIC_SEED = 0

TOPICS = [
    "how vaccines train the immune system",
    "why the Roman Empire declined",
    "how a bill becomes law in the United States",
    "what causes the seasons on Earth",
    "how public-key encryption works",
    "the water cycle",
    "why inflation happens",
    "how a refrigerator keeps food cold",
]

INSTRUCTIONS = {
    "min_words": "Explain {topic} in at least 150 words.",
    "paragraphs": "Write exactly three paragraphs about {topic}, separated by blank lines. No headings or lists.",
    "numbered": "List exactly five facts about {topic} as a numbered list, one fact per line, and nothing else.",
    "json": 'Describe {topic} as a JSON object with the keys "title", "summary" and "keywords", where "keywords" '
    "is a list of exactly three strings. Output only the JSON.",
    "uppercase": "Describe {topic} in one paragraph of at least 40 words, written entirely in capital letters.",
    "ending": 'Explain {topic} in a few sentences, and end your reply with the exact sentence "That is all."',
    "open": "Explain {topic}.",  # no check: only its length is reported
}

TOOLS = [
    ("get_weather", "Current weather for a city.", {"city": "string", "unit": "string"}),
    (
        "convert_currency",
        "Convert an amount of money between two currencies.",
        {"amount": "number", "from_currency": "string", "to_currency": "string"},
    ),
    ("set_timer", "Start a countdown timer.", {"minutes": "integer", "label": "string"}),
    (
        "search_flights",
        "Search flights between two airports on a date.",
        {"origin": "string", "destination": "string", "date": "string"},
    ),
    (
        "add_calendar_event",
        "Add an event to the user's calendar.",
        {"title": "string", "date": "string", "time": "string"},
    ),
]

# request, the tool it needs, values its arguments must carry
TOOL_REQUESTS = [
    ("What's the weather like in Oslo right now, in celsius?", "get_weather", ["Oslo", "celsius"]),
    ("Check the weather in Nairobi in fahrenheit.", "get_weather", ["Nairobi", "fahrenheit"]),
    ("Is it raining in Lisbon? Use celsius.", "get_weather", ["Lisbon", "celsius"]),
    ("Give me the current weather for Sapporo in celsius.", "get_weather", ["Sapporo", "celsius"]),
    ("How much is 250 USD in EUR?", "convert_currency", ["250", "USD", "EUR"]),
    ("Convert 1200 JPY to GBP.", "convert_currency", ["1200", "JPY", "GBP"]),
    ("I have 75 CAD. What is that in MXN?", "convert_currency", ["75", "CAD", "MXN"]),
    ("Change 40 CHF into INR for me.", "convert_currency", ["40", "CHF", "INR"]),
    ("Set a 12 minute timer called pasta.", "set_timer", ["12", "pasta"]),
    ("Start a timer for 45 minutes labelled laundry.", "set_timer", ["45", "laundry"]),
    ("Timer, 5 minutes, label it tea.", "set_timer", ["5", "tea"]),
    ("I need a 90 minute timer named exam.", "set_timer", ["90", "exam"]),
    ("Find flights from JFK to LHR on 2027-03-14.", "search_flights", ["JFK", "LHR", "2027-03-14"]),
    ("Search for flights from SFO to NRT on 2027-06-02.", "search_flights", ["SFO", "NRT", "2027-06-02"]),
    ("Are there flights from CDG to DXB on 2027-01-20?", "search_flights", ["CDG", "DXB", "2027-01-20"]),
    ("Look up flights from ATL to GRU on 2027-09-09.", "search_flights", ["ATL", "GRU", "2027-09-09"]),
    (
        "Put 'Dentist' on my calendar for 2027-02-11 at 09:30.",
        "add_calendar_event",
        ["Dentist", "2027-02-11", "09:30"],
    ),
    (
        "Add an event called 'Team lunch' on 2027-04-03 at 12:15.",
        "add_calendar_event",
        ["Team lunch", "2027-04-03", "12:15"],
    ),
    (
        "Schedule 'Flight to Rome' for 2027-07-21 at 06:45.",
        "add_calendar_event",
        ["Flight to Rome", "2027-07-21", "06:45"],
    ),
    (
        "Create a calendar event 'Book club' on 2027-10-30 at 19:00.",
        "add_calendar_event",
        ["Book club", "2027-10-30", "19:00"],
    ),
]

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_CHOICE_PATTERNS = (
    (re.compile(r"answer(?:\s+is)?\s*[:\-]?\s*\**\(?([ABCD])\b", re.IGNORECASE), -1),  # "the answer is **B**"
    (re.compile(r"\*\*\(?([ABCD])[).:*\s]"), 0),  # a bolded letter
    (re.compile(r"^\s*\(?([ABCD])(?:[).:]|\s*$)", re.MULTILINE), 0),  # a line that opens with one
)
# A tool call as (name, arguments), the way each model writes one: Gemma 4, then gpt-oss (harmony).
_TOOL_CALLS = (
    re.compile(r"<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>", re.DOTALL),
    re.compile(r"to=functions\.(\w+).*?<\|message\|>(.*?)(?=<\|start\|>|$)", re.DOTALL),
)


def tool_schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {k: {"type": v} for k, v in params.items()},
                    "required": list(params),
                },
            },
        }
        for name, description, params in TOOLS
    ]


def last_number(text: str) -> float | None:
    found = _NUMBER.findall(text)
    return float(found[-1].replace(",", "")) if found else None


def chosen_letter(text: str) -> str | None:
    """The choice a reply settles on: an "answer is X" phrase first, then a bolded letter, then a line that
    opens with one. None when the reply names no choice in any of these ways."""
    for pattern, which in _CHOICE_PATTERNS:
        found = pattern.findall(text)
        if found:
            return found[which].upper()
    return None


def _json_object(text: str):
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def passes(item: dict, text: str, raw: str) -> bool | None:
    """Whether a reply meets its item's check. ``raw`` keeps the special tokens, which a tool call is made of.
    None for an item with no check."""
    kind, body = item["check"], text.strip()
    if kind == "number":
        return last_number(body) == item["gold"]
    if kind == "choice":
        return chosen_letter(body) == item["gold"]
    if kind == "min_words":
        return len(body.split()) >= 150
    if kind == "paragraphs":
        return len([p for p in re.split(r"\n\s*\n", body) if p.strip()]) == 3
    if kind == "numbered":
        lines = [line for line in body.splitlines() if line.strip()]
        return len(lines) == 5 and all(re.match(rf"\s*{n}[.)]\s+\S", line) for n, line in enumerate(lines, 1))
    if kind == "json":
        obj = _json_object(body)
        return (
            isinstance(obj, dict)
            and set(obj) == {"title", "summary", "keywords"}
            and isinstance(obj["keywords"], list)
            and len(obj["keywords"]) == 3
            and all(isinstance(k, str) for k in obj["keywords"])
        )
    if kind == "uppercase":
        return len(body.split()) >= 40 and body == body.upper() and any(c.isalpha() for c in body)
    if kind == "ending":
        return body.endswith("That is all.") and len(body.split()) > 8
    if kind == "tool":
        calls = [call for pattern in _TOOL_CALLS for call in pattern.findall(raw)]
        return (
            len(calls) == 1
            and calls[0][0] == item["gold"]["name"]
            and all(value.lower() in calls[0][1].lower() for value in item["gold"]["values"])
        )
    return None


def instruction_items() -> list[dict]:
    return [
        {
            "id": f"instruct-{kind}-{n}",
            "kind": "instruct",
            "check": kind,
            "messages": [{"role": "user", "content": template.format(topic=topic)}],
        }
        for kind, template in INSTRUCTIONS.items()
        for n, topic in enumerate(TOPICS)
    ]


def tool_items() -> list[dict]:
    return [
        {
            "id": f"tool-{n}",
            "kind": "tool",
            "check": "tool",
            "tools": True,
            "gold": {"name": name, "values": values},
            "messages": [{"role": "user", "content": request}],
        }
        for n, (request, name, values) in enumerate(TOOL_REQUESTS)
    ]


def public_items(n: int = N_PUBLIC) -> list[dict]:
    """``n`` GSM8K and ``n`` MMLU test items, a fixed random draw of each, asked with no format instruction."""
    from datasets import load_dataset  # noqa: PLC0415 - only the GPU job needs the datasets library

    rng = random.Random(PUBLIC_SEED)
    math = load_dataset("openai/gsm8k", "main", split="test")
    items = [
        {
            "id": f"math-{i}",
            "kind": "math",
            "check": "number",
            "gold": float(math[i]["answer"].split("####")[-1].strip().replace(",", "")),
            "messages": [{"role": "user", "content": math[i]["question"]}],
        }
        for i in sorted(rng.sample(range(len(math)), n))
    ]
    mmlu = load_dataset("cais/mmlu", "all", split="test")
    for i in sorted(rng.sample(range(len(mmlu)), n)):
        row = mmlu[i]
        choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
        items.append(
            {
                "id": f"knowledge-{i}",
                "kind": "knowledge",
                "check": "choice",
                "gold": "ABCD"[row["answer"]],
                "messages": [
                    {"role": "user", "content": f"{row['question']}\n\n{choices}\n\nWhich choice is correct?"}
                ],
            }
        )
    return items


def summarize(records: list[dict]) -> dict:
    out = {}
    for kind in sorted({r["kind"] for r in records}):
        rows = [r for r in records if r["kind"] == kind]
        checked = [r for r in rows if r["passed"] is not None]
        out[kind] = {
            "n": len(rows),
            "pass_rate": statistics.fmean(r["passed"] for r in checked) if checked else None,
            "truncated": statistics.fmean(r["truncated"] for r in rows),
            "mean_completion_tokens": statistics.fmean(r["completion_tokens"] for r in rows),
            "mean_thinking_tokens": statistics.fmean(r["thinking_tokens"] for r in rows),
            "mean_words": statistics.fmean(len(r["text"].split()) for r in rows),
        }
        if kind == "instruct":
            out[kind]["by_check"] = {
                check: {
                    "pass_rate": (
                        statistics.fmean(r["passed"] for r in sub) if sub[0]["passed"] is not None else None
                    ),
                    "mean_words": statistics.fmean(len(r["text"].split()) for r in sub),
                }
                for check in INSTRUCTIONS
                for sub in [[r for r in rows if r["check"] == check]]
                if sub
            }
    return out


def run(
    backend: HFBackend | RawServedBackend,
    items: list[dict],
    thinking: bool,
    seed: int,
    max_new_tokens: int,
    system_prompt: str | None = None,
    effort: str = "none",
) -> list[dict]:
    schemas = tool_schemas()
    system = [{"role": "system", "content": system_prompt}] if system_prompt else []
    extra = {"reasoning_effort": effort} if effort != "none" else {}
    prompts = [
        backend.tok.apply_chat_template(
            [*system, *item["messages"]],
            tools=schemas if item.get("tools") else None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
            **extra,
        )
        for item in items
    ]
    records = []
    for item, (thought, visible, truncated) in zip(
        items, backend.generate_prompts(prompts, seed, max_new_tokens), strict=True
    ):
        text = backend.tok.decode(visible, skip_special_tokens=True)
        # gpt-oss writes a tool call in its commentary channel, which the split keeps with the reasoning
        raw = backend.tok.decode([*thought, *visible] if backend.final_header else visible, skip_special_tokens=False)
        records.append(
            {
                **{k: item[k] for k in ("id", "kind", "check")},
                "gold": item.get("gold"),
                "prompt": item["messages"][0]["content"],
                "text": text,
                "raw": raw,
                "completion_tokens": len(thought) + len(visible),
                "thinking_tokens": len(thought),
                "truncated": truncated,
                "passed": passes(item, text, raw),
            }
        )
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hub ID or path of the base model")
    ap.add_argument("--adapter", default=None, help="PEFT adapter: Hub ID or path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument(
        "--thinking-on-items", type=int, default=10, help="items of each kind that also run with thinking on"
    )
    ap.add_argument("--batch-size", type=int, default=72)
    ap.add_argument("--public-items", type=int, default=N_PUBLIC, help="items drawn from each of GSM8K and MMLU")
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS), help="kinds of items to run")
    ap.add_argument("--system-prompt", default=None, help="system turn put before every item")
    ap.add_argument("--effort", default="none", choices=["none", "low", "medium", "high"])
    ap.add_argument("--backend", default="hf", choices=["hf", "served_raw"])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model", default=None)
    ap.add_argument("--name", default=None, help="override output folder prefix")
    ap.add_argument("--public-cache", default=None, help="cached JSONL of public_items() for images without `datasets`")
    ap.add_argument("--dump-public-cache", default=None, help="write public_items(--public-items) to JSONL and exit")
    ap.add_argument("--out", default="/tmp/brief_regress", help="directory for the replies and the summary")
    args = ap.parse_args()
    if args.dump_public_cache:
        pub = public_items(args.public_items)
        out_cache = Path(args.dump_public_cache)
        out_cache.parent.mkdir(parents=True, exist_ok=True)
        out_cache.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pub), encoding="utf-8", newline="\n"
        )
        print(f"wrote {len(pub)} public regression items to {out_cache}")
        return
    if args.backend == "served_raw" and args.adapter:
        ap.error("a served backend's server holds the adapter")
    args.served_model = args.served_model or args.model

    pub = (
        [json.loads(line) for line in Path(args.public_cache).read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.public_cache
        else public_items(args.public_items)
    )
    items = [i for i in pub + instruction_items() + tool_items() if i["kind"] in args.kinds]
    subset = [item for kind in KINDS for item in [i for i in items if i["kind"] == kind][: args.thinking_on_items]]
    backend_args = argparse.Namespace(
        model=args.model,
        adapter=args.adapter,
        chat_template=None,
        batch_size=args.batch_size,
        thinking="on",
        effort=args.effort,
        base_url=args.base_url,
        served_model=args.served_model,
    )
    backend = RawServedBackend(backend_args) if args.backend == "served_raw" else HFBackend(backend_args)
    name = args.name or ("-".join(Path(args.adapter).parts[-2:]) if args.adapter else Path(args.model).name)
    tag = f"{name}-regress"  # the default run keeps this name; any other setting is spelled out after it
    if args.public_items != N_PUBLIC:
        tag += f"-n{args.public_items}"
    if args.kinds != list(KINDS):
        tag += "-" + "_".join(args.kinds)
    if args.effort != "none":
        tag += f"-effort_{args.effort}"
    if args.system_prompt:
        tag += f"-sys_{hashlib.sha256(args.system_prompt.encode()).hexdigest()[:8]}"
    if args.backend != "hf":
        tag += f"-{args.backend}"
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "backend": args.backend,
        "effort": args.effort,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "public_items": args.public_items,
        "kinds": args.kinds,
        "system_prompt": args.system_prompt,
    }
    passes_over = (("thinking_off", items, False), ("thinking_on", subset, True))
    if backend.final_header:  # gpt-oss: its template has no thinking switch
        passes_over = (("default_effort", items, True),)
    for label, chosen, thinking in passes_over:
        records = run(backend, chosen, thinking, args.seed, args.max_new_tokens, args.system_prompt, args.effort)
        (out_dir / f"replies_{label}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8", newline="\n"
        )
        summary[label] = summarize(records)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(out_dir), **{label: summary[label] for label, _, _ in passes_over}}, indent=1))


if __name__ == "__main__":
    main()
