"""Build SFT and offline GRPO training sets from sampled completions (thinking-off, thinking-on, or dual-mode).

    python brief/build_train.py --completions <dir> [<dir> ...] --out <sft.jsonl> [--selection reliable]
                                [--seeds 0 1] [--grpo-out <grpo.jsonl>] [--accuracy-floor 0.5]
                                [--max-tokens 1536] [--max-group-size 10] [--allow-public-train]
                                [--drop-prompt-leaks]

Each ``<dir>`` is one output directory of brief/run_eval.py run on fresh train-family items (or verified
public train items when ``--allow-public-train`` is set), with one ``completions_seed*.jsonl`` per sampling seed.
Statistics go to ``<file>.stats.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brief.scoring import budget_reward  # noqa: E402
from brief.tasks import EVAL_FAMILIES, TRAIN_FAMILIES  # noqa: E402

HERE = Path(__file__).resolve().parent
PUBLIC_TRAIN_FAMILIES = frozenset({"gsm8k_train"})
PROMPT_LEAK_RE = re.compile(
    r"system prompt|instruction says|as few tokens|no explanation|calculations you need|"
    r"compact inline|absolute minimum tokens|bare inline math|stop thinking as soon",
    re.IGNORECASE,
)
_ANSWER_LINE_RE = re.compile(r"(?im)^.*answer\s*:\s*\S.*$")


def split_working_and_answer(text: str, answer_type: str) -> tuple[str, str] | None:
    """Split a concise thinking-off reply into ``(working, final_reply)`` for cross-mode thinking-on distillation."""
    stripped = text.strip()
    if not stripped:
        return None
    if answer_type != "number":
        matches = list(_ANSWER_LINE_RE.finditer(stripped))
        if not matches:
            return None
        last = matches[-1]
        working = stripped[: last.start()].strip()
        final = last.group(0).strip()
        return (working, final) if working else (final, final)
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 2:
        return "\n".join(lines[:-1]), lines[-1]
    return stripped, stripped


def make_cross_mode_thinking_records(chosen_off: list[dict]) -> list[dict]:
    """Turn reliable shortest-correct thinking-off replies into concise thinking-on trajectories: the working goes
    into Gemma 4's thought channel and only the concise final answer goes into visible content."""
    out = []
    for rec in chosen_off:
        if rec.get("mode", "off") != "off" or not rec["correct"]:
            continue
        split = split_working_and_answer(rec["text"], rec.get("answer_type", "int"))
        if split is None:
            continue
        working, final = split
        # Count tokens conservatively: same working + final plus ~4 tokens for the thought header/closer.
        total_tokens = rec["completion_tokens"] + 4
        out.append(
            {
                **rec,
                "mode": "on",
                "source": f"{rec['source']}::cross_mode",
                "reasoning": f"thought\n{working}",
                "text": final,
                "completion_tokens": total_tokens,
                "thinking_tokens": max(1, total_tokens - max(4, len(final.split()) + 2)),
                "truncated": False,
            }
        )
    return out


def strip_gemma_thought_prefix(reasoning: str) -> str:
    """Remove the literal ``thought\\n`` header Gemma 4 places inside ``<|channel>thought\\n...<channel|>``."""
    if reasoning.startswith("thought\n"):
        return reasoning.removeprefix("thought\n")
    if reasoning == "thought":
        return ""
    return reasoning


def has_prompt_leak(record: dict) -> bool:
    """Whether a reply quotes or refers to the stripped sampling system prompt."""
    return bool(PROMPT_LEAK_RE.search(record.get("text", "")) or PROMPT_LEAK_RE.search(record.get("reasoning", "")))


def detect_mode(directory: Path, records: list[dict]) -> str:
    """Detect whether a completions directory was sampled with thinking ``on`` or ``off``."""
    summary_path = directory / "summary.json"
    if summary_path.exists():
        mode = json.loads(summary_path.read_text(encoding="utf-8")).get("thinking")
        if mode in ("on", "off"):
            return mode
    if "think_on" in directory.name or any(r.get("thinking_tokens", 0) > 0 for r in records):
        return "on"
    return "off"


def select_shortest(records: list[dict]) -> dict[str, dict]:
    """The correct record with the fewest completion tokens per ``(id, mode)`` key (plain ``id`` when single-mode).
    A problem with no correct record is left out. Ties go to the record seen first."""
    dual = len({r.get("mode", "off") for r in records}) > 1
    best: dict[str, dict] = {}
    for record in records:
        if not record["correct"]:
            continue
        key = f"{record['id']}::{record.get('mode', 'off')}" if dual else record["id"]
        held = best.get(key)
        if held is None or record["completion_tokens"] < held["completion_tokens"]:
            best[key] = record
    return best


def select_reliable(records: list[dict]) -> dict[str, dict]:
    """Like ``select_shortest``, but a source's replies to a problem count only when every one of its samples
    of that problem (in that mode) is correct."""
    failed = {(r["id"], r.get("mode", "off"), r["source"]) for r in records if not r["correct"]}
    return select_shortest([r for r in records if (r["id"], r.get("mode", "off"), r["source"]) not in failed])


SELECTIONS = {"shortest": select_shortest, "reliable": select_reliable}


def completion_files(directories: list[str], seeds: list[int] | None) -> list[Path]:
    """The ``completions_seed<n>.jsonl`` files of the directories, all of them or only the seeds named."""
    return sorted(
        f
        for d in directories
        for f in Path(d).glob("completions_seed*.jsonl")
        if seeds is None or int(f.stem.removeprefix("completions_seed")) in seeds
    )


def require_train_only(records: list[dict], fixed_hashes: set[str], allow_public_train: bool = False) -> None:
    """Raise when a record is from an eval family or repeats a prompt of a fixed set."""
    allowed = set(TRAIN_FAMILIES) | (set(PUBLIC_TRAIN_FAMILIES) if allow_public_train else set())
    for record in records:
        family = record["family"]
        if family in EVAL_FAMILIES or family not in allowed:
            raise ValueError(f"{record['id']}: family {family} is not an allowed train family")
        if hashlib.sha256(record["prompt"].encode()).hexdigest()[:16] in fixed_hashes:
            raise ValueError(f"{record['id']}: its prompt is in a fixed eval set")


def prompt_messages(record: dict) -> list[dict]:
    if record.get("mode") == "on":
        return [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": record["prompt"]}]
    return [{"role": "user", "content": record["prompt"]}]


def assistant_message(record: dict, *, include_reasoning_key: bool = False) -> dict:
    if record.get("mode") == "on":
        return {
            "role": "assistant",
            "content": record["text"].strip(),
            "reasoning": strip_gemma_thought_prefix(record.get("reasoning", "")),
        }
    msg = {"role": "assistant", "content": record["text"].strip()}
    if include_reasoning_key:
        msg["reasoning"] = ""
    return msg


def to_row(record: dict, *, include_reasoning_key: bool = False, include_answer: bool = False) -> dict:
    row: dict = {
        "messages": [*prompt_messages(record), assistant_message(record, include_reasoning_key=include_reasoning_key)]
    }
    if include_answer:
        row["answer"] = str(record["answer"])
    return row


def _select_group_subset(replies: list[dict], max_group_size: int) -> list[dict]:
    """Keep a diverse, high-contrast subset of up to ``max_group_size`` replies: shortest correct, wrong/truncated
    failures (both short blunders and long ramblings), and longest correct."""
    if len(replies) <= max_group_size:
        return replies
    correct = sorted((r for r in replies if r["correct"]), key=lambda r: r["completion_tokens"])
    wrong = sorted((r for r in replies if not r["correct"]), key=lambda r: r["completion_tokens"])
    chosen: list[dict] = []
    seen_ids: set[int] = set()

    def take(item: dict) -> None:
        if id(item) not in seen_ids and len(chosen) < max_group_size:
            seen_ids.add(id(item))
            chosen.append(item)

    # Reserve up to ~35% of slots for wrong/truncated failures (shortest blunder + longest/truncated failure first).
    wrong_quota = min(len(wrong), max(1, max_group_size // 3)) if wrong else 0
    if wrong_quota:
        take(wrong[0])
        if wrong_quota > 1:
            take(wrong[-1])
        for item in wrong[1:-1]:
            if len(chosen) >= wrong_quota:
                break
            take(item)

    # Fill remaining slots across the full length spectrum of correct replies (always keeping shortest & longest).
    if correct:
        take(correct[0])
        take(correct[-1])
        remaining_slots = max_group_size - len(chosen)
        interior = correct[1:-1]
        if remaining_slots > 0 and interior:
            if len(interior) <= remaining_slots:
                for item in interior:
                    take(item)
            else:
                # Evenly spaced across lengths, slightly favoring the shorter end.
                for k in range(remaining_slots):
                    idx = round(k * (len(interior) - 1) / max(1, remaining_slots - 1))
                    take(interior[idx])
    for item in wrong:
        take(item)
    return chosen


def to_groups(
    records: list[dict],
    *,
    accuracy_floor: float = 0.5,
    discrete_reward: bool = False,
    require_failure_or_bucket_jump: bool = False,
    max_tokens: int | None = None,
    keep_truncated: bool = True,
    max_group_size: int | None = None,
    drop_prompt_leaks: bool = False,
) -> list[dict]:
    """Build offline GRPO groups keyed by ``(problem_id, mode)``.

    Wrong and (optionally) truncated completions receive reward ``0.0``; correct completions receive
    ``budget_reward(True, completion_tokens, accuracy_floor=accuracy_floor)``. For ``thinking: on``, truncated
    replies are kept only when ``max_tokens`` is set and ``completion_tokens > max_tokens``, so truncation at
    ``max_completion_length`` cuts cleanly inside the unfinished thought without injecting a synthetic closing tag.
    """
    has_on = any(r.get("mode") == "on" for r in records)
    by_key: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        if drop_prompt_leaks and has_prompt_leak(record):
            continue
        mode = record.get("mode", "off")
        if mode == "off" and record.get("thinking_tokens", 0) > 0:
            # A thinking-off reply that emitted `<channel|>` had its working split out; never feed the stub.
            continue
        if record["truncated"]:
            if not keep_truncated:
                continue
            # Only keep truncated rows that exceed max_tokens so Halo clips them cleanly without appending EOS.
            if max_tokens is None or record["completion_tokens"] <= max_tokens:
                continue
        elif max_tokens is not None and record["completion_tokens"] > max_tokens:
            continue
        by_key.setdefault((record["id"], mode), []).append(record)

    groups = []
    for key in sorted(by_key):
        # Deduplicate exact identical replies within a group.
        deduped: list[dict] = []
        seen_text: set[tuple[str, str]] = set()
        for r in by_key[key]:
            sig = (r.get("reasoning", ""), r.get("text", "").strip())
            if sig not in seen_text:
                seen_text.add(sig)
                deduped.append(r)
        if max_group_size is not None:
            deduped = _select_group_subset(deduped, max_group_size)
        rewards = [
            0.0
            if (r.get("mode", "off") == "on" and not r.get("truncated") and r.get("thinking_tokens", 0) == 0)
            else budget_reward(
                r["correct"], r["completion_tokens"], accuracy_floor=accuracy_floor, discrete=discrete_reward
            )
            for r in deduped
        ]
        if len(deduped) >= 2 and len(set(rewards)) > 1:
            if require_failure_or_bucket_jump and min(rewards) > 0.0 and (max(rewards) - min(rewards)) < 0.05:
                continue
            groups.append(
                {
                    "prompt": prompt_messages(deduped[0]),
                    "completions": [[assistant_message(r, include_reasoning_key=has_on)] for r in deduped],
                    "rewards": rewards,
                }
            )
    return groups


def stats(records: list[dict], chosen: dict[str, dict]) -> dict:
    """Coverage and length, overall and per (family, level): what the selection gained over an average
    correct sample."""

    def block(rows: list[dict], picked: list[dict]) -> dict:
        correct = [r["completion_tokens"] for r in rows if r["correct"]]
        return {
            "problems": len({(r["id"], r.get("mode", "off")) for r in rows}),
            "problems_with_a_correct_sample": len({(r["id"], r.get("mode", "off")) for r in rows if r["correct"]}),
            "problems_chosen": len(picked),
            "samples": len(rows),
            "samples_correct": len(correct),
            "mean_tokens_correct_samples": statistics.fmean(correct) if correct else None,
            "mean_tokens_chosen": statistics.fmean(r["completion_tokens"] for r in picked) if picked else None,
            "max_tokens_chosen": max((r["completion_tokens"] for r in picked), default=None),
            "chosen_per_source": dict(Counter(r["source"] for r in picked)),
        }

    out = block(records, list(chosen.values()))
    out["by_cell"] = {
        f"{family}-L{level}-{mode}": block(
            [r for r in records if (r["family"], r["level"], r.get("mode", "off")) == (family, level, mode)],
            [r for r in chosen.values() if (r["family"], r["level"], r.get("mode", "off")) == (family, level, mode)],
        )
        for family, level, mode in sorted({(r["family"], r["level"], r.get("mode", "off")) for r in records})
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--completions", nargs="+", required=True, help="run_eval.py output directories")
    ap.add_argument("--out", required=True, help="the SFT set to write, one JSON row per line")
    ap.add_argument(
        "--selection",
        default="shortest",
        choices=sorted(SELECTIONS),
        help="shortest: the shortest correct reply. reliable: the same, among the sources whose "
        "samples of the problem are all correct",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="sampling seeds to read from each directory. Every seed found when omitted",
    )
    ap.add_argument("--grpo-out", default=None, help="also write the offline GRPO set here, one group per line")
    ap.add_argument(
        "--accuracy-floor",
        type=float,
        default=0.5,
        help="minimum reward for a correct reply in offline GRPO (0.0 for pure budget_reward, 0.5 to prioritize accuracy)",
    )
    ap.add_argument(
        "--discrete-reward",
        action="store_true",
        help="score correct GRPO replies with exact discrete budget buckets so same-bucket length jitter is dropped",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="drop finished replies longer than this from both sets; truncated replies exceeding it stay in GRPO",
    )
    ap.add_argument("--max-group-size", type=int, default=None, help="cap completions per offline GRPO group")
    ap.add_argument("--no-keep-truncated", action="store_true", help="exclude truncated replies from offline GRPO")
    ap.add_argument("--drop-prompt-leaks", action="store_true", help="drop replies mentioning the stripped prompt")
    ap.add_argument(
        "--allow-public-train",
        action="store_true",
        help="allow verified public train items (gsm8k_train) alongside TRAIN_FAMILIES",
    )
    ap.add_argument(
        "--cross-mode-thinking",
        action="store_true",
        help="distill reliable shortest-correct thinking-off working into concise thinking-on rows (SFT and GRPO)",
    )
    ap.add_argument(
        "--include-answer",
        action="store_true",
        help="also store the gold `answer` column on SFT rows for Halo privileged-context self-distillation",
    )
    args = ap.parse_args()

    files = completion_files(args.completions, args.seeds)
    if not files:
        raise SystemExit(f"no completions_seed*.jsonl under {args.completions}")

    records = []
    dir_modes: dict[Path, str] = {}
    for f in files:
        with f.open(encoding="utf-8") as fh:
            batch = [{**json.loads(line), "source": f.parent.name} for line in fh]
        mode = dir_modes.setdefault(f.parent, detect_mode(f.parent, batch))
        for rec in batch:
            rec["mode"] = mode
            records.append(rec)

    fixed = set()
    for p in (HERE / "data").glob("*.jsonl"):
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                fixed.add(json.loads(line)["hash"])
    require_train_only(records, fixed, allow_public_train=args.allow_public_train)

    sft_pool = [
        r
        for r in records
        if (args.max_tokens is None or r["completion_tokens"] <= args.max_tokens)
        and (not args.drop_prompt_leaks or not has_prompt_leak(r))
        and not (r.get("mode", "off") == "off" and r.get("thinking_tokens", 0) > 0)
        and not (r.get("mode", "off") == "on" and r.get("thinking_tokens", 0) == 0)
    ]
    if args.cross_mode_thinking:
        off_chosen = SELECTIONS[args.selection]([r for r in sft_pool if r.get("mode", "off") == "off"])
        cross = make_cross_mode_thinking_records(list(off_chosen.values()))
        records = [*records, *cross]
        sft_pool = [*sft_pool, *cross]
    chosen = SELECTIONS[args.selection](sft_pool)
    has_on = any(r.get("mode") == "on" for r in chosen.values())

    def write(path: str, rows: list[dict]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n"
        )

    out = Path(args.out)
    write(args.out, [to_row(r, include_reasoning_key=has_on, include_answer=args.include_answer) for r in chosen.values()])
    summary = {
        "files": [f.as_posix() for f in files],
        "selection": args.selection,
        "seeds": args.seeds,
        "max_tokens": args.max_tokens,
        "drop_prompt_leaks": args.drop_prompt_leaks,
        **stats(records, chosen),
    }
    if args.grpo_out:
        groups = to_groups(
            records,
            accuracy_floor=args.accuracy_floor,
            discrete_reward=args.discrete_reward,
            max_tokens=args.max_tokens,
            keep_truncated=not args.no_keep_truncated,
            max_group_size=args.max_group_size,
            drop_prompt_leaks=args.drop_prompt_leaks,
        )
        write(args.grpo_out, groups)
        rewards = [reward for group in groups for reward in group["rewards"]]
        summary["grpo"] = {
            "groups": len(groups),
            "groups_thinking_on": sum(len(g["prompt"]) == 2 for g in groups),
            "groups_thinking_off": sum(len(g["prompt"]) == 1 for g in groups),
            "groups_with_zero_reward": sum(any(r == 0.0 for r in g["rewards"]) for g in groups),
            "replies": len(rewards),
            "replies_with_reward_zero": sum(r == 0.0 for r in rewards),
            "mean_reward": statistics.fmean(rewards) if rewards else None,
        }
    Path(f"{out}.stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("files", "by_cell")}, indent=1))


if __name__ == "__main__":
    main()
