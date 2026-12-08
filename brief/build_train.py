"""Build the training sets from sampled completions: for SFT one short correct reply per problem, and for
offline GRPO every sampled reply of a problem with its reward.

    python brief/build_train.py --completions <dir> [<dir> ...] --out <file.jsonl> [--selection reliable]
                                [--seeds 0 1] [--grpo-out <file.jsonl>] [--max-tokens 1024] [--answer-only]

Each ``<dir>`` is one output directory of brief/run_eval.py run on fresh train-family items, with one
``completions_seed*.jsonl`` per sampling seed. A directory holds the samples of one system prompt, and is the
``source`` of its records. A row of the SFT set is the problem as the user turn and the
chosen reply as the assistant turn, with no system prompt: the tuned model should be short without being asked.
A gpt-oss reply keeps its reasoning as the turn's ``thinking``, which the model's template writes as the
analysis channel. With ``--answer-only`` its final channel keeps only the answer line where the analysis
already holds that answer. A row of the GRPO set is one problem: ``prompt``, the ``completions`` sampled for it and their
``rewards`` (``budget_reward`` in brief/scoring.py). Statistics go to ``<file>.stats.json``.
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
from brief.tasks import TRAIN_FAMILIES  # noqa: E402

HERE = Path(__file__).resolve().parent
# What run_eval.py keeps as the reasoning of a gpt-oss reply written the usual way: one analysis message, then
# the header of the final channel.
HARMONY_REPLY = re.compile(
    r"<\|channel\|>analysis<\|message\|>(.*)<\|end\|><\|start\|>assistant<\|channel\|>final<\|message\|>", re.DOTALL
)
PROMPT_LEAK_RE = re.compile(
    r"system prompt|instruction says|as few tokens|no explanation|calculations you need|"
    r"essential steps|compact inline|absolute minimum tokens|bare inline math|stop thinking as soon",
    re.IGNORECASE,
)


def has_prompt_leak(record: dict) -> bool:
    """Whether a reply quotes or refers to the stripped sampling system prompt."""
    return bool(
        PROMPT_LEAK_RE.search(record.get("text", ""))
        or PROMPT_LEAK_RE.search(record.get("analysis") or record.get("reasoning", ""))
    )


def harmony_analysis(reasoning: str) -> str | None:
    """The analysis text of a gpt-oss reply, or None when the reply has another shape: a tool call, a
    commentary message, a second analysis message, or a reply cut before its final channel."""
    match = HARMONY_REPLY.fullmatch(reasoning)
    return match.group(1) if match and "<|" not in match.group(1) else None


def with_analysis(records: list[dict]) -> list[dict]:
    """gpt-oss records with their ``analysis`` text. A reply of another shape cannot be written back as a
    training row, so it is marked ``off_format`` and counts as wrong. Records of a model that keeps no
    channel headers are returned as they are."""
    if not any("<|channel|>" in r["reasoning"] for r in records):
        return records
    out = []
    for record in records:
        analysis = harmony_analysis(record["reasoning"])
        off_format = analysis is None
        out.append(
            {**record, "analysis": analysis, "off_format": off_format, "correct": record["correct"] and not off_format}
        )
    return out


_ANSWER_LINE = re.compile(r"^.*answer\s*:.*$", re.IGNORECASE | re.MULTILINE)


def analysis_holds_answer(analysis: str, predicted: str, answer_type: str | None = None) -> bool:
    """Whether ``analysis`` already contains ``predicted`` (allowing trivial formatting differences such as commas
    in integers, case in weekdays/names, whitespace in coordinates, or leading zeros in times/dates)."""
    if not analysis or not predicted:
        return False
    if predicted in analysis or predicted.lower() in analysis.lower():
        return True
    if answer_type == "int" or re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", predicted):
        bare = predicted.replace(",", "")
        if bare and bare in analysis.replace(",", ""):
            return True
    if answer_type == "coord" or "(" in predicted:
        compact = re.sub(r"\s+", "", predicted)
        if compact and compact in re.sub(r"\s+", "", analysis):
            return True
    if answer_type == "time" or re.fullmatch(r"\d{2}:\d{2}", predicted):
        unpadded = predicted.lstrip("0") or "0"
        if unpadded.startswith(":"):
            unpadded = "0" + unpadded
        if unpadded in analysis:
            return True
    if answer_type == "date" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", predicted):
        y, m, d = predicted.split("-")
        if f"{y}-{int(m)}-{int(d)}" in analysis:
            return True
    return False


def with_answer_only(records: list[dict], count_tokens) -> list[dict]:
    """gpt-oss records whose final channel keeps only its last answer line. A record changes only where its
    analysis already holds the answer the line gives: there the lines above it repeat working the analysis did.
    Its ``completion_tokens`` becomes the reasoning plus that line, counted by ``count_tokens``."""
    out = []
    for record in records:
        lines = _ANSWER_LINE.findall(record["text"])
        line = lines[-1].strip() if lines else None
        repeats = bool(
            line
            and record.get("analysis")
            and record.get("predicted")
            and analysis_holds_answer(record["analysis"], record["predicted"], record.get("answer_type"))
        )
        if repeats and line != record["text"]:
            tokens = record["thinking_tokens"] + count_tokens(line)
            out.append({**record, "text": line, "completion_tokens": tokens, "final_trimmed": True})
        else:
            out.append(record)
    return out


def select_shortest(
    records: list[dict], *, max_tokens: int | None = None, drop_prompt_leaks: bool = False
) -> dict[str, dict]:
    """The correct record with the fewest completion tokens for each problem id. A problem with no correct
    record is left out. Ties go to the record seen first."""
    best: dict[str, dict] = {}
    for record in records:
        if not record["correct"]:
            continue
        if max_tokens is not None and record["completion_tokens"] > max_tokens:
            continue
        if drop_prompt_leaks and has_prompt_leak(record):
            continue
        held = best.get(record["id"])
        if held is None or record["completion_tokens"] < held["completion_tokens"]:
            best[record["id"]] = record
    return best


def select_reliable(
    records: list[dict], *, max_tokens: int | None = None, drop_prompt_leaks: bool = False
) -> dict[str, dict]:
    """Like ``select_shortest``, but a source's replies to a problem count only when every one of its samples
    of that problem (regardless of length) is correct. A terse reply that was right by luck is left to a source
    that shows more working, and a problem no source got right every time is left out."""
    failed = {(r["id"], r["source"]) for r in records if not r["correct"]}
    return select_shortest(
        [r for r in records if (r["id"], r["source"]) not in failed],
        max_tokens=max_tokens,
        drop_prompt_leaks=drop_prompt_leaks,
    )


SELECTIONS = {"shortest": select_shortest, "reliable": select_reliable}


def completion_files(directories: list[str], seeds: list[int] | None) -> list[Path]:
    """The ``completions_seed<n>.jsonl`` files of the directories, all of them or only the seeds named."""
    return sorted(
        f
        for d in directories
        for f in Path(d).glob("completions_seed*.jsonl")
        if seeds is None or int(f.stem.removeprefix("completions_seed")) in seeds
    )


def require_train_only(records: list[dict], fixed_hashes: set[str]) -> None:
    """Raise when a record is from an eval family or repeats a prompt of a fixed set."""
    for record in records:
        if record["family"] not in TRAIN_FAMILIES:
            raise ValueError(f"{record['id']}: family {record['family']} is not a train family")
        if hashlib.sha256(record["prompt"].encode()).hexdigest()[:16] in fixed_hashes:
            raise ValueError(f"{record['id']}: its prompt is in a fixed eval set")


def assistant_message(record: dict) -> dict:
    """The reply as an assistant turn. Every turn of one set holds the same keys in the same order."""
    if "analysis" in record:
        return {"role": "assistant", "content": record["text"], "thinking": record["analysis"]}
    return {"role": "assistant", "content": record["text"].strip()}


def to_row(record: dict, *, include_answer: bool = False) -> dict:
    row: dict = {"messages": [{"role": "user", "content": record["prompt"]}, assistant_message(record)]}
    if include_answer:
        row["answer"] = str(record["answer"])
    return row


def _select_group_subset(replies: list[dict], max_group_size: int) -> list[dict]:
    """Keep a diverse, high-contrast subset of up to ``max_group_size`` replies: wrong failures (shortest blunder
    and longest error first) plus shortest, longest, and evenly-spaced correct replies."""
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

    wrong_quota = min(len(wrong), max(1, max_group_size // 3)) if wrong else 0
    if wrong_quota:
        take(wrong[0])
        if wrong_quota > 1:
            take(wrong[-1])
        for item in wrong[1:-1]:
            if len(chosen) >= wrong_quota:
                break
            take(item)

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
                for k in range(remaining_slots):
                    idx = round(k * (len(interior) - 1) / max(1, remaining_slots - 1))
                    take(interior[idx])
    for item in wrong:
        take(item)
    return chosen


def to_groups(
    records: list[dict],
    max_tokens: int | None,
    *,
    accuracy_floor: float = 0.0,
    discrete_reward: bool = False,
    max_group_size: int | None = None,
    drop_prompt_leaks: bool = False,
    dedupe: bool = False,
    min_reward_spread: float = 0.0,
) -> list[dict]:
    """One offline GRPO row per problem: its finished replies of at most ``max_tokens`` tokens, each with its
    reward. A problem whose replies all earn the same reward is left out, as its advantages are all zero."""
    by_problem: dict[str, list[dict]] = {}
    for record in records:
        fits = max_tokens is None or record["completion_tokens"] <= max_tokens
        if fits and not record["truncated"] and not record.get("off_format"):
            if drop_prompt_leaks and has_prompt_leak(record):
                continue
            by_problem.setdefault(record["id"], []).append(record)
    groups = []
    for replies in by_problem.values():
        if dedupe:
            unique: list[dict] = []
            seen: set[tuple[str, str, bool]] = set()
            for r in replies:
                sig = (r.get("analysis") or "", r["text"].strip(), bool(r["correct"]))
                if sig not in seen:
                    seen.add(sig)
                    unique.append(r)
            replies = unique
        if max_group_size is not None:
            replies = _select_group_subset(replies, max_group_size)
        rewards = [
            budget_reward(
                r["correct"],
                r["completion_tokens"],
                accuracy_floor=accuracy_floor,
                discrete=discrete_reward,
            )
            for r in replies
        ]
        if len(replies) >= 2 and len(set(rewards)) > 1:
            if min_reward_spread > 0.0 and min(rewards) > 0.0 and (max(rewards) - min(rewards)) < min_reward_spread:
                continue
            groups.append(
                {
                    "prompt": [{"role": "user", "content": replies[0]["prompt"]}],
                    "completions": [[assistant_message(r)] for r in replies],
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
            "problems": len({r["id"] for r in rows}),
            "problems_with_a_correct_sample": len({r["id"] for r in rows if r["correct"]}),
            "problems_chosen": len(picked),
            "samples": len(rows),
            "samples_correct": len(correct),
            "samples_off_format": sum(bool(r.get("off_format")) for r in rows),
            "samples_with_final_trimmed": sum(bool(r.get("final_trimmed")) for r in rows),
            "mean_tokens_correct_samples": statistics.fmean(correct) if correct else None,
            "mean_tokens_chosen": statistics.fmean(r["completion_tokens"] for r in picked) if picked else None,
            "max_tokens_chosen": max((r["completion_tokens"] for r in picked), default=None),
            "chosen_per_source": dict(Counter(r["source"] for r in picked)),
        }

    out = block(records, list(chosen.values()))
    out["by_cell"] = {
        f"{family}-L{level}": block(
            [r for r in records if (r["family"], r["level"]) == (family, level)],
            [r for r in chosen.values() if (r["family"], r["level"]) == (family, level)],
        )
        for family, level in sorted({(r["family"], r["level"]) for r in records})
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
    ap.add_argument("--grpo-out", default=None, help="also write the offline GRPO set here, one problem per line")
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="leave a reply longer than this out of both sets. No limit when omitted",
    )
    ap.add_argument(
        "--tokenizer", default="openai/gpt-oss-20b", help="Hub ID of the tokenizer --answer-only counts with"
    )
    ap.add_argument(
        "--answer-only",
        action="store_true",
        help="gpt-oss: keep only the answer line of a final channel whose analysis already holds the answer",
    )
    ap.add_argument(
        "--include-answer",
        action="store_true",
        help="also store the gold `answer` column on SFT rows for Halo privileged-context self-distillation",
    )
    ap.add_argument("--drop-prompt-leaks", action="store_true", help="drop replies mentioning the stripped prompt")
    ap.add_argument(
        "--accuracy-floor",
        type=float,
        default=0.0,
        help="minimum reward for a correct reply in offline GRPO (0.0 for pure budget_reward, 0.55 to protect accuracy)",
    )
    ap.add_argument(
        "--discrete-reward",
        action="store_true",
        help="score correct GRPO replies with exact discrete budget steps",
    )
    ap.add_argument("--max-group-size", type=int, default=None, help="cap completions per offline GRPO group")
    ap.add_argument("--dedupe", action="store_true", help="deduplicate identical replies within each GRPO group")
    ap.add_argument(
        "--min-reward-spread",
        type=float,
        default=0.0,
        help="drop all-positive GRPO groups whose reward spread is smaller than this",
    )
    args = ap.parse_args()

    files = completion_files(args.completions, args.seeds)
    if not files:
        raise SystemExit(f"no completions_seed*.jsonl under {args.completions}")
    records = [{**json.loads(line), "source": f.parent.name} for f in files for line in f.open(encoding="utf-8")]
    fixed = {json.loads(line)["hash"] for p in (HERE / "data").glob("*.jsonl") for line in p.open(encoding="utf-8")}
    require_train_only(records, fixed)
    records = with_analysis(records)
    if args.answer_only:
        from tokenizers import Tokenizer  # noqa: PLC0415 - only this option needs the tokenizer

        tokenizer = Tokenizer.from_pretrained(args.tokenizer)
        records = with_answer_only(records, lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids))

    def write(path: str, rows: list[dict]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n"
        )

    # Check source reliability across ALL samples first, then apply max_tokens/prompt-leak filtering.
    chosen = SELECTIONS[args.selection](
        records, max_tokens=args.max_tokens, drop_prompt_leaks=args.drop_prompt_leaks
    )
    out = Path(args.out)
    write(args.out, [to_row(r, include_answer=args.include_answer) for r in chosen.values()])
    summary = {
        "files": [f.as_posix() for f in files],
        "selection": args.selection,
        "seeds": args.seeds,
        "max_tokens": args.max_tokens,
        "answer_only": args.answer_only,
        "include_answer": args.include_answer,
        "drop_prompt_leaks": args.drop_prompt_leaks,
        **stats(records, chosen),
    }
    if args.grpo_out:
        groups = to_groups(
            records,
            args.max_tokens,
            accuracy_floor=args.accuracy_floor,
            discrete_reward=args.discrete_reward,
            max_group_size=args.max_group_size,
            drop_prompt_leaks=args.drop_prompt_leaks,
            dedupe=args.dedupe,
            min_reward_spread=args.min_reward_spread,
        )
        write(args.grpo_out, groups)
        rewards = [reward for group in groups for reward in group["rewards"]]
        positive = [r for r in rewards if r > 0]
        summary["grpo"] = {
            "problems": len(groups),
            "groups_all_positive": sum(all(r > 0 for r in g["rewards"]) for g in groups),
            "groups_with_zero_reward": sum(any(r == 0 for r in g["rewards"]) for g in groups),
            "replies": len(rewards),
            "replies_with_reward_zero": sum(reward == 0 for reward in rewards),
            "mean_reward": statistics.fmean(rewards) if rewards else None,
            "min_positive_reward": min(positive) if positive else None,
            "accuracy_floor": args.accuracy_floor,
        }
    Path(f"{out}.stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("files", "by_cell")}, indent=1))


if __name__ == "__main__":
    main()
