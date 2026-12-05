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


def with_answer_only(records: list[dict], count_tokens) -> list[dict]:
    """gpt-oss records whose final channel keeps only its last answer line. A record changes only where its
    analysis already holds the answer the line gives: there the lines above it repeat working the analysis did.
    Its ``completion_tokens`` becomes the reasoning plus that line, counted by ``count_tokens``."""
    out = []
    for record in records:
        lines = _ANSWER_LINE.findall(record["text"])
        line = lines[-1].strip() if lines else None
        repeats = line and record.get("analysis") and record["predicted"] and record["predicted"] in record["analysis"]
        if repeats and line != record["text"]:
            tokens = record["thinking_tokens"] + count_tokens(line)
            out.append({**record, "text": line, "completion_tokens": tokens, "final_trimmed": True})
        else:
            out.append(record)
    return out


def select_shortest(records: list[dict]) -> dict[str, dict]:
    """The correct record with the fewest completion tokens for each problem id. A problem with no correct
    record is left out. Ties go to the record seen first."""
    best: dict[str, dict] = {}
    for record in records:
        if not record["correct"]:
            continue
        held = best.get(record["id"])
        if held is None or record["completion_tokens"] < held["completion_tokens"]:
            best[record["id"]] = record
    return best


def select_reliable(records: list[dict]) -> dict[str, dict]:
    """Like ``select_shortest``, but a source's replies to a problem count only when every one of its samples
    of that problem is correct. A terse reply that was right by luck is left to a source that shows more
    working, and a problem no source got right every time is left out."""
    failed = {(r["id"], r["source"]) for r in records if not r["correct"]}
    return select_shortest([r for r in records if (r["id"], r["source"]) not in failed])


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


def to_row(record: dict) -> dict:
    return {"messages": [{"role": "user", "content": record["prompt"]}, assistant_message(record)]}


def to_groups(records: list[dict], max_tokens: int | None) -> list[dict]:
    """One offline GRPO row per problem: its finished replies of at most ``max_tokens`` tokens, each with its
    reward. A problem whose replies all earn the same reward is left out, as its advantages are all zero."""
    by_problem: dict[str, list[dict]] = {}
    for record in records:
        fits = max_tokens is None or record["completion_tokens"] <= max_tokens
        if fits and not record["truncated"] and not record.get("off_format"):
            by_problem.setdefault(record["id"], []).append(record)
    groups = []
    for replies in by_problem.values():
        rewards = [budget_reward(r["correct"], r["completion_tokens"]) for r in replies]
        if len(set(rewards)) > 1:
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

    short_enough = [r for r in records if args.max_tokens is None or r["completion_tokens"] <= args.max_tokens]
    chosen = SELECTIONS[args.selection](short_enough)
    out = Path(args.out)
    write(args.out, [to_row(r) for r in chosen.values()])
    summary = {
        "files": [f.as_posix() for f in files],
        "selection": args.selection,
        "seeds": args.seeds,
        "max_tokens": args.max_tokens,
        "answer_only": args.answer_only,
        **stats(records, chosen),
    }
    if args.grpo_out:
        groups = to_groups(records, args.max_tokens)
        write(args.grpo_out, groups)
        rewards = [reward for group in groups for reward in group["rewards"]]
        summary["grpo"] = {
            "problems": len(groups),
            "replies": len(rewards),
            "replies_with_reward_zero": sum(reward == 0 for reward in rewards),
            "mean_reward": statistics.fmean(rewards) if rewards else None,
        }
    Path(f"{out}.stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("files", "by_cell")}, indent=1))


if __name__ == "__main__":
    main()
