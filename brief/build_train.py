"""Build the SFT set from sampled completions: per problem, one short correct reply.

    python brief/build_train.py --completions <dir> [<dir> ...] --out <file.jsonl> [--selection reliable]
                                [--seeds 0 1]

Each ``<dir>`` is one output directory of brief/run_eval.py run on fresh train-family items, with one
``completions_seed*.jsonl`` per sampling seed. A directory holds the samples of one system prompt, and is the
``source`` of its records. A row of the SFT set is the problem as the user turn and the
chosen reply as the assistant turn, with no system prompt: the tuned model should be short without being asked.
Statistics go to ``<file>.stats.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brief.tasks import TRAIN_FAMILIES  # noqa: E402

HERE = Path(__file__).resolve().parent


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


def to_row(record: dict) -> dict:
    return {
        "messages": [
            {"role": "user", "content": record["prompt"]},
            {"role": "assistant", "content": record["text"].strip()},
        ]
    }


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
    args = ap.parse_args()

    files = completion_files(args.completions, args.seeds)
    if not files:
        raise SystemExit(f"no completions_seed*.jsonl under {args.completions}")
    records = [{**json.loads(line), "source": f.parent.name} for f in files for line in f.open(encoding="utf-8")]
    fixed = {json.loads(line)["hash"] for p in (HERE / "data").glob("*.jsonl") for line in p.open(encoding="utf-8")}
    require_train_only(records, fixed)

    chosen = SELECTIONS[args.selection](records)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(to_row(r), ensure_ascii=False) + "\n" for r in chosen.values()),
        encoding="utf-8",
        newline="\n",
    )
    summary = {
        "files": [f.as_posix() for f in files],
        "selection": args.selection,
        "seeds": args.seeds,
        **stats(records, chosen),
    }
    Path(f"{out}.stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("files", "by_cell")}, indent=1))


if __name__ == "__main__":
    main()
