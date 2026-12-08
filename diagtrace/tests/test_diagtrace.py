"""Unit tests for diagtrace generators, deterministic solvers, grading, split disjointness, and eval plumbing."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from diagtrace.dataset import assert_disjoint_splits, build_split_items, to_grpo_group_row, to_sft_row
from diagtrace.draw import HEIGHT, WIDTH
from diagtrace.generators import FAMILIES, generate_item
from diagtrace.grading import extract_answer_with_format, grade_prediction


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("ood", [False, True])
def test_generator_is_deterministic_and_dimensions_align_to_28px(family: str, ood: bool):
    a = generate_item(family, 42, ood=ood)
    b = generate_item(family, 42, ood=ood)
    assert a.spec_hash == b.spec_hash
    assert a.answer == b.answer
    assert a.trace == b.trace
    assert a.image.size == (WIDTH, HEIGHT)
    assert WIDTH % 28 == 0 and HEIGHT % 28 == 0
    assert grade_prediction(a.trace, a.answer, family).correct


def test_splits_have_zero_overlap_in_spec_hash_and_item_id():
    splits = {
        "train_sft": build_split_items("train_sft", count=80),
        "train_grpo": build_split_items("train_grpo", count=40),
        "eval_dev": build_split_items("eval_dev", count=40),
        "eval_test": build_split_items("eval_test", count=40),
    }
    counts = assert_disjoint_splits(splits)
    assert counts == {"train_sft": 80, "train_grpo": 40, "eval_dev": 40, "eval_test": 40}


def test_eval_fast_has_48_balanced_items():
    items = build_split_items("eval_fast")
    assert len(items) == 48
    assert sum(item.ood for item in items) == 12
    for fam in FAMILIES:
        assert sum(item.family == fam for item in items) == 12


@pytest.mark.parametrize(
    ("text", "gold", "family", "expected"),
    [
        ("Step 1...\nFinal answer: -17", "-17", "flowchart", True),
        ("<|start|>assistant to=user<|message|>Work...\nFinal answer: **42**.", "42", "dag_path", True),
        ("Trace...\nFinal answer: `SYNC`", "SYNC", "fsm", True),
        ("Y2=1, Y1=0, Y0=1\nFinal answer: 101", "101", "circuit", True),
        ("Y2=1, Y1=0, Y0=1\nFinal answer: 1 0 1", "101", "circuit", True),
        ("No marker here, maybe 99", "99", "flowchart", True),
        ("Final answer: 110", "101", "circuit", False),
        ("Final answer: S2", "S3", "fsm", False),
    ],
)
def test_grading_handles_formats_and_muse_glimmer_headers(text: str, gold: str, family: str, expected: bool):
    res = grade_prediction(text, gold, family)
    assert res.correct is expected


def test_extract_answer_tracks_format_flag():
    ans, fmt = extract_answer_with_format("Thinking...\nFinal answer: 27", "flowchart")
    assert ans == "27" and fmt is True
    ans2, fmt2 = extract_answer_with_format("So the result is 27.", "flowchart")
    assert ans2 == "27" and fmt2 is False


def test_sft_and_grpo_row_schemas_match_halo_vlm_contract():
    item = generate_item("circuit", 7, ood=False)
    sft = to_sft_row(item)
    assert sft["messages"][0]["role"] == "system"
    assert "Reasoning strength: low." in sft["messages"][0]["content"][0]["text"]
    assert sft["messages"][1]["role"] == "user"
    assert sft["messages"][1]["content"][0] == {"type": "image"}
    assert sft["messages"][2]["role"] == "assistant"
    assert sft["messages"][2]["reasoning_content"]
    assert sft["messages"][2]["content"][0]["text"] == f"Final answer: {item.answer}"
    assert len(sft["images"]) == 1 and sft["images"][0]["bytes"].startswith(b"\x89PNG")

    grp = to_grpo_group_row(
        item,
        [{"reasoning": "trace", "text": f"Final answer: {item.answer}"}, "Wrong\nFinal answer: 000"],
        [1.0, 0.0],
    )
    assert grp["prompt"][0]["role"] == "system"
    assert grp["prompt"][1]["content"][0] == {"type": "image"}
    assert len(grp["completions"]) == 2
    assert grp["completions"][0][0]["reasoning_content"] == "trace"
    assert grp["rewards"] == [1.0, 0.0]


def test_run_eval_cli_mock_backend(tmp_path: Path):
    out = tmp_path / "mock_eval.json"
    repo = Path(__file__).resolve().parent.parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(repo / "diagtrace" / "run_eval.py"),
            "--backend",
            "mock",
            "--set",
            "eval_fast",
            "--limit",
            "16",
            "--seeds",
            "0,1",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["n_items"] == 16
    assert payload["n_seeds"] == 2
    assert out.exists() and out.with_suffix(".predictions.jsonl").exists()
