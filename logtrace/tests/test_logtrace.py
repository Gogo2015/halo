"""Unit tests for LogTrace generators, split disjointness, grading, and SFT row format."""

from __future__ import annotations

import pytest

from logtrace.dataset import assert_disjoint_splits, build_split_items, to_sft_row
from logtrace.generators import FAMILIES, generate_item
from logtrace.grading import grade_prediction


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("ood", [False, True])
def test_generator_and_gold_grading(family: str, ood: bool) -> None:
    item = generate_item(family, 12345, ood=ood)
    assert item.family == family
    assert item.ood == ood
    res = grade_prediction(item.trace, item.answer, family)
    assert res.correct and res.formatted
    row = to_sft_row(item)
    assert len(row["messages"]) == 2
    assert row["messages"][1]["reasoning_content"]
    assert row["messages"][1]["content"].startswith("Final answer:")


def test_disjoint_full_splits() -> None:
    splits = {
        "train_sft": build_split_items("train_sft", count=400),
        "train_grpo": build_split_items("train_grpo", count=200),
        "eval_dev": build_split_items("eval_dev"),
        "eval_test": build_split_items("eval_test"),
    }
    counts = assert_disjoint_splits(splits)
    assert counts["eval_dev"] == 200
    assert counts["eval_test"] == 400
    assert sum(it.ood for it in splits["eval_test"]) == 100
    assert sum(it.ood for it in splits["train_sft"]) == 0
