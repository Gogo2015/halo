"""CPU tests for the generators and the scorer: python -m pytest brief/tests -q"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brief.build_sets import build  # noqa: E402
from brief.scoring import BUDGETS, extract_answer, is_correct, split_completion, summarize  # noqa: E402
from brief.tasks import EVAL_FAMILIES, FAMILIES, LEVELS, TRAIN_FAMILIES, _clue_holds, logic_order, make_items  # noqa: E402


def test_families_are_disjoint():
    assert not set(TRAIN_FAMILIES) & set(EVAL_FAMILIES)
    assert len(FAMILIES) == len(TRAIN_FAMILIES) + len(EVAL_FAMILIES)


def test_every_family_makes_scorable_items_at_every_level():
    for name, fn in FAMILIES.items():
        for level in LEVELS:
            rng = random.Random(f"t:{name}:{level}")
            for _ in range(50):
                question, answer, answer_type = fn(rng, level)
                assert question and answer, name
                # the gold answer, written the way the prompt asks, scores as correct
                assert is_correct(extract_answer(f"work...\nAnswer: {answer}"), answer, answer_type), (name, answer)
                assert not is_correct(extract_answer("Answer: zzz"), answer, answer_type), name


def test_generation_is_deterministic_and_sets_do_not_overlap():
    assert make_items(EVAL_FAMILIES, 5, 3) == make_items(EVAL_FAMILIES, 5, 3)
    sets = build()
    hashes = [i["hash"] for items in sets.values() for i in items]
    assert len(hashes) == len(set(hashes))
    assert {i["family"] for i in sets["eval_test"]} == set(EVAL_FAMILIES)
    assert {i["family"] for i in sets["infamily_test"]} == set(TRAIN_FAMILIES)
    train = make_items(TRAIN_FAMILIES, 4004, 5, exclude=set(hashes))
    assert not {i["hash"] for i in train} & set(hashes)


def test_logic_order_has_exactly_one_solution():
    import itertools
    import re

    for seed in range(40):
        rng = random.Random(seed)
        question, answer, _ = logic_order(rng, 1 + seed % 4)
        people = re.search(r"left to right: (.+?)\. ", question).group(1).split(", ")
        assert answer in people
        # replay the generator to get its clues, then count the orders that satisfy them
        rng = random.Random(seed)
        import brief.tasks as tasks

        captured = []
        original = tasks._clue_text
        tasks._clue_text = lambda clue: (captured.append(clue), original(clue))[1]
        try:
            logic_order(rng, 1 + seed % 4)
        finally:
            tasks._clue_text = original
        solutions = [perm for perm in itertools.permutations(people)
                     if all(_clue_holds(c, {p: i for i, p in enumerate(perm)}) for c in captured)]
        assert len(solutions) == 1, (seed, len(solutions))


def test_scoring_variants():
    assert is_correct(extract_answer("so\n**Answer:** 1,234."), "1234", "int")
    assert is_correct(extract_answer("Answer: 42 marbles"), "42", "int")
    assert not is_correct(extract_answer("Answer: 43"), "42", "int")
    assert is_correct(extract_answer("Answer: -7"), "-7", "int")
    assert is_correct(extract_answer("Answer: (3,-2)"), "(3, -2)", "coord")
    assert not is_correct(extract_answer("Answer: (3, 2)"), "(3, -2)", "coord")
    assert is_correct(extract_answer("Answer: 7:05"), "07:05", "time")
    assert is_correct(extract_answer("Answer: `2027-03-09`"), "2027-03-09", "date")
    assert is_correct(extract_answer("Answer: tuesday."), "Tuesday", "str")
    assert is_correct(extract_answer("Answer: 0102"), "0102", "str")
    assert not is_correct(extract_answer("Answer: 102"), "0102", "str")
    assert extract_answer("no final line") is None
    assert is_correct(extract_answer("Answer: 5\nlater\nAnswer: 6"), "6", "int")


def test_budget_metric():
    rows = [
        {"correct": True, "completion_tokens": 50, "thinking_tokens": 10, "truncated": False, "family": "a", "level": 1},
        {"correct": True, "completion_tokens": 600, "thinking_tokens": 500, "truncated": False, "family": "a", "level": 2},
        {"correct": False, "completion_tokens": 30, "thinking_tokens": 0, "truncated": False, "family": "b", "level": 1},
        {"correct": True, "completion_tokens": 5000, "thinking_tokens": 4000, "truncated": True, "family": "b", "level": 2},
    ]
    s = summarize(rows)
    assert s["accuracy"] == 0.75
    assert s["acc_at"][64] == 0.25 and s["acc_at"][512] == 0.25 and s["acc_at"][1024] == 0.5 and s["acc_at"][2048] == 0.5
    assert abs(s["budget_avg_acc"] - sum(s["acc_at"].values()) / len(BUDGETS)) < 1e-12
    assert s["by_family"]["a"]["accuracy"] == 1.0


def test_split_completion_keeps_unfinished_reasoning_out_of_the_reply():
    eos, opened, closed = {1, 2}, 7, 8
    # closed reasoning, then a reply, then the end token and padding
    assert split_completion([7, 5, 5, 8, 9, 9, 1, 0, 0], eos, opened, closed) == ([7, 5, 5, 8], [9, 9], False)
    # reasoning that never closes is all reasoning, and the row is truncated
    assert split_completion([7, 5, 5, 5], eos, opened, closed) == ([7, 5, 5, 5], [], True)
    # no reasoning at all: thinking off
    assert split_completion([9, 9, 2], eos, opened, closed) == ([], [9, 9], False)
    # a reply cut at the cap keeps its text and is marked truncated
    assert split_completion([7, 8, 9, 9], eos, opened, closed) == ([7, 8], [9, 9], True)
    # a tokenizer without the channel tokens
    assert split_completion([9, 9, 1], eos, None, None) == ([], [9, 9], False)


def test_levels_past_the_fixed_ones_make_longer_scorable_items():
    chains = {name: FAMILIES[name] for name in ("schedule", "grid_walk", "ledger", "seq_next")}
    items = make_items(chains, 9, 2, levels=(4, 12))
    assert {i["level"] for i in items} == {4, 12}
    for name in chains:
        short, long = ([i for i in items if i["family"] == name and i["level"] == lv] for lv in (4, 12))
        assert all(is_correct(extract_answer(f"Answer: {i['answer']}"), i["answer"], i["answer_type"]) for i in long)
        if name != "seq_next":  # its rule stays one line; only the index asked for grows
            assert min(len(i["prompt"]) for i in long) > max(len(i["prompt"]) for i in short), name
    # the default is the fixed levels, so the committed sets do not move
    assert make_items(chains, 9, 2) == make_items(chains, 9, 2, levels=LEVELS)
