"""CPU tests for the generators and the scorer: python -m pytest brief/tests -q"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brief.build_sets import build  # noqa: E402
from brief.build_train import require_train_only, select_reliable, select_shortest, to_row  # noqa: E402
from brief.compare import item_scores, paired_difference  # noqa: E402
from brief.regress import (  # noqa: E402
    INSTRUCTIONS,
    TOOLS,
    chosen_letter,
    instruction_items,
    last_number,
    passes,
    tool_items,
)
from brief.run_eval import load_items  # noqa: E402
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
    assert extract_answer("work\nAnswer: ") is None  # a reply cut at the cap right after the marker
    assert extract_answer("Answer: 5\nAnswer: ") is None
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


def test_ids_keep_only_the_named_items_and_refuse_an_unknown_one():
    args = argparse.Namespace(fresh_seed=None, set="eval_dev", limit=0, ids=None)
    every = load_items(args)
    args.ids = [every[5]["id"], every[0]["id"]]
    assert load_items(args) == [every[0], every[5]]
    args.ids = ["no-such-item"]
    with pytest.raises(SystemExit):
        load_items(args)


def _sample(item_id, tokens, correct, family="arith_chain", prompt="p", source="terse"):
    return {"id": item_id, "family": family, "level": 1, "prompt": prompt, "text": f" reply {tokens}\n",
            "completion_tokens": tokens, "correct": correct, "source": source}


def test_selection_keeps_the_shortest_correct_reply_and_drops_unsolved_problems():
    records = [_sample("a", 300, True), _sample("a", 90, False), _sample("a", 120, True), _sample("a", 200, True),
               _sample("b", 40, False), _sample("b", 50, False)]
    chosen = select_shortest(records)
    assert set(chosen) == {"a"}  # "b" has no correct sample, and a shorter wrong reply never wins
    assert chosen["a"]["completion_tokens"] == 120
    assert to_row(chosen["a"]) == {"messages": [{"role": "user", "content": "p"},
                                                {"role": "assistant", "content": "reply 120"}]}


def test_reliable_selection_skips_a_source_that_missed_the_problem_once():
    records = [
        # terse was right both times: its shorter reply wins over the longer source
        _sample("a", 40, True), _sample("a", 50, True), _sample("a", 200, True, source="long"),
        # terse was right once and wrong once: the reply comes from the source that was right every time
        _sample("b", 30, True), _sample("b", 35, False),
        _sample("b", 180, True, source="long"), _sample("b", 150, True, source="long"),
        # no source was right every time: the problem is left out
        _sample("c", 30, True), _sample("c", 30, False),
        _sample("c", 90, False, source="long"), _sample("c", 95, True, source="long"),
    ]
    chosen = select_reliable(records)
    assert {k: (v["source"], v["completion_tokens"]) for k, v in chosen.items()} == {"a": ("terse", 40),
                                                                                    "b": ("long", 150)}
    assert select_shortest(records)["b"]["completion_tokens"] == 30  # the rule it replaces keeps the lucky one


def test_training_records_from_the_eval_are_refused():
    eval_family = next(iter(EVAL_FAMILIES))
    fixed_item = build()["infamily_test"][0]
    for bad in (_sample("x", 10, True, family=eval_family),
                _sample("y", 10, True, family=fixed_item["family"], prompt=fixed_item["prompt"])):
        try:
            require_train_only([bad], {fixed_item["hash"]})
        except ValueError:
            continue
        raise AssertionError(f"{bad['id']} was accepted")
    require_train_only([_sample("z", 10, True)], {fixed_item["hash"]})


def test_training_template_renders_a_row_as_the_thinking_off_prompt_plus_the_reply():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it")
    except OSError:
        pytest.skip("the Gemma 4 tokenizer is not reachable")
    user = {"role": "user", "content": "What is 2+2?\n\nFinish with a last line of the form `Answer: <value>`."}
    reply = "2+2=4\n\nAnswer: 4"
    prompt = tok.apply_chat_template([user], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    template = Path(__file__).resolve().parents[1] / "templates" / "gemma4-thinking-off-sft.jinja"
    tok.chat_template = template.read_text(encoding="utf-8")
    row = tok.apply_chat_template([user, {"role": "assistant", "content": reply}], tokenize=False)
    assert row == prompt + reply + "<turn|>\n"
    assert tok.apply_chat_template([user], tokenize=False, add_generation_prompt=True) == prompt


def test_regression_answers_are_read_from_ordinary_prose():
    assert last_number("She pays 3 * $1,250 = $3,750.\n\nSo the total is **$3,750**.") == 3750
    assert last_number("no figure here") is None
    assert chosen_letter("Photosynthesis needs light, so the answer is **C**.") == "C"
    assert chosen_letter("**B. Paris**\n\nA capital is the seat of government.") == "B"
    assert chosen_letter("D) all of the above") == "D"
    assert chosen_letter("A common mistake is to pick the first one. The answer is (B).") == "B"
    assert chosen_letter("It depends on the context.") is None


def test_regression_checks_fail_a_terse_reply_and_pass_one_that_follows_the_instruction():
    items = {i["check"]: i for i in instruction_items()}
    assert set(items) == set(INSTRUCTIONS)
    good = {
        "min_words": " ".join(["word"] * 150),
        "paragraphs": "One.\n\nTwo.\n\nThree.",
        "numbered": "1. a\n2. b\n3. c\n4. d\n5. e",
        "json": '```json\n{"title": "t", "summary": "s", "keywords": ["a", "b", "c"]}\n```',
        "uppercase": " ".join(["WATER"] * 40) + ".",
        "ending": "Rain falls, rivers carry it to the sea, and it rises again. That is all.",
    }
    bad = {
        "min_words": " ".join(["word"] * 149),
        "paragraphs": "One.\n\nTwo.",
        "numbered": "1. a\n2. b\n3. c\n4. d",
        "json": '{"title": "t", "summary": "s", "keywords": ["a", "b"]}',
        "uppercase": " ".join(["Water"] * 40),
        "ending": "Rain falls and rises again. That is all, more or less.",
    }
    for kind in good:
        assert passes(items[kind], good[kind], good[kind]) is True, kind
        assert passes(items[kind], bad[kind], bad[kind]) is False, kind
    assert passes(items["open"], "anything", "anything") is None


def test_regression_tool_call_needs_the_right_tool_and_arguments():
    item = tool_items()[0]  # weather in Oslo, celsius
    assert {i["gold"]["name"] for i in tool_items()} == {name for name, _, _ in TOOLS}
    call = '<|tool_call>call:get_weather{city:<|"|>Oslo<|"|>,unit:<|"|>celsius<|"|>}<tool_call|>'
    assert passes(item, "", call) is True
    assert passes(item, "", call.replace("Oslo", "Bergen")) is False
    assert passes(item, "", call.replace("get_weather", "set_timer")) is False
    assert passes(item, "It is sunny in Oslo, about 12 celsius.", "It is sunny in Oslo, about 12 celsius.") is False


def test_paired_difference_scores_items_over_seeds_and_brackets_a_clear_gap():
    def run(tokens_by_item, correct=True):
        return [{"id": item, "correct": correct, "completion_tokens": tokens}
                for item, both in tokens_by_item.items() for tokens in both]

    # an item right in 60 tokens meets all six budgets, one right in 600 meets two; a seed pair averages
    scores = item_scores(run({"a": [60, 600], "b": [600, 600]}))
    assert scores["a"] == {"budget_avg_acc": (1 + 2 / 6) / 2, "accuracy": 1.0}
    assert scores["b"]["budget_avg_acc"] == 2 / 6
    short = item_scores(run({f"i{n}": [60, 60] for n in range(50)}))
    long = item_scores(run({f"i{n}": [600, 600] for n in range(50)}))
    gap = paired_difference(short, long, "budget_avg_acc")
    assert gap["difference"] == pytest.approx(4 / 6) and gap["low"] == pytest.approx(4 / 6) and gap["items"] == 50
    same = paired_difference(short, short, "accuracy")
    assert same["difference"] == 0 and same["low"] == same["high"] == 0
    with pytest.raises(ValueError):
        paired_difference(short, scores, "accuracy")
