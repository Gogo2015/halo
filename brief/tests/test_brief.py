"""CPU tests for the generators and the scorer: python -m pytest brief/tests -q"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brief import tasks  # noqa: E402
from brief.build_sets import build  # noqa: E402
from brief.build_train import (  # noqa: E402
    analysis_holds_answer,
    completion_files,
    harmony_analysis,
    has_prompt_leak,
    require_train_only,
    select_reliable,
    select_shortest,
    to_groups,
    to_row,
    with_analysis,
    with_answer_only,
)
from brief.compare import item_scores, load, paired_difference, reply_scores  # noqa: E402
from brief.hf_jobs import (  # noqa: E402
    BUILDERS,
    TRAIN_IMAGE,
    VLLM_IMAGE,
    build_hf_job_command,
    build_parser,
)
from brief.regress import (  # noqa: E402
    INSTRUCTIONS,
    TOOLS,
    chosen_letter,
    instruction_items,
    last_number,
    passes,
    tool_items,
)
from brief.regress import run as run_regress_pass  # noqa: E402
from brief.run_eval import FINAL_HEADER, SAMPLING, RawServedBackend, ServedBackend, load_items  # noqa: E402
from brief.scoring import (  # noqa: E402
    BUDGETS,
    budget_reward,
    extract_answer,
    is_correct,
    split_at_final_channel,
    split_completion,
    summarize,
)
from brief.tasks import (  # noqa: E402
    EVAL_FAMILIES,
    FAMILIES,
    LEVELS,
    TRAIN_FAMILIES,
    _clue_holds,
    logic_order,
    make_items,
)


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
    for seed in range(40):
        rng = random.Random(seed)
        question, answer, _ = logic_order(rng, 1 + seed % 4)
        people = re.search(r"left to right: (.+?)\. ", question).group(1).split(", ")
        assert answer in people
        # replay the generator to get its clues, then count the orders that satisfy them
        rng = random.Random(seed)
        captured = []
        original = tasks._clue_text
        tasks._clue_text = lambda clue: (captured.append(clue), original(clue))[1]
        try:
            logic_order(rng, 1 + seed % 4)
        finally:
            tasks._clue_text = original
        solutions = [
            perm
            for perm in itertools.permutations(people)
            if all(_clue_holds(c, {p: i for i, p in enumerate(perm)}) for c in captured)
        ]
        assert len(solutions) == 1, (seed, len(solutions))


def test_scoring_variants():
    assert is_correct(extract_answer("so\n**Answer:** 1,234."), "1234", "int")
    assert is_correct(extract_answer("Answer: 42 marbles"), "42", "int")
    assert not is_correct(extract_answer("Answer: 43"), "42", "int")
    assert is_correct(extract_answer("Answer: -7"), "-7", "int")
    assert is_correct(extract_answer("Answer: (3,-2)"), "(3, -2)", "coord")
    assert not is_correct(extract_answer("Answer: (3, 2)"), "(3, -2)", "coord")
    assert is_correct(extract_answer("Answer: \\((-9, 3)\\)"), "(-9, 3)", "coord")
    assert is_correct(extract_answer("Answer: \\(42\\)"), "42", "int")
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
        {
            "correct": True,
            "completion_tokens": 50,
            "thinking_tokens": 10,
            "truncated": False,
            "family": "a",
            "level": 1,
        },
        {
            "correct": True,
            "completion_tokens": 600,
            "thinking_tokens": 500,
            "truncated": False,
            "family": "a",
            "level": 2,
        },
        {
            "correct": False,
            "completion_tokens": 30,
            "thinking_tokens": 0,
            "truncated": False,
            "family": "b",
            "level": 1,
        },
        {
            "correct": True,
            "completion_tokens": 5000,
            "thinking_tokens": 4000,
            "truncated": True,
            "family": "b",
            "level": 2,
        },
    ]
    s = summarize(rows)
    assert s["accuracy"] == 0.75
    assert (
        s["acc_at"][64] == 0.25 and s["acc_at"][512] == 0.25 and s["acc_at"][1024] == 0.5 and s["acc_at"][2048] == 0.5
    )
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


def test_split_at_final_channel_reads_only_the_final_channel_as_the_reply():
    eos, final = {1, 2}, [6, 4, 8]
    # analysis, the final header, a reply, then the end token and padding
    assert split_at_final_channel([6, 3, 8, 5, 5, 7, 6, 4, 8, 9, 9, 1, 0], eos, final) == (
        [6, 3, 8, 5, 5, 7, 6, 4, 8],
        [9, 9],
        False,
    )
    # analysis that runs into the cap is all reasoning, and the row is truncated
    assert split_at_final_channel([6, 3, 8, 5, 5, 5], eos, final) == ([6, 3, 8, 5, 5, 5], [], True)
    # a row that ends without a final channel, such as a tool call, has no reply
    assert split_at_final_channel([6, 3, 8, 5, 2], eos, final) == ([6, 3, 8, 5], [], False)
    # a final channel cut at the cap keeps its text and is marked truncated
    assert split_at_final_channel([6, 4, 8, 9, 9], eos, final) == ([6, 4, 8], [9, 9], True)
    # part of the header inside the analysis does not open the reply
    assert split_at_final_channel([6, 4, 5, 6, 4, 8, 9, 1], eos, final) == ([6, 4, 5, 6, 4, 8], [9], False)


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
    return {
        "id": item_id,
        "family": family,
        "level": 1,
        "prompt": prompt,
        "text": f" reply {tokens}\n",
        "completion_tokens": tokens,
        "correct": correct,
        "source": source,
    }


def test_selection_keeps_the_shortest_correct_reply_and_drops_unsolved_problems():
    records = [
        _sample("a", 300, True),
        _sample("a", 90, False),
        _sample("a", 120, True),
        _sample("a", 200, True),
        _sample("b", 40, False),
        _sample("b", 50, False),
    ]
    chosen = select_shortest(records)
    assert set(chosen) == {"a"}  # "b" has no correct sample, and a shorter wrong reply never wins
    assert chosen["a"]["completion_tokens"] == 120
    assert to_row(chosen["a"]) == {
        "messages": [{"role": "user", "content": "p"}, {"role": "assistant", "content": "reply 120"}]
    }


def test_reliable_selection_skips_a_source_that_missed_the_problem_once():
    records = [
        # terse was right both times: its shorter reply wins over the longer source
        _sample("a", 40, True),
        _sample("a", 50, True),
        _sample("a", 200, True, source="long"),
        # terse was right once and wrong once: the reply comes from the source that was right every time
        _sample("b", 30, True),
        _sample("b", 35, False),
        _sample("b", 180, True, source="long"),
        _sample("b", 150, True, source="long"),
        # no source was right every time: the problem is left out
        _sample("c", 30, True),
        _sample("c", 30, False),
        _sample("c", 90, False, source="long"),
        _sample("c", 95, True, source="long"),
    ]
    chosen = select_reliable(records)
    assert {k: (v["source"], v["completion_tokens"]) for k, v in chosen.items()} == {
        "a": ("terse", 40),
        "b": ("long", 150),
    }
    assert select_shortest(records)["b"]["completion_tokens"] == 30  # the rule it replaces keeps the lucky one


def test_build_reads_only_the_sampling_seeds_it_is_given(tmp_path):
    for seed in (0, 1, 2, 10):
        (tmp_path / f"completions_seed{seed}.jsonl").write_text("")
    chosen = [f.name for f in completion_files([str(tmp_path)], [0, 1])]
    assert chosen == ["completions_seed0.jsonl", "completions_seed1.jsonl"]
    assert len(completion_files([str(tmp_path)], None)) == 4


def test_training_records_from_the_eval_are_refused():
    eval_family = next(iter(EVAL_FAMILIES))
    fixed_item = build()["infamily_test"][0]
    for bad in (
        _sample("x", 10, True, family=eval_family),
        _sample("y", 10, True, family=fixed_item["family"], prompt=fixed_item["prompt"]),
    ):
        try:
            require_train_only([bad], {fixed_item["hash"]})
        except ValueError:
            continue
        raise AssertionError(f"{bad['id']} was accepted")
    require_train_only([_sample("z", 10, True)], {fixed_item["hash"]})


def test_committed_training_sets_repeat_no_held_out_prompt():
    """train/ holds the sets the configs train on. None repeats a prompt of a fixed set or of the 432 fresh
    eval items the README scores."""
    fixed = [item for items in build().values() for item in items]
    fresh = make_items(EVAL_FAMILIES, 777, 18, exclude={item["hash"] for item in fixed})
    held_out = {item["prompt"] for item in fixed + fresh}
    files = sorted((Path(__file__).resolve().parents[1] / "train").glob("*_sft.jsonl"))
    assert files
    for path in files:
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        prompts = [row["messages"][0]["content"] for row in rows]
        assert all([m["role"] for m in row["messages"]] == ["user", "assistant"] for row in rows), path.name
        assert len(set(prompts)) == len(prompts), path.name
        assert not held_out.intersection(prompts), path.name
        stats = json.loads(Path(f"{path}.stats.json").read_text(encoding="utf-8"))
        assert len(rows) == stats["problems_chosen"], path.name
        grouped = path.with_name(path.name.replace("_sft.jsonl", "_grpo.jsonl"))
        if grouped.exists():  # the offline GRPO set built from the same samples
            groups = [json.loads(line) for line in grouped.open(encoding="utf-8")]
            assert not held_out.intersection(group["prompt"][0]["content"] for group in groups), grouped.name
            assert len(groups) == stats["grpo"]["problems"], grouped.name
            assert all(len(group["completions"]) == len(group["rewards"]) for group in groups), grouped.name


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


def test_final_header_is_what_the_gpt_oss_template_writes_before_a_reply():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
    except OSError:
        pytest.skip("the gpt-oss tokenizer is not reachable")
    turns = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "thinking": "2+2=4", "content": "Answer: 4"},
    ]
    row = tok.apply_chat_template(turns, tokenize=False)
    generated = tok.encode(row.split("<|start|>assistant", 1)[1], add_special_tokens=False)
    header = tok.encode(FINAL_HEADER, add_special_tokens=False)
    thought, visible, truncated = split_at_final_channel(generated, {tok.eos_token_id}, header)
    assert (tok.decode(visible), truncated) == ("Answer: 4", False)
    assert tok.decode(thought) == "<|channel|>analysis<|message|>2+2=4<|end|><|start|>assistant" + FINAL_HEADER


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
        return [
            {"id": item, "correct": correct, "completion_tokens": tokens}
            for item, both in tokens_by_item.items()
            for tokens in both
        ]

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


def test_regression_replies_are_compared_on_checked_items_only():
    replies = [
        {"id": "math-1", "passed": True, "completion_tokens": 120},
        {"id": "instruct-open-0", "passed": None, "completion_tokens": 700},
    ]
    assert reply_scores(replies) == {"math-1": {"passed": 1.0, "completion_tokens": 120.0}}


def test_a_gpt_oss_regression_run_is_read_from_its_default_effort_replies(tmp_path):
    reply = {"id": "math-1", "kind": "math", "passed": True, "completion_tokens": 120}
    (tmp_path / "replies_default_effort.jsonl").write_text(json.dumps(reply) + "\n", encoding="utf-8")
    assert load(str(tmp_path)) == [reply]
    (tmp_path / "replies_default_effort.jsonl").unlink()
    with pytest.raises(SystemExit):
        load(str(tmp_path))


def test_served_backend_sends_the_eval_sampling_and_leaves_the_end_token_out_of_the_count():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            cut = body["messages"][-1]["content"] == "long"
            reply = {
                "choices": [{"message": {"content": "Answer: 5"}, "finish_reason": "length" if cut else "stop"}],
                "usage": {"completion_tokens": 7},
            }
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = ServedBackend(
            argparse.Namespace(
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                batch_size=2,
                served_model="m",
                system_prompt=None,
            )
        )
        out = backend.generate([{"prompt": "short"}, {"prompt": "long"}], seed=3, max_new_tokens=50)
    finally:
        server.shutdown()
    assert [(o["text"], o["completion_tokens"], o["truncated"]) for o in out] == [
        ("Answer: 5", 6, False),
        ("Answer: 5", 7, True),
    ]
    assert len({body["seed"] for body in seen}) == 2
    for body in seen:
        assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["max_tokens"] == 50
        assert all(body[key] == SAMPLING[key] for key in ("temperature", "top_p", "top_k"))


def test_raw_served_backend_sends_token_ids_and_splits_the_reply_as_the_transformers_backend_does():
    seen = []
    eos, header = 9, [7, 8]
    replies = {
        1: ([4, 4, 4, *header, 5, 5, eos], "stop"),  # reasoning, the final channel, the end token
        2: ([4, 4, *header, 5], "stop"),  # the server left the end token out
        3: ([4, 4, 4, 4], "length"),  # cut inside the reasoning
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            token_ids, finish = replies[body["prompt"][0]]
            payload = json.dumps({"choices": [{"token_ids": token_ids, "finish_reason": finish}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    class Tokenizer:
        def encode(self, text, add_special_tokens):
            return [int(text)]

        def decode(self, ids, skip_special_tokens):
            return " ".join(map(str, ids))

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = object.__new__(RawServedBackend)  # its constructor loads the model's tokenizer
        backend.args = argparse.Namespace(
            base_url=f"http://127.0.0.1:{server.server_port}/v1", batch_size=2, served_model="m"
        )
        backend.tok, backend.eos_ids, backend.final_header = Tokenizer(), {eos}, header
        backend.render = lambda item: item["prompt"]
        out = backend.generate([{"prompt": "1"}, {"prompt": "2"}, {"prompt": "3"}], seed=3, max_new_tokens=50)
    finally:
        server.shutdown()
    assert [(o["text"], o["thinking_tokens"], o["completion_tokens"], o["truncated"]) for o in out] == [
        ("5 5", 5, 7, False),
        ("5", 4, 5, False),
        ("", 4, 4, True),
    ]
    assert len({body["seed"] for body in seen}) == 3
    for body in seen:
        assert body["stop_token_ids"] == [eos] and body["return_token_ids"] is True and body["max_tokens"] == 50
        assert all(body[key] == SAMPLING[key] for key in ("temperature", "top_p", "top_k"))


def test_budget_reward_is_the_metric_at_each_budget_and_falls_between_them():
    for budget in BUDGETS:
        fits = sum(budget <= b for b in BUDGETS) / len(BUDGETS)
        assert budget_reward(True, budget) == pytest.approx(fits)
    assert budget_reward(True, 20) == 1.0 and budget_reward(True, 5000) == 0.0
    assert budget_reward(False, 20) == 0.0
    lengths = [64, 90, 128, 300, 2048, 4096]
    assert [budget_reward(True, n) for n in lengths] == sorted((budget_reward(True, n) for n in lengths), reverse=True)
    assert budget_reward(True, 64) > budget_reward(True, 90) > budget_reward(True, 128)


def _harmony_sample(item_id, tokens, correct, analysis="2+2=4", shape=None, truncated=False):
    usual = f"<|channel|>analysis<|message|>{analysis}<|end|><|start|>assistant" + FINAL_HEADER
    return {
        **_sample(item_id, tokens, correct),
        "text": "Answer: 4",
        "reasoning": usual if shape is None else shape,
        "truncated": truncated,
    }


def test_gpt_oss_replies_keep_their_analysis_and_another_shape_counts_as_wrong():
    assert harmony_analysis("<|channel|>analysis<|message|>a\nb<|end|><|start|>assistant" + FINAL_HEADER) == "a\nb"
    tool_call = "<|channel|>commentary to=functions.run<|message|>{}"
    two_messages = "<|channel|>analysis<|message|>a<|end|><|start|>assistant<|channel|>analysis<|message|>b"
    for shape in (
        tool_call,
        "<|channel|>analysis<|message|>cut here",
        two_messages + "<|end|><|start|>assistant" + FINAL_HEADER,
    ):
        assert harmony_analysis(shape) is None
    records = with_analysis([_harmony_sample("a", 40, True), _harmony_sample("a", 30, True, shape=tool_call)])
    assert [(r["correct"], r["off_format"]) for r in records] == [(True, False), (False, True)]
    row = to_row(select_shortest(records)["a"])
    assert row["messages"][1] == {"role": "assistant", "content": "Answer: 4", "thinking": "2+2=4"}
    plain = [{**_sample("a", 40, True), "reasoning": ""}]
    assert with_analysis(plain) == plain and to_row(plain[0])["messages"][1] == {
        "role": "assistant",
        "content": "reply 40",
    }


def test_grpo_groups_hold_each_finished_reply_with_its_reward():
    records = with_analysis(
        [
            _harmony_sample("a", 64, True),
            _harmony_sample("a", 128, True, analysis="longer"),
            _harmony_sample("a", 90, False),
            _harmony_sample("a", 2049, False, shape="<|channel|>analysis<|message|>cut", truncated=True),
            _harmony_sample("a", 1500, True),
            _harmony_sample("same", 64, True),
            _harmony_sample("same", 60, True),
            _harmony_sample("one", 64, True),
        ]
    )
    (group,) = to_groups(records, max_tokens=1024)
    assert group["prompt"] == [{"role": "user", "content": "p"}]
    assert group["rewards"] == [1.0, pytest.approx(5 / 6), 0.0]
    assert [turns[0]["thinking"] for turns in group["completions"]] == ["2+2=4", "longer", "2+2=4"]
    assert all(list(turn) == ["role", "content", "thinking"] for turns in group["completions"] for turn in turns)
    assert len(to_groups(records, max_tokens=None)[0]["rewards"]) == 4


def test_gpt_oss_training_row_renders_as_the_eval_prompt_plus_the_sampled_reply():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
    except OSError:
        pytest.skip("the gpt-oss tokenizer is not reachable")
    record = {**_harmony_sample("a", 40, True, analysis="2+2=4\nso 4"), "prompt": "What is 2+2?"}
    row = to_row(with_analysis([record])[0])
    prompt = tok.apply_chat_template(row["messages"][:1], tokenize=False, add_generation_prompt=True)
    assert prompt.endswith("<|start|>assistant")
    sampled = record["reasoning"] + record["text"] + "<|return|>"
    assert tok.apply_chat_template(row["messages"], tokenize=False) == prompt + sampled


def test_regression_reads_a_gpt_oss_tool_call_from_the_commentary_channel():
    item = tool_items()[0]  # weather in Oslo, celsius
    thought = "<|channel|>analysis<|message|>Need the weather tool.<|end|><|start|>assistant"
    call = (
        thought
        + '<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city":"Oslo","unit":"celsius"}'
    )
    assert passes(item, "", call) is True
    assert (
        passes(
            item,
            "",
            call.replace(
                "<|channel|>commentary to=functions.get_weather", " to=functions.get_weather<|channel|>commentary"
            ),
        )
        is True
    )
    assert passes(item, "", call.replace("Oslo", "Bergen")) is False
    assert passes(item, "", call.replace("get_weather", "set_timer")) is False
    assert passes(item, "", thought + "<|channel|>final<|message|>It is sunny in Oslo, about 12 celsius.") is False


def test_answer_only_drops_working_the_analysis_already_did():
    def sample(text, analysis, predicted):
        record = _harmony_sample("a", 40, True, analysis=analysis)
        return {**record, "text": text, "predicted": predicted, "thinking_tokens": 30}

    repeated = sample("3 per minute\n70 minutes\n\nAnswer: 210", "18/6=3, 3*70=210", "210")
    worked_in_final = sample("3*70=210\n\nAnswer: 210", "Compute.", "210")
    bare = sample("Answer: 210", "3*70=210", "210")
    out = with_answer_only(with_analysis([repeated, worked_in_final, bare]), lambda text: len(text.split()))
    assert [(r["text"], r["completion_tokens"], r.get("final_trimmed", False)) for r in out] == [
        ("Answer: 210", 32, True),
        ("3*70=210\n\nAnswer: 210", 40, False),
        ("Answer: 210", 40, False),
    ]


def test_budget_reward_accuracy_floor_and_discrete():
    assert budget_reward(False, 30, accuracy_floor=0.55) == 0.0
    assert budget_reward(True, 64, accuracy_floor=0.55) == pytest.approx(1.0)
    assert budget_reward(True, 1024, accuracy_floor=0.55) == pytest.approx(0.55 + 0.45 * (2 / 6))
    assert budget_reward(True, 2048, accuracy_floor=0.55) > 0.60
    assert budget_reward(True, 130, accuracy_floor=0.55, discrete=True) == pytest.approx(
        budget_reward(True, 250, accuracy_floor=0.55, discrete=True)
    )
    assert budget_reward(True, 128, accuracy_floor=0.55, discrete=True) > budget_reward(
        True, 130, accuracy_floor=0.55, discrete=True
    )


def test_reliable_selection_checks_failures_past_max_tokens_and_prompt_leaks():
    records = [
        # Source "bad" has a short correct reply AND a long failed reply past max_tokens=1024: unreliable!
        _sample("a", 100, True, source="bad"),
        _sample("a", 1500, False, source="bad"),
        # Source "leak" is always correct, but its shortest reply quotes the stripped prompt.
        {**_sample("a", 120, True, source="leak"), "text": "The system prompt says use as few tokens. Answer: 4"},
        _sample("a", 260, True, source="leak"),
        # Source "clean" is always correct and clean.
        _sample("a", 200, True, source="clean"),
        _sample("a", 300, True, source="clean"),
    ]
    chosen = select_reliable(records, max_tokens=1024, drop_prompt_leaks=True)
    assert chosen["a"]["source"] == "clean" and chosen["a"]["completion_tokens"] == 200
    assert has_prompt_leak(records[2]) is True and has_prompt_leak(records[4]) is False


def test_analysis_holds_answer_handles_formatting_variants():
    assert analysis_holds_answer("total is 1234", "1,234", "int") is True
    assert analysis_holds_answer("so it lands on tuesday", "Tuesday", "str") is True
    assert analysis_holds_answer("pos=(3,-2)", "(3, -2)", "coord") is True
    assert analysis_holds_answer("arrives at 7:05", "07:05", "time") is True
    assert analysis_holds_answer("date is 2027-3-9", "2027-03-09", "date") is True
    assert analysis_holds_answer("Compute.", "210", "int") is False
    rec = {
        **_harmony_sample("a", 50, True, analysis="sum is 1234"),
        "text": "working\nAnswer: 1,234",
        "predicted": "1,234",
        "answer_type": "int",
        "thinking_tokens": 30,
    }
    (trimmed,) = with_answer_only(with_analysis([rec]), lambda t: len(t.split()))
    assert trimmed["text"] == "Answer: 1,234" and trimmed["final_trimmed"] is True


def test_to_row_include_answer_and_grpo_group_controls():
    rec = {**_harmony_sample("a", 80, True, analysis="2+2=4"), "answer": "4"}
    row = to_row(with_analysis([rec])[0], include_answer=True)
    assert row["answer"] == "4"
    assert row["messages"][1] == {"role": "assistant", "content": "Answer: 4", "thinking": "2+2=4"}

    records = with_analysis(
        [
            _harmony_sample("p1", 64, True, analysis="fast"),
            _harmony_sample("p1", 64, True, analysis="fast"),  # exact duplicate
            _harmony_sample("p1", 200, True, analysis="mid1"),
            _harmony_sample("p1", 400, True, analysis="mid2"),
            _harmony_sample("p1", 900, True, analysis="slow"),
            _harmony_sample("p1", 70, False, analysis="blunder"),
            _harmony_sample("p1", 850, False, analysis="long wrong"),
            _harmony_sample("p1", 80, True, analysis="system prompt says no explanation"),
            # Near-tie all-positive group dropped by min_reward_spread=0.05
            _harmony_sample("p2", 120, True, analysis="a"),
            _harmony_sample("p2", 124, True, analysis="b"),
        ]
    )
    (group,) = to_groups(
        records,
        max_tokens=1024,
        accuracy_floor=0.55,
        max_group_size=4,
        drop_prompt_leaks=True,
        dedupe=True,
        min_reward_spread=0.05,
    )
    assert len(group["completions"]) == 4
    assert group["rewards"].count(0.0) >= 1
    assert all(r == 0.0 or r >= 0.55 for r in group["rewards"])
    assert all("system prompt" not in c[0]["thinking"] for c in group["completions"])


def test_gptoss_v4_configs_follow_halo_contracts():
    yaml = pytest.importorskip("yaml")
    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    sdpg = yaml.safe_load((configs_dir / "gptoss-v4-sdpg.yaml").read_text(encoding="utf-8"))
    sft = yaml.safe_load((configs_dir / "gptoss-v4-sft.yaml").read_text(encoding="utf-8"))
    grpo = yaml.safe_load((configs_dir / "gptoss-v4-grpo-stage2.yaml").read_text(encoding="utf-8"))

    for cfg in (sdpg, sft, grpo):
        assert cfg["reset_sinks"] is False
        assert cfg["attn_implementation"] == "eager"
        assert cfg["moe_balancing"] == "none"
        assert cfg["use_peft"] is True
        assert cfg["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]

    # SDPG relies on SELF_DISTILL_SPAN_POLICY (bound_by_next_start=False) to span analysis + final cleanly.
    assert "packing" not in sdpg and "eos_token" not in sdpg
    assert sdpg["train_on_completions_only"] is True
    assert sdpg["assistant_message_template"] == "<|start|>assistant"
    assert sdpg["sdpg_answer_field"] == "answer" and "{answer}" in sdpg["sdpg_hint_template"]
    assert sdpg["use_chunked_distillation_loss"] is True and sdpg["reference_kl_coef"] == 0.0

    # SFT needs eos_token: "<|end|>" under Halo 1.3.0's PADDED_SPAN_POLICY.
    assert sft["packing"] is False and sft["eos_token"] == "<|end|>"

    # Stage 2 on-policy GRPO anchors KL to Stage 1 and preserves reward magnitude with z_norm.
    assert grpo["advantage_method"] == "z_norm"
    assert grpo["loss_type"] == "grpo"
    assert grpo["policy_gradient_formulation"] == "reinforce"
    assert grpo["kl_beta"] > 0.0 and grpo["drop_degenerate_groups"] is True
    assert grpo["use_chunked_grpo_logprobs"] is True


def test_self_distill_span_policy_supervises_both_harmony_channels():
    pytest.importorskip("torch")
    from halo.data.completion_spans import (  # noqa: PLC0415
        SELF_DISTILL_SPAN_POLICY,
        SpanBounds,
        resolve_completion_spans,
    )

    # Synthetic token ids for:
    # <|start|>user<|message|>q<|end|><|start|>assistant<|channel|>analysis<|message|>a<|end|>
    # <|start|>assistant<|channel|>final<|message|>f<|return|>
    START, USER, ASST, MSG, CHAN, ANAL, FINAL, END, RET = 10, 11, 12, 13, 14, 15, 16, 17, 18
    seq = [START, USER, MSG, 99, END, START, ASST, CHAN, ANAL, MSG, 100, 101, END, START, ASST, CHAN, FINAL, MSG, 102, RET]
    marker = [START, ASST]
    starts, ends = resolve_completion_spans(
        seq, marker, frozenset({RET}), span_bounds=SpanBounds(turn_opener=START), **SELF_DISTILL_SPAN_POLICY
    )
    # One unbroken span from <|channel|>analysis... right through <|end|><|start|>assistant<|channel|>final...<|return|>.
    assert (starts, ends) == ([7], [len(seq) - 1])


def test_compose_lora_exact_delta_and_weighted_soup(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file  # noqa: PLC0415

    from brief.compose_lora import compose_adapters, compose_state_dicts  # noqa: PLC0415

    torch.manual_seed(0)
    a1, b1 = torch.randn(32, 16), torch.randn(24, 32)
    a2, b2 = torch.randn(16, 16), torch.randn(24, 16)
    sd1 = {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a1, "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b1}
    sd2 = {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a2, "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b2}
    cfg1 = {"r": 32, "lora_alpha": 64, "base_model_name_or_path": "openai/gpt-oss-20b"}
    cfg2 = {"r": 16, "lora_alpha": 32, "base_model_name_or_path": "/mnt/halo/checkpoints/stage1-merged"}

    comp_sd, comp_cfg = compose_state_dicts(sd1, sd2, cfg1, cfg2, weight_first=1.0, weight_second=1.0)
    assert comp_cfg["r"] == 48 and comp_cfg["lora_alpha"] == 96
    assert comp_cfg["base_model_name_or_path"] == "openai/gpt-oss-20b"
    expected = (64 / 32) * (b1 @ a1) + (32 / 16) * (b2 @ a2)
    actual = (comp_cfg["lora_alpha"] / comp_cfg["r"]) * (
        comp_sd["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"]
        @ comp_sd["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    )
    assert torch.allclose(actual, expected, atol=1e-4)

    # Weighted 50/50 soup + file roundtrip
    d1, d2, out = tmp_path / "a1", tmp_path / "a2", tmp_path / "soup"
    d1.mkdir()
    d2.mkdir()
    save_file(sd1, str(d1 / "adapter_model.safetensors"))
    save_file(sd2, str(d2 / "adapter_model.safetensors"))
    (d1 / "adapter_config.json").write_text(json.dumps(cfg1), encoding="utf-8")
    (d2 / "adapter_config.json").write_text(json.dumps(cfg2), encoding="utf-8")
    soup_cfg = compose_adapters(d1, d2, out, weight_first=0.5, weight_second=0.5)
    assert soup_cfg["r"] == 48 and (out / "adapter_model.safetensors").exists()


def test_hf_jobs_builds_clean_commands_for_gptoss_and_gemma():
    parser = build_parser()

    # 1. served with gpt-oss + LoRA omits --moe-backend triton
    args = parser.parse_args(
        [
            "served",
            "--model",
            "openai/gpt-oss-20b",
            "--adapters",
            "/mnt/halo/checkpoints/gptoss-v4-sdpg/checkpoint-200",
            "--settings",
            "medium,low+sys",
            "--prompt-preset",
            "step",
            "--dry-run",
        ]
    )
    image, cmd, env, target = BUILDERS["served"](args)
    assert image == VLLM_IMAGE and target == "/opt/brief_eval/brief"
    assert cmd[6] == "none"  # extra_flags sentinel for gpt-oss LoRA (HF Jobs rejects empty argv strings)
    assert json.loads(cmd[7]) == {"gptoss-v4-sdpg-checkpoint-200": "/mnt/halo/checkpoints/gptoss-v4-sdpg/checkpoint-200"}
    assert env["HF_DATASETS_CACHE"] == "/tmp/hf_datasets"

    # 2. served with bare gpt-oss keeps --moe-backend triton
    args_bare = parser.parse_args(["served", "--model", "openai/gpt-oss-20b", "--settings", "low,medium"])
    _, cmd_bare, _, _ = BUILDERS["served"](args_bare)
    assert cmd_bare[6] == "--moe-backend triton"

    # 3. train self-distill mounts ./brief read-only and bucket read-write
    args_tr = parser.parse_args(
        [
            "train",
            "--name",
            "gptoss-v4-sdpg",
            "--method",
            "self-distill",
            "--config",
            "brief/configs/gptoss-v4-sdpg.yaml",
            "--overwrite",
            "--override",
            "max_steps=50",
        ]
    )
    image_tr, cmd_tr, env_tr, target_tr = BUILDERS["train"](args_tr)
    assert image_tr == TRAIN_IMAGE and target_tr == "/workspace/brief"
    assert "halo launch self-distill brief/configs/gptoss-v4-sdpg.yaml" in cmd_tr[2]
    assert "--max_steps=50" in cmd_tr[2]
    hf_cmd = build_hf_job_command(
        image=image_tr,
        command=cmd_tr,
        name="gptoss-v4-sdpg",
        flavor="h200",
        timeout="4h",
        bucket="Gogo2015/halo-runs",
        env=env_tr,
        brief_mount_target=target_tr,
        brief_local="./brief",
        namespace="halo-comp-org",
        dry_run=True,
        hf_bin="hf",
    )
    assert "-v" in hf_cmd and "./brief:/workspace/brief:ro" in hf_cmd
    assert "hf://buckets/Gogo2015/halo-runs:/mnt/halo" in hf_cmd
    assert "--namespace" in hf_cmd and "halo-comp-org" in hf_cmd
    assert "--dry-run" in hf_cmd and "--detach" not in hf_cmd

    # 4. regress served_raw uses vLLM image; merge preserves gpt-oss template by default; compose uses cpu-upgrade
    args_reg = parser.parse_args(["regress", "--backend", "served_raw", "--public-items", "500"])
    img_reg, cmd_reg, _, _ = BUILDERS["regress"](args_reg)
    assert img_reg == VLLM_IMAGE and "brief/regress.py" in cmd_reg[5]

    args_mg = parser.parse_args(["merge", "--adapter", "/mnt/halo/checkpoints/a", "--out", "/mnt/halo/checkpoints/m"])
    _, cmd_mg, _, _ = BUILDERS["merge"](args_mg)
    assert "chat_template.jinja" not in cmd_mg[2]

    args_cp = parser.parse_args(["compose", "--first", "a", "--second", "b", "--out", "c", "--weight-first", "0.5"])
    assert args_cp.flavor == "cpu-upgrade"
    _, cmd_cp, _, _ = BUILDERS["compose"](args_cp)
    assert "--weight-first 0.5" in cmd_cp[2]


def test_regress_run_forwards_effort_and_tools():
    seen = []

    class FakeTok:
        def apply_chat_template(self, messages, **kwargs):
            seen.append(kwargs)
            return messages[-1]["content"]

        def decode(self, ids, skip_special_tokens=True):
            return "42" if ids == [1] else 'to=functions.get_weather<|message|>{"city":"Oslo","unit":"celsius"}'

    class FakeBackend:
        tok = FakeTok()
        final_header = [9]

        def generate_prompts(self, prompts, seed, max_new_tokens):
            return [([], [1], False), ([2], [], False)]

    items = [
        {"id": "math-0", "kind": "math", "check": "number", "gold": 42.0, "messages": [{"role": "user", "content": "q"}]},
        tool_items()[0],
    ]
    records = run_regress_pass(FakeBackend(), items, True, seed=0, max_new_tokens=128, effort="low")
    assert [r["passed"] for r in records] == [True, True]
    assert seen[0]["reasoning_effort"] == "low" and seen[0]["tools"] is None
    assert seen[1]["reasoning_effort"] == "low" and seen[1]["tools"] is not None
