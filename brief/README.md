# brief

Halo Competition, track `ft-gemma`. Model: `google/gemma-4-26B-A4B-it`.

Goal: the same answers in fewer generated tokens. A local model that reasons for 2,000 tokens on a problem that
needs 200 is slow for no gain. The tuned model should keep the base model's accuracy on multi-step problems and
spend fewer completion tokens, reasoning included.

Status, 2026-12-04: data v2 is the candidate. On `eval_test` (480 items, one seed, no system prompt) it scores
0.739, against 0.432 for the base model, 0.617 for the base model under a "be brief" system prompt and 0.697
under a terse one. It is correct on 0.983 of the items and the unprompted base model on 0.988. On 432 other
fresh items the accuracy gap is wider, 0.969 against 0.998. A regression check on math, knowledge, format
instructions and tool calls shows no drop. Data v1 and data v3 scored below v2.

## Smoke test, 2026-12-03

`modal run brief/modal_app.py::smoke`: 20 LoRA steps on 64 answer-only rows, one H100, 31 seconds of training,
loss 9.73 to 1.14. Halo accepted the config, single-GPU LoRA on the 26B model fits, the adapter saved and
loaded, and the eval ran with it. It proves the path, not a result.

The adapter did not visibly change the eval: 24 items with thinking off, 24 of 24 correct at a mean of 459
tokens, against 500 for the base model on the same items. One cause is known. A training row renders the reply
right after `<|turn>model`, while the thinking-off eval prompt adds an empty, closed thought channel there. The
real training data has to render the reply the way the eval prompts it.

## Base model on eval_dev

144 items, seeds 0 1 2, one H100 on Modal, Halo 1.3.0 image, batch 72, cap 2,049 tokens, temperature 1.0,
top_p 0.95, top_k 64. Mean and sample standard deviation over the 3 seeds. Summaries are in
`results/eval_dev/`, completions on the Modal volume `halo-runs` under `brief_eval/`.

| Setting | budget_avg_acc | correct within 2,048 | cut at the cap | mean completion tokens |
|---|---|---|---|---|
| thinking off | 0.440 (0.005) | 0.998 (0.004) | 0.000 | 522 |
| thinking on, `Reasoning effort: low` | 0.163 (0.010) | 0.630 (0.024) | 0.370 | 1,475 |
| thinking on | 0.055 (0.004) | 0.276 (0.028) | 0.724 | 1,867 |

- Token means for the two thinking rows are held down by the cap.
- Every completion that finished with thinking on was correct (119 of 119, and 272 of 272 at low effort). Every
  miss there is reasoning that ran into the cap.
- With thinking off, 431 of 432 are correct. The eval families have no accuracy headroom for this model. The
  only room is length: 5% of answers fit in 256 tokens and 63% in 512.

```bash
modal run brief/modal_app.py::baseline --set eval_dev --thinking off --batch-size 72
modal run brief/modal_app.py::baseline --set eval_dev --thinking on --effort low --batch-size 72
modal run brief/modal_app.py::baseline --set eval_dev --thinking on --batch-size 72
```

## Prompt and difficulty probe, 2026-12-03

Thinking off throughout, same sampling and cap as above.

A system prompt on `eval_dev`, 144 items, seeds 0 1 2, mean and sample standard deviation:

| System prompt | budget_avg_acc | correct within 2,048 | mean completion tokens |
|---|---|---|---|
| none | 0.440 (0.005) | 0.998 (0.004) | 522 |
| `Be brief. Show only the working you need to get the answer right.` | 0.612 (0.006) | 0.998 (0.004) | 268 |
| ``Reply with the final `Answer: <value>` line and nothing else.`` | 0.448 (0.005) | 0.998 (0.004) | 500 |

- The "be brief" line halves the length at no cost in accuracy: 61% of answers fit in 256 tokens, against 5%.
  This is the bar a tuned model has to beat.
- The model ignores the answer-only line and writes the full working anyway. So the accuracy of a bare answer
  is not measured yet.

Longer items than the fixed sets hold, fresh seed 555, no system prompt, one sampling seed:

| Items | Correct | Cut at the cap | Mean completion tokens |
|---|---|---|---|
| 5 chain families at 6, 9 and 12 steps, 4 per cell, 60 items | 55 of 60 | 0 | 727 |
| `logic_order` with 8 and 9 people, 6 per cell, 12 items | 10 of 12 | 2 | 1,524 |

- All 5 wrong answers are `schedule` at 9 and 12 steps (3 of 8 correct there). They are slips in long sums of
  minutes. The other four chain families are 48 of 48.
- Both `logic_order` misses are 9-person items cut at the cap. Every finished one is correct.
- 4 or 6 items per cell and one seed: enough to see where accuracy starts to fall, not to size it.

```bash
modal run brief/modal_app.py::baseline --set eval_dev --thinking off --batch-size 72 \
    --system-prompt 'Be brief. Show only the working you need to get the answer right.'
modal run brief/modal_app.py::baseline --set eval_dev --thinking off --batch-size 72 \
    --system-prompt 'Reply with the final `Answer: <value>` line and nothing else.'
modal run brief/modal_app.py::baseline --set eval_dev --thinking off --batch-size 60 --seeds 0 --fresh-seed 555 \
    --per-cell 4 --levels 6,9,12 --families schedule,grid_walk,ledger,seq_next,unit_rate
modal run brief/modal_app.py::baseline --set eval_dev --thinking off --batch-size 12 --seeds 0 --fresh-seed 555 \
    --per-cell 6 --levels 5,6 --families logic_order
```

Summaries are in `results/eval_dev/` and `results/fresh555/`.

## The eval

- Problems come from generators in `tasks.py`: 12 families, 4 difficulty levels, one checkable answer each.
- Six families are for training (`TRAIN_FAMILIES`), six for the eval (`EVAL_FAMILIES`). They do not overlap, so
  the headline set tests problem types the model was never trained on.
- Scoring is exact match on the last `Answer:` line. No judge model, no API, standard library only.
- A completion counts toward `acc_at[B]` if it is correct and took at most B tokens, reasoning included.
  The headline is `budget_avg_acc`: the mean of `acc_at[B]` over B = 64, 128, 256, 512, 1024, 2048.
- Generation stops at 2,049 tokens, one past the largest budget, since no metric reads a longer completion.
  A completion cut there is wrong, and reasoning that never closed is not read for an answer. So `accuracy`
  equals `acc_at[2048]`. `--max-new-tokens` raises the cap to see what the model does with more room.
- Fixed sets in `data/`: `eval_dev` (144, for choosing settings), `eval_test` (480, headline),
  `infamily_test` (240, train families at unseen seeds).
- Fresh items of the same kind: `--fresh-seed <n>`. With it, `--levels` and `--families` pick longer items or a subset.
- `--system-prompt` adds a system turn to every item.

```bash
python brief/build_sets.py                                           # rebuild data/, byte-identical
python brief/run_eval.py --model google/gemma-4-26B-A4B-it           # base model, eval_test, seeds 0 1 2
python brief/run_eval.py --model google/gemma-4-26B-A4B-it --adapter <adapter>
python brief/run_eval.py --model google/gemma-4-26B-A4B-it --fresh-seed 777
python -m pytest brief/tests -q                                      # CPU tests
```

The base model is scored four ways: thinking on, thinking off, thinking on with Halo's
`Reasoning effort: low` line, and thinking off with a "be brief" system prompt. The baseline in the manifest is
the best of them on `eval_dev`. A tuned model has to beat a prompt change, not only the default.

## On Modal

```bash
modal run brief/modal_app.py::baseline      # base model on eval_dev, 3 seeds
modal run brief/modal_app.py::smoke         # 20 LoRA steps, then the eval with the adapter
```

## Method, data v1

Shortest-correct self-distillation.

1. Sample the base model on fresh train-family problems with thinking off, several sampling seeds, under a
   system prompt that asks for a short reply. `run_eval.py` does this and marks each reply right or wrong.
2. `build_train.py` keeps, per problem, the correct reply with the fewest tokens. With `--selection reliable`
   (data v2) a prompt's replies to a problem count only when every sample from that prompt is correct, and a
   problem no prompt got right every time is left out. It refuses eval families and any prompt of a fixed set. A row has no system prompt: the tuned model should be short without being asked.
3. Halo SFT trains a LoRA on those rows (`configs/v1-gemma4-26b-a4b-lora.yaml`).

Training rows go through `templates/gemma4-thinking-off-sft.jinja`, not the hub template. The hub template opens
a thinking-off reply with an empty thought channel in the generation prompt and leaves it out of an assistant
turn in history, so a row trained through it would not continue the prompt the eval uses. A CPU test checks
that a row renders as that prompt followed by the reply.

## Data v1 result, 2026-12-03

`eval_dev`, 144 items, thinking off, seeds 0 1 2, mean and sample standard deviation over the seeds. One H100,
Halo 1.3.0 image, batch 72, cap 2,049 tokens. "Terse" is the system prompt "Use as few tokens as you can. Write
only the calculations you need, with no explanation, then the answer line."

| Model | System prompt | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|---|
| base | none | 0.440 (0.005) | 0.998 (0.004) | 522 |
| base | "Be brief. ..." | 0.612 (0.006) | 0.998 (0.004) | 268 |
| base | terse | 0.694 (0.012) | 0.933 (0.004) | 177 |
| data v1, checkpoint-126 | none | 0.699 (0.008) | 0.905 (0.015) | 154 |

The tuned model is short without being asked, on six families it never trained on. It does not beat the terse
prompt: the two headline numbers are within one standard deviation. Both pay for their length with accuracy,
the tuned model a little more. Its misses are in `grid_walk` (21 of 72 replies), `ledger` (10), `schedule` (6)
and `logic_order` (4). The ones read so far are long sums written as one line and robot walks with steps
skipped or folded together. The bar for a tuned model is now 0.694, and the 0.998 accuracy of the unprompted base model is
the second number to hold.

Sampling, 720 fresh train-family problems (30 per family and level), cap 600 tokens, two sampling seeds per
prompt:

| System prompt | samples correct | cut at the cap | mean tokens of a correct reply |
|---|---|---|---|
| terse | 0.930 | 0.022 | 128 |
| "Be brief. ..." | 0.926 | 0.064 | 235 |

714 problems have a correct reply. The chosen replies average 129 tokens (longest 588), and 688 of them come
from the terse prompt. Where both terse samples of a problem are right, the shorter is on average 0.92 of the
longer, so the selection adds little to what the prompt already does. The LoRA trained for 3 epochs, 126 steps,
on all 714 rows. Summaries are in `results/eval_dev/` and `results/train4004/`.

```bash
modal run brief/modal_app.py::baseline --set infamily_test --fresh-seed 4004 --per-cell 30 --seeds 0,1 \
    --thinking off --batch-size 72 --max-new-tokens 600 --system-prompt '<prompt>'     # once per prompt
modal run brief/modal_app.py::train --completions <the two directories under brief_eval, comma-separated>
modal run brief/modal_app.py::baseline --set eval_dev --thinking off --batch-size 72 \
    --adapter /mnt/halo/checkpoints/brief-v1/checkpoint-126
modal run brief/modal_app.py::baseline --set eval_dev --thinking off --batch-size 72 --system-prompt '<terse>'
```

## Data v2, 2026-12-03

Two changes against v1, made together: the pool gains 360 longer problems (`arith_chain`, `date_offset` and
`code_trace` at levels 5 to 8, 30 per cell, cap 1,024 tokens), and the selection is `reliable`. The other three
train families do not grow past level 4.

Sampling of the longer problems, two sampling seeds per prompt:

| System prompt | samples correct | cut at the cap | mean tokens of a correct reply |
|---|---|---|---|
| terse | 0.789 | 0.094 | 337 |
| "Be brief. ..." | 0.804 | 0.121 | 500 |

The two prompts are equally accurate on the train families, so where the terse prompt misses a problem the
longer one usually misses it too, and the rule mostly drops rows. Of 1,080 problems, 1,060 have a correct reply
and 979 are chosen: 890 from the terse prompt and 89 from "be brief". The chosen replies average 183 tokens.
The LoRA trained for 3 epochs, 177 steps, with `max_length` 1,280 (`configs/v2-gemma4-26b-a4b-lora.yaml`).

`eval_dev`, 144 items, thinking off, seeds 0 1 2, mean and sample standard deviation over the seeds:

| Model | System prompt | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|---|
| base | terse | 0.694 (0.012) | 0.933 (0.004) | 177 |
| data v1, checkpoint-126 | none | 0.699 (0.008) | 0.905 (0.015) | 154 |
| data v2, checkpoint-177 | none | 0.718 (0.012) | 0.947 (0.011) | 165 |

Differences per item, averaged over the seeds, with a 95% interval from 10,000 bootstrap resamples of the
144 items:

| Difference | budget_avg_acc | correct within 2,048 |
|---|---|---|
| v2 minus base with the terse prompt | +0.023 (-0.001 to +0.051) | +0.014 (-0.016 to +0.046) |
| v2 minus v1 | +0.019 (-0.008 to +0.046) | +0.042 (+0.009 to +0.076) |

v2 is more accurate than v1, and that difference is clear of the noise. Its lead over the terse prompt is not:
the interval reaches zero. Against the unprompted base model it still gives up five points of accuracy. The
two changes were made together, so this run does not say which of them moved the numbers. v2 misses mostly at
level 4 (0.852 correct): `schedule` items where nine durations are added in one line, `grid_walk` items where
every step is written and one heading is wrong, and `ledger` (0.875).

The first scoring job stopped after seed 0, so seeds 1 and 2 come from a second job with `--seeds 1,2`, and
`results/eval_dev/brief-v2-.../summary.json` is built from the three completion files with the eval's own
`summarize` and `across_seeds`.

```bash
modal run brief/modal_app.py::baseline --set infamily_test --fresh-seed 4004 --per-cell 30 --seeds 0,1 \
    --levels 5,6,7,8 --families arith_chain,date_offset,code_trace --thinking off --batch-size 72 \
    --max-new-tokens 1024 --system-prompt '<prompt>'                                  # once per prompt
modal run brief/modal_app.py::train --completions <the four directories under brief_eval, comma-separated> \
    --config brief/configs/v2-gemma4-26b-a4b-lora.yaml --name brief-v2 --selection reliable
modal run brief/modal_app.py::baseline --set eval_dev --thinking off --batch-size 72 \
    --adapter /mnt/halo/checkpoints/brief-v2/checkpoint-177
```

## Regression check, 2026-12-03

`regress.py` asks whether the tuned model still does ordinary work. 276 items, none like the training data:
100 GSM8K test problems and 100 MMLU test questions (a fixed random draw of each, asked with no format
instruction), 56 format instructions over 8 topics with a programmatic check, and 20 tool-call requests with
five tools on offer. One sampling seed, thinking off, cap 768 tokens, same sampling settings as the eval.

| Kind | n | base passes | data v2 passes | base mean tokens | data v2 mean tokens |
|---|---|---|---|---|---|
| math (GSM8K) | 100 | 0.91 | 0.92 | 212 | 131 |
| knowledge (MMLU) | 100 | 0.81 | 0.79 | 336 | 241 |
| format instructions | 56, 48 checked | 1.00 | 0.98 | 244 | 221 |
| tool calls | 20 | 1.00 | 1.00 | 30 | 30 |

On math and knowledge together, 164 items are right for both models, 8 for the base model only and 7 for v2
only. The one instruction v2 misses asks for at least 40 words in capitals and gets 36. On the eight plain
"Explain ..." prompts both models run to the 768-token cap (517 and 498 words), so v2 does not turn every
reply terse. Its math and knowledge replies are shorter at the same pass rate.

Ten items of each kind also ran with thinking on. v2 still reasons there (48 to 695 thinking tokens per kind,
against 110 to 715 for the base model), and math and tool calls pass at the same rate (9 of 10 and 10 of 10 for
both). Most of the other replies hit the cap inside the reasoning, so that part says nothing more.

This is one seed on 100 items per public set, so it would show a clear drop and not a small one.

```bash
modal run brief/modal_app.py::regress
modal run brief/modal_app.py::regress --adapter /mnt/halo/checkpoints/brief-v2/checkpoint-177
```

## Data v2 against the terse prompt on fresh items, 2026-12-03

`eval_dev` has 144 items, too few to settle a gap of 0.02. This run uses 432 fresh items from the eval families
(seed 777, 18 per family and level, none in a fixed set), thinking off, sampling seeds 0 and 1.

| Model | System prompt | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|---|
| base | terse | 0.708 (0.009) | 0.942 (0.007) | 171 |
| data v2, checkpoint-177 | none | 0.739 (0.004) | 0.969 (0.002) | 162 |

`compare.py` averages each item over the seeds, takes v2 minus base item by item, and resamples the items:

| Difference, v2 minus base with the terse prompt | value | 95% interval |
|---|---|---|
| budget_avg_acc | +0.031 | +0.013 to +0.050 |
| correct within 2,048 | +0.027 | +0.007 to +0.047 |

Both intervals stay above zero. The largest family gap is `schedule`, 0.951 correct against 0.792. v2 was
chosen on `eval_dev`, and these items played no part in that. The unprompted base model has not been scored on
them.

```bash
modal run brief/modal_app.py::baseline --set eval_dev --fresh-seed 777 --per-cell 18 --seeds 0,1 --thinking off \
    --batch-size 72 --adapter /mnt/halo/checkpoints/brief-v2/checkpoint-177
modal run brief/modal_app.py::baseline --set eval_dev --fresh-seed 777 --per-cell 18 --seeds 0,1 --thinking off \
    --batch-size 72 --system-prompt '<terse>'
python brief/compare.py <v2 output directory> <base output directory>
```

## Data v3, 2026-12-04

One mechanism changed against v2, in two places: how a prompt earns the right to supply a row.

- The terse prompt was sampled with two more seeds over all 1,080 train problems, so it has four samples of
  each problem to get right, not two. It is right every time on 854 problems (894 with two samples).
- In v2 a "be brief" reply cut at the sampling cap counted as a miss, and the problem left the set. The 117
  problems with a cut "be brief" sample and no finished wrong one were sampled again with that prompt at a cap
  of 1,536 tokens, two seeds (`run_eval.py --ids`). 227 of the 234 replies finished, 204 are correct, and 93
  problems are right both times. The new directory is a third source for the rule.

| Set | rows | from terse | from "be brief" | from the resample | problems dropped | mean tokens | mean tokens, levels 1 to 4 |
|---|---|---|---|---|---|---|---|
| v2 | 979 | 890 | 89 | 0 | 101 | 183 | 125 |
| v3 | 1,024 | 852 | 112 | 60 | 56 | 214 | 142 |

The LoRA trained from the base model for 3 epochs, 177 steps, with `max_length` 1,536
(`configs/v3-gemma4-26b-a4b-lora.yaml`); the longest row renders to 1,499 tokens.

The 432 fresh items of the section above, thinking off, sampling seeds 0 and 1:

| Model | System prompt | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|---|
| data v2, checkpoint-177 | none | 0.739 (0.004) | 0.969 (0.002) | 162 |
| data v3, checkpoint-177 | none | 0.723 (0.001) | 0.961 (0.003) | 168 |

| Difference, v3 minus v2 | value | 95% interval |
|---|---|---|
| budget_avg_acc | -0.015 | -0.030 to -0.000 |
| correct within 2,048 | -0.008 | -0.025 to +0.009 |

v3 is not better. Its replies are a little longer and no more accurate, so it loses at every budget. By family
its accuracy is 0.910 against 0.951 on `schedule`, 0.944 against 0.972 on `ledger`, 0.979 against 0.965 on
`logic_order` and 0.931 against 0.924 on `grid_walk`; none of these is clear of the noise on 72 items. A
stricter test of the teacher's replies on the train families did not make the student more accurate on the
eval families. v3 was not scored on `eval_dev` and has no regression check. v2 stays the candidate.

```bash
modal run brief/modal_app.py::baseline --set infamily_test --fresh-seed 4004 --per-cell 30 --seeds 2,3 \
    --thinking off --batch-size 72 --max-new-tokens 600 --system-prompt '<terse>'      # levels 1 to 4
modal run brief/modal_app.py::baseline --set infamily_test --fresh-seed 4004 --per-cell 30 --seeds 2,3 \
    --levels 5,6,7,8 --families arith_chain,date_offset,code_trace --thinking off --batch-size 72 \
    --max-new-tokens 1024 --system-prompt '<terse>'
modal run brief/modal_app.py::baseline --set infamily_test --fresh-seed 4004 --per-cell 30 --seeds 0,1 \
    --levels 1,2,3,4,5,6,7,8 --families code_trace,date_offset,base_mod --thinking off --batch-size 60 \
    --max-new-tokens 1536 --system-prompt '<be brief>' --ids <the 117 ids, comma-separated>
modal run brief/modal_app.py::train --completions <the five directories under brief_eval, comma-separated> \
    --config brief/configs/v3-gemma4-26b-a4b-lora.yaml --name brief-v3 --selection reliable
modal run brief/modal_app.py::baseline --set eval_dev --fresh-seed 777 --per-cell 18 --seeds 0,1 --thinking off \
    --batch-size 72 --adapter /mnt/halo/checkpoints/brief-v3/checkpoint-177
python brief/compare.py <v3 output directory> <v2 output directory>
```

## Data v2 on eval_test, 2026-12-04

`eval_test` was not used for any choice before this run. 480 items, thinking off, one sampling seed (seed 0),
so there is no spread over seeds in this table. The eval's default is three seeds.

| Model | System prompt | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|---|
| base | none | 0.432 | 0.988 | 527 |
| base | "Be brief. ..." | 0.617 | 0.983 | 267 |
| base | terse | 0.697 | 0.938 | 170 |
| data v2, checkpoint-177 | none | 0.739 | 0.983 | 173 |

Correct within each budget:

| Model | System prompt | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|---|
| base | none | 0.000 | 0.000 | 0.052 | 0.615 | 0.938 | 0.988 |
| base | "Be brief. ..." | 0.033 | 0.154 | 0.640 | 0.910 | 0.979 | 0.983 |
| base | terse | 0.152 | 0.473 | 0.796 | 0.892 | 0.931 | 0.938 |
| data v2, checkpoint-177 | none | 0.194 | 0.506 | 0.844 | 0.927 | 0.981 | 0.983 |

Differences per item from `compare.py`, with a 95% interval from 10,000 resamples of the 480 items:

| Difference, v2 minus | budget_avg_acc | correct within 2,048 |
|---|---|---|
| base with no prompt | +0.307 (+0.293 to +0.321) | -0.004 (-0.019 to +0.010) |
| base with "be brief" | +0.123 (+0.109 to +0.137) | 0.000 (-0.015 to +0.015) |
| base with the terse prompt | +0.042 (+0.023 to +0.063) | +0.046 (+0.023 to +0.071) |

v2 with no system prompt is ahead of the terse prompt at every budget, and ahead of "be brief" at every budget
up to 1,024; at 2,048 those two are level. The terse prompt gets its short replies by giving up accuracy
(0.750 correct on `schedule`), and v2 does not (0.975).

The unprompted base model was also scored on the 432 fresh items of the earlier section, seed 0: 0.437, 0.998
correct, 521 tokens. Against it v2 (two seeds) leads by 0.302 (+0.285 to +0.318) and is 2.9 points less
accurate (-0.043 to -0.016). So the two item sets disagree on what v2 costs in accuracy: 0.4 points on
`eval_test`, inside the noise, and 2.9 points on the fresh items, outside it. On `eval_test` the base model
loses 3 of its 6 misses to the 2,049-token cap.

```bash
modal run brief/modal_app.py::baseline --set eval_test --seeds 0 --thinking off --batch-size 72
modal run brief/modal_app.py::baseline --set eval_test --seeds 0 --thinking off --batch-size 72 \
    --system-prompt '<be brief>'                                                      # and '<terse>'
modal run brief/modal_app.py::baseline --set eval_test --seeds 0 --thinking off --batch-size 72 \
    --adapter /mnt/halo/checkpoints/brief-v2/checkpoint-177
modal run brief/modal_app.py::baseline --set eval_dev --fresh-seed 777 --per-cell 18 --seeds 0 --thinking off \
    --batch-size 72
python brief/compare.py <v2 output directory> <base output directory>
```
