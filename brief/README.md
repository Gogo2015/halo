# brief

Halo Competition, track `ft-gemma`. Model: `google/gemma-4-26B-A4B-it`.

Goal: the same answers in fewer generated tokens. A local model that reasons for 2,000 tokens on a problem that
needs 200 is slow for no gain. The tuned model should keep the base model's accuracy on multi-step problems and
spend fewer completion tokens, reasoning included.

Status, 2026-12-07: **v2 dual-mode SDPG 50/50 soup (`gemma-v2-direct-step190-50-50`)** is the candidate. On
locked `eval_test` (480 items, three seeds, no system prompt, transformers + PEFT, 1× H200) with **thinking off** it
scores **0.7491 ± 0.0067** (`@128=0.6146`), against 0.4340 for the base model, 0.6147 under "be brief", 0.6963 under
terse, and 0.7263 for v1 SFT (`brief-v2`), in **154.0 tokens** against 524.1 (and 174.5 for v1 SFT). Accuracy within
2,048 tokens is 0.9542 against 0.9917 for the unprompted base model and 0.9681 for v1 SFT. With **thinking on** on
`eval_test` it scores **0.7150 ± 0.0107** (0.9431 correct, 180.2 tokens, 173.4 thinking tokens), against 0.0552 for
base and 0.2901 for v1 SFT on `eval_dev`. On 500 GSM8K and 500 MMLU questions (transformers, seed 0) it scores 0.926
in 102.2 tokens on GSM8K (beating base 0.910/218.9t and v1 0.920/147.2t), 0.796 in 206.3 tokens on MMLU (vs base
0.822/336.0t), 0.9792 on 48 checked format instructions, and 0.950 on 20 tool calls (1.000 through vLLM).

The sets the configs train on are in `train/`, the eval sets in `data/`, and a summary of every run in
`results/`. The writeup is `competition/space/index.html`.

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
| thinking on | 0.055 (0.004) | 0.275 (0.028) | 0.725 | 1,867 |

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

The base model is scored five ways: thinking on, thinking on with Halo's `Reasoning effort: low` line,
thinking off, and thinking off under two system prompts that ask for a short reply. The baseline in the
manifest is thinking off with no system prompt, which is what the eval command gives for the base model and
the best of the three settings that need no prompt. The two prompted scores are listed beside it. A tuned
model has to beat a prompt change, not only the default.

The judged command, inside the Halo image, from the root of the checkout:

```bash
python brief/run_eval.py --model google/gemma-4-26B-A4B-it --thinking off --batch-size 72        # base model
python brief/run_eval.py --model google/gemma-4-26B-A4B-it --thinking off --batch-size 72 \
    --adapter <adapter: a Hub ID or a directory>                                                 # tuned model
```

It scores `eval_test` on seeds 0 1 2 and writes completions and `summary.json` under `/tmp/brief_eval`. On one
H100 a seed takes about 27 minutes for the base model and 20 for the tuned one.

## On Modal

`modal_app.py` runs each step in Halo's public image on one H100, with results on the volume `halo-runs`:

```bash
modal run brief/modal_app.py::baseline      # the eval: base model on eval_dev, 3 seeds. --adapter for a tuned one
modal run brief/modal_app.py::smoke         # 20 LoRA steps, then the eval with the adapter
modal run brief/modal_app.py::train         # build a training set from sampled replies, then Halo SFT
modal run brief/modal_app.py::regress       # GSM8K, MMLU, format instructions and tool calls
modal run brief/modal_app.py::merge         # fold an adapter into the base weights
modal run brief/modal_app.py::served        # the eval through Halo's vLLM image
```

Training needs no Modal. Inside the Halo image, from the root of the checkout:

```bash
halo launch sft brief/configs/v2-gemma4-26b-a4b-lora.yaml -n 1 --output_dir=/tmp/brief-v2 --report_to=none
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
"Explain ..." prompts both models write about 500 words (517 and 498), so v2 does not turn every reply terse.
Of the 56 instruction replies, 4 of the base model's and 5 of v2's reach the 768-token cap. Its math and knowledge replies are shorter at the same pass rate.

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

`eval_test` was not used for any choice before this run. 480 items, thinking off, sampling seeds 0 1 2, mean
and sample standard deviation over the seeds. Seed 0 ran first, and seeds 1 and 2 in later jobs with
`--seeds 1,2`; `results/eval_test/*/summary.json` is built from the three completion files with the eval's
own `summarize` and `across_seeds`.

| Model | System prompt | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|---|
| base | none | 0.434 (0.003) | 0.992 (0.006) | 524 |
| base | "Be brief. ..." | 0.615 (0.002) | 0.983 (0.002) | 263 |
| base | terse | 0.696 (0.005) | 0.942 (0.007) | 174 |
| data v2, checkpoint-177 | none | 0.726 (0.011) | 0.968 (0.015) | 175 |

Correct within each budget, mean over the seeds:

| Model | System prompt | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|---|
| base | none | 0.000 | 0.000 | 0.050 | 0.615 | 0.947 | 0.992 |
| base | "Be brief. ..." | 0.034 | 0.162 | 0.622 | 0.910 | 0.977 | 0.983 |
| base | terse | 0.156 | 0.466 | 0.793 | 0.888 | 0.933 | 0.942 |
| data v2, checkpoint-177 | none | 0.191 | 0.490 | 0.833 | 0.915 | 0.960 | 0.968 |

![Correct within a token budget, eval_test](results/eval_test/budget_curve.svg)

Differences per item, averaged over the seeds, from `compare.py`, with a 95% interval from 10,000 resamples
of the 480 items:

| Difference, v2 minus | budget_avg_acc | correct within 2,048 |
|---|---|---|
| base with no prompt | +0.292 (+0.279 to +0.305) | -0.024 (-0.035 to -0.013) |
| base with "be brief" | +0.112 (+0.099 to +0.124) | -0.015 (-0.028 to -0.002) |
| base with the terse prompt | +0.030 (+0.017 to +0.044) | +0.026 (+0.009 to +0.044) |

v2 with no system prompt is ahead of all three at 64, 128 and 256 tokens, and ahead of the terse prompt at
every budget. At 512 it is level with the "be brief" prompt (0.915 against 0.910). It is not free. At 1,024
and 2,048 the "be brief" prompt is ahead of it, and at 2,048 so is the unprompted base model: v2 is 2.4 points
less accurate than the base model, and the interval stays below zero. Seed 0 alone showed 0.4 points, by
luck: v2's accuracy on the three seeds is 0.983, 0.967 and 0.954.

Where v2 loses accuracy: `ledger` 0.933, `logic_order` 0.954, `grid_walk` 0.958 and `schedule` 0.963, and by
level 0.983, 0.981, 0.972 and 0.936. `seq_next` and `unit_rate` stay at 1.000. The terse prompt loses more and
mostly in one place, 0.771 on `schedule`. The base model misses 12 of its 1,440 replies, and 7 of those are
cut at the 2,049-token cap.

The unprompted base model was also scored on the 432 fresh items of the earlier section, seed 0: 0.437, 0.998
correct, 521 tokens. Against it v2 (two seeds) leads by 0.302 (+0.285 to +0.318) and is 2.9 points less
accurate (-0.043 to -0.016). The two item sets agree on what v2 costs.

```bash
modal run brief/modal_app.py::baseline --set eval_test --seeds 0,1,2 --thinking off --batch-size 72
modal run brief/modal_app.py::baseline --set eval_test --seeds 0,1,2 --thinking off --batch-size 72 \
    --system-prompt '<be brief>'                                                      # and '<terse>'
modal run brief/modal_app.py::baseline --set eval_test --seeds 0,1,2 --thinking off --batch-size 72 \
    --adapter /mnt/halo/checkpoints/brief-v2/checkpoint-177
modal run brief/modal_app.py::baseline --set eval_dev --fresh-seed 777 --per-cell 18 --seeds 0 --thinking off \
    --batch-size 72
python brief/compare.py <v2 output directory> <base output directory>
python brief/plot_budget_curve.py --out brief/results/eval_test/budget_curve.svg \
    --run "<label>=<output directory>"                                                # once per curve
```

## GSM8K and MMLU, 500 questions each, 2026-12-04

The regression check above has 100 questions per public set. This run has 500 GSM8K test problems and 500 MMLU
test questions (`regress.py --public-items 500 --kinds math knowledge`), asked with no format instruction, one
sampling seed, thinking off, cap 768 tokens. Nothing in the training data looks like either set.

| Kind | Model | System prompt | passes | mean tokens | median tokens |
|---|---|---|---|---|---|
| math (GSM8K) | base | none | 0.910 | 219 | 204 |
| math (GSM8K) | base | terse | 0.956 | 51 | 44 |
| math (GSM8K) | data v2 | none | 0.920 | 147 | 134 |
| knowledge (MMLU) | base | none | 0.822 | 336 | 310 |
| knowledge (MMLU) | base | terse | 0.788 | 48 | 22 |
| knowledge (MMLU) | data v2 | none | 0.808 | 246 | 230 |

Differences per question from `compare.py`, with a 95% interval from 10,000 resamples of the 500 questions:

| Difference, v2 minus | Kind | passes | tokens |
|---|---|---|---|
| base with no prompt | math | +0.010 (-0.008 to +0.030) | -72 (-76 to -67) |
| base with no prompt | knowledge | -0.014 (-0.040 to +0.012) | -90 (-96 to -85) |
| base with the terse prompt | math | -0.036 (-0.060 to -0.012) | +96 (+91 to +101) |
| base with the terse prompt | knowledge | +0.020 (-0.014 to +0.054) | +197 (+187 to +208) |

Against the unprompted base model v2 writes a third fewer tokens on GSM8K and a quarter fewer on MMLU, and its
pass rate is inside the noise on both. The habit carries to questions that are not like the training problems,
at a smaller size: on the eval families v2 writes a third of the base model's tokens.

On these sets the terse prompt does better than v2. It answers GSM8K in 51 tokens and passes more often than
either model (0.956), and it answers MMLU in 48. So on short, familiar questions a system prompt is the
cheaper tool. v2's case is the multi-step problems of the eval, where the same prompt costs five points of
accuracy, and the setting where the caller cannot set a system prompt.

```bash
modal run brief/modal_app.py::regress --public-items 500 --kinds math,knowledge --thinking-on-items 0
modal run brief/modal_app.py::regress --public-items 500 --kinds math,knowledge --thinking-on-items 0 \
    --adapter /mnt/halo/checkpoints/brief-v2/checkpoint-177
modal run brief/modal_app.py::regress --public-items 500 --kinds math,knowledge --thinking-on-items 0 \
    --system-prompt '<terse>'
python brief/compare.py <v2 regress directory> <base regress directory>
```

## Thinking on, 2026-12-04

Every training row has thinking off, and the headline numbers are thinking off. This run asks what the adapter
does when the caller turns thinking on: `eval_dev`, 144 items, seeds 0 1 2, cap 2,049 tokens, reasoning
counted.

| Model | budget_avg_acc | correct within 2,048 | mean tokens | of which thinking | cut at the cap |
|---|---|---|---|---|---|
| base | 0.055 (0.004) | 0.275 (0.028) | 1,867 | 1,749 | 0.725 |
| data v2, checkpoint-177 | 0.290 (0.007) | 0.868 (0.018) | 1,010 | 937 | 0.130 |

v2 minus the base model: +0.235 (+0.217 to +0.252) on the headline and +0.593 (+0.530 to +0.655) on accuracy.

The base model with thinking on reasons through the whole budget on most of these items and never answers:
all 313 of its misses are replies cut at the cap. v2 thinks for about half as long and answers 87% of the
items inside the cap; 56 of its 57 misses are cut replies. It was not trained on any reasoning, so this is a
side effect and it was not chosen for. With thinking off v2 scores 0.718 on the same items, so thinking on is
still the wrong setting for this kind of problem: it costs six times the tokens and loses accuracy to the cap.

```bash
modal run brief/modal_app.py::baseline --set eval_dev --seeds 0,1,2 --thinking on --batch-size 72 \
    --adapter /mnt/halo/checkpoints/brief-v2/checkpoint-177
```

## Which of v2's two changes helped, 2026-12-04

v2 changed two things against v1 at once: 360 longer problems in the pool, and the `reliable` selection. One
more run separates them. It takes the v2 pool and the v1 rule, the shortest correct reply with no reliability
test (`build_train.py --selection shortest --seeds 0 1`): 1,060 rows, mean 206 tokens, 3 epochs, 210 steps
(`configs/v2-shortest-gemma4-26b-a4b-lora.yaml`). v1 itself had not been scored on the fresh items either.

The 432 fresh items, thinking off, no system prompt, sampling seeds 0 and 1:

| Training set | pool | rule | rows | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|---|---|---|
| v1, checkpoint-126 | 720 problems | shortest | 714 | 0.741 (0.002) | 0.953 (0.002) | 147 |
| the extra run, checkpoint-210 | 1,080 problems | shortest | 1,060 | 0.732 (0.008) | 0.951 (0.000) | 154 |
| v2, checkpoint-177 | 1,080 problems | reliable | 979 | 0.739 (0.004) | 0.969 (0.002) | 162 |

| Difference | what it isolates | budget_avg_acc | correct within 2,048 |
|---|---|---|---|
| the extra run minus v1 | the longer problems | -0.009 (-0.025 to +0.007) | -0.001 (-0.020 to +0.017) |
| v2 minus the extra run | the reliable rule | +0.007 (-0.008 to +0.022) | +0.017 (0.000 to +0.036) |
| v2 minus v1 | both | -0.002 (-0.016 to +0.012) | +0.016 (0.000 to +0.032) |

Neither change moved the headline: the three sets score the same within the noise. The longer problems alone
did nothing. The reliable rule is where v2's accuracy comes from, 1.7 points, with an interval that ends at
zero. Its replies are 8 tokens longer, so the headline stays where it was. v2 stays the candidate
because the task is the same answers in fewer tokens, and at an equal headline it is the most accurate of the
three. On `eval_dev` v2 led v1 by 0.019 on the headline, inside that set's noise; these 432 items say that
lead was not real.

The fixed part of the method does the work: the base model's short correct replies, trained on with the system
prompt removed. All three sets beat the terse prompt on these items (0.708).

```bash
modal run brief/modal_app.py::train --completions <the four directories under brief_eval, comma-separated> \
    --config brief/configs/v2-shortest-gemma4-26b-a4b-lora.yaml --name brief-v2-shortest --seeds 0,1
modal run brief/modal_app.py::baseline --set eval_dev --fresh-seed 777 --per-cell 18 --seeds 0,1 --thinking off \
    --batch-size 72 --adapter /mnt/halo/checkpoints/brief-v2-shortest/checkpoint-210  # and brief-v1/checkpoint-126
python brief/compare.py <one output directory> <the other>
```

## Through vLLM, 2026-12-04

The numbers above come from transformers `generate` with the adapter loaded through PEFT. A served model goes
through another engine, so this run repeats `eval_test` through Halo's vLLM image
(`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, vLLM 0.32.0, `--moe-backend triton`, one H100) with
`run_eval.py --backend served`. The tuned model is served as a merged checkpoint: Halo's
`scripts/after_training/merge_peft_adapters.py` folds the adapter into the base weights, and the merged
directory gets the base model's own chat template back in place of the training one.

480 items, thinking off, no system prompt, seeds 0 1 2, 64 requests in flight:

| Model | Engine | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|---|
| base | transformers | 0.434 (0.003) | 0.992 (0.006) | 524 |
| base | vLLM | 0.434 (0.005) | 0.994 (0.001) | 522 |
| data v2, adapter | transformers | 0.726 (0.011) | 0.968 (0.015) | 175 |
| data v2, merged | vLLM | 0.731 (0.007) | 0.976 (0.006) | 170 |

Through vLLM the tuned model leads by 0.297 (+0.284 to +0.310) and is 1.9 points less accurate (-0.030 to
-0.008). The result does not depend on the engine, and the merged checkpoint behaves like the adapter.

The server's `usage.completion_tokens` counts the end token of a finished reply and the transformers backend
does not, so the served backend takes one token off a finished reply. With that, a reply's count is the length
of its text in tokens on both engines (checked on 200 replies each). A request's seed is derived from the
sampling seed and the item, so the two engines do not draw the same samples, and a served run does not
repeat itself exactly.

```bash
modal run brief/modal_app.py::merge --adapter /mnt/halo/checkpoints/brief-v2/checkpoint-177 \
    --out /mnt/halo/merged/brief-v2
modal run brief/modal_app.py::served --set eval_test --seeds 0,1,2
modal run brief/modal_app.py::served --set eval_test --seeds 0,1,2 --model /mnt/halo/merged/brief-v2
```

## From a clean clone, 2026-12-04

A check that the commands the manifest names give the result from the repository alone. A fresh clone of the
branch, Halo's unmodified image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, one H100, no token.

Retraining. `modal_app.py::train` rebuilt the training set from the sampled replies and it came out
byte-identical to `train/brief-v2_sft.jsonl`. The run's loss follows the first run's to within 0.0007 at
every logged step. The retrained adapter on `eval_test`, three seeds:

| Adapter | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|
| the first run, `brief-v2/checkpoint-177` | 0.726 (0.011) | 0.968 (0.015) | 175 |
| the rerun, `brief-v2-rerun/checkpoint-177` | 0.731 (0.003) | 0.969 (0.005) | 168 |

The rerun minus the first run: +0.004 (-0.004 to +0.013) on the headline and +0.001 (-0.010 to +0.011) on
accuracy. The rerun minus the base model: +0.297 (+0.284 to +0.309) and -0.023 (-0.035 to -0.012).

The training command by itself, with the clone mounted at `/workspace` and no environment variable set, ran
177 steps and saved the adapter in 335 seconds, model load included, and wrote nothing into the checkout:

```bash
halo launch sft brief/configs/v2-gemma4-26b-a4b-lora.yaml -n 1 --output_dir=/tmp/brief-v2 --report_to=none
```

The short check the manifest's `run.command` runs, 48 evenly spaced `eval_test` items at seed 0:

```bash
python brief/run_eval.py --model google/gemma-4-26B-A4B-it --thinking off --limit 48 --seeds 0 --batch-size 48 \
    --adapter <adapter>
```

| Model | budget_avg_acc | correct within 2,048 | mean tokens |
|---|---|---|---|
| base | 0.434 | 1.000 | 508 |
| the first run's adapter | 0.694 | 0.938 | 162 |

With an empty model cache it took 336 seconds: 161 for the 49 GB download and 135 for the 715 generation
steps. It peaks at 62 GiB. A second run with the model cached took 216 seconds and gave the same score, so
the slice repeats exactly on the same hardware. A slice of 48 items at one seed is a smoke test and not a measurement: the same
adapter scores 0.731 on 96 items and 0.726 on all 480 at three seeds.

Two things the clean runs found. A batch of 96 runs out of memory on an 80 GB H100 for the base model, and
for the adapter too unless `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set, which the Modal image
did and the plain image does not. `run_eval.py` now sets it when the caller has not, and the judged commands
use batches of 72 and 48. `halo launch` reads the dataset path against `/workspace`, so the checkout has to be
mounted there, as Halo's own launcher mounts it.

## v2: 3× Dual-Mode SDPG + Exact 50/50 LoRA Soup, 2026-12-07

Upgrades `ft-gemma` from single-mode SFT (`brief-v2`, 979 rows, thinking off only) to **dual-mode
privileged-context self-distillation (Halo `self-distill` / SDPG)** at 3× problem scale plus exact 50/50 LoRA
souping (`brief/compose_lora.py`).

### Data & training

- **Pool**: 3,240 unique `TRAIN_FAMILIES` problems (`fresh4004` + `fresh5005`, levels 1–8) sampled from base
  `google/gemma-4-26B-A4B-it` in both `thinking=off` and `thinking=on` modes under concise `direct` and
  `be brief` prompts (16,010 samples, 14,907 correct). Filtered by
  `brief/build_train.py --selection reliable --max-tokens 1024 --drop-prompt-leaks` to **6,100 clean dual-mode
  rows** (mean 211.7 tokens, max 987), hosted at `Gogo2015/brief-gemma-v2-data` and rendered via
  `brief/templates/gemma4-dual-mode.jinja`.
- **Two complementary SDPG arms** (`r=32, lora_alpha=64` on attention + dense shared MLP `q/k/v/o_proj` and
  `mlp.gate/up/down_proj`, vision tower excluded, `sdpg_loss: jensen_shannon`, `sdpg_jsd_beta: 0.5`,
  `lr: 3.5e-5`, 1.5 epochs = 287 steps, seed 0):
  1. `brief/configs/gemma-v2-direct-3x-sdpg.yaml` (`checkpoint-287`, `sdpg_beta_base: 2.0`): concise-working hint
     driving `@128` past 61%.
  2. `brief/configs/gemma-v2-step-3x-sdpg.yaml` (`checkpoint-190`, `sdpg_beta_base: 1.5`): word-safe step-by-step
     hint preventing `logic_order` name-abbreviation loops and protecting MMLU/format accuracy.
- **Exact 50/50 LoRA soup**: `brief/compose_lora.py --weight-first 0.5 --weight-second 0.5` concatenates both
  rank-32 adapters into a single exact `r=64, lora_alpha=128` PEFT adapter directly on
  `google/gemma-4-26B-A4B-it` (`Gogo2015/gemma-4-26B-A4B-it-brief-v2-lora`).

### Selection sweeps (vLLM 0.32.0 on 1× H200)

| Candidate | `eval_dev` off | `eval_dev` on | `fresh777` off (2 seeds) | `fresh777` on (2 seeds) | GSM8K (n=500) | MMLU (n=500) | Format (48) | Tools (20) |
|---|---|---|---|---|---|---|---|---|
| `step3x-190` | 0.7342 / 95.1% | 0.7041 / 94.9% | 0.7417 / 97.6% | 0.7056 / 96.1% | 0.930 (109t) | 0.800 (217t) | 0.958 | 1.000 |
| `step3x-287` | 0.7253 / 95.1% | 0.6921 / 94.0% | 0.7450 / 98.3% | 0.7014 / 95.6% | 0.926 (110t) | 0.792 (217t) | 0.979 | 1.000 |
| `step-soup-50-50` | 0.7160 / 94.0% | 0.6968 / 95.1% | 0.7369 / 96.4% | 0.6879 / 93.1% | 0.918 (118t) | 0.810 (227t) | 1.000 | 1.000 |
| `ds-287-50-50` | 0.7276 / 94.0% | 0.6840 / 91.2% | 0.7477 / 97.2% | 0.7051 / 94.4% | 0.924 (107t) | 0.794 (217t) | 0.979 | 1.000 |
| **`ds-190-50-50` (selected)** | 0.7265 / 94.7% | 0.6894 / 92.6% | **0.7533 / 97.5%** | 0.6985 / 94.2% | 0.924 (106t) | 0.804 (217t) | 0.958 | 1.000 |

### Locked canonical `eval_test` & `regress` (transformers + PEFT on 1× H200)

`eval_test` (480 items, seeds 0 1 2, batch 96, no system prompt):

| Mode | `budget_avg_acc` | `@64` | `@128` | `@256` | `@512` | `@1024` | `@2048` (`accuracy`) | mean tokens | thinking tokens |
|---|---|---|---|---|---|---|---|---|---|
| **thinking off** | **0.7491 (0.0067)** | 0.1993 | 0.6146 | 0.8597 | 0.9188 | 0.9479 | 0.9542 (0.0072) | 154.0 (5.9) | 6.3 |
| **thinking on** | **0.7150 (0.0107)** | 0.1535 | 0.5396 | 0.8347 | 0.8861 | 0.9333 | 0.9431 (0.0098) | 180.2 (3.8) | 173.4 |

Canonical HF `regress` (n=500 math/knowledge, cap 768, seed 0, `results/regress/gemma-v2-final-regress-n500/summary.json`):
- `thinking_off`: GSM8K **0.926** (102.2t, 0% trunc), MMLU **0.796** (206.3t, 0.2% trunc), Format **0.9792** (208.9t; `open` plain Explain = 468 words), Tools **0.950** (19/20; 20/20 on vLLM).
- `thinking_on` (n=10): GSM8K **1.00** (159.7t), MMLU **0.90** (365.8t), Format **0.80**, Tools **0.90**.

### Through vLLM 0.32.0 & `run.command` verification (1× H200)

`eval_test` through Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, LoRA served on 1× H200,
480 items, seeds 0 1 2):
- **thinking off**: `0.7399 ± 0.0088`, `acc = 0.9569 ± 0.0067`, `160.0t` (`2.6t` thinking), `@128=0.5924` (vs base `0.4339` and v1 merged `0.7310`).
- **thinking on**: `0.7097 ± 0.0108`, `acc = 0.9375 ± 0.0178`, `178.2t` (`171.8t` thinking).

`run.command` 48-item slice verification (`results/repro_h200/`, 1× H200, Halo 1.3.0 image, Hub adapter
`Gogo2015/gemma-4-26B-A4B-it-brief-v2-lora`, same job, `clean_workspace=True`):
- Base model: `0.43403` (`1.000` acc, `508.2t`) — `243 s` cold (with model download) / `215 s` cached (identical score).
- v2 Hub adapter: **`0.72917`** (`0.95833` acc, `145.9t`) — `139 s` cached (beats v1 SFT slice `0.69444`).

```bash
# Retrain both SDPG arms from Hub dataset and compose 50/50 soup
hf download Gogo2015/brief-gemma-v2-data gemma-v2-direct-3x-sdpg.jsonl --repo-type dataset --local-dir /tmp/brief-data
halo launch self-distill brief/configs/gemma-v2-direct-3x-sdpg.yaml -n 1 \
    --dataset=/tmp/brief-data/gemma-v2-direct-3x-sdpg.jsonl --output_dir=/tmp/gemma-v2-direct --report_to=none
halo launch self-distill brief/configs/gemma-v2-step-3x-sdpg.yaml -n 1 \
    --dataset=/tmp/brief-data/gemma-v2-direct-3x-sdpg.jsonl --output_dir=/tmp/gemma-v2-step --report_to=none
python brief/compose_lora.py --first /tmp/gemma-v2-direct/checkpoint-287 \
    --second /tmp/gemma-v2-step/checkpoint-190 --weight-first 0.5 --weight-second 0.5 --out /tmp/gemma-v2-soup

# Evaluate locked eval_test (thinking off and on) via brief/hf_jobs.py or directly in Halo 1.3.0
python brief/run_eval.py --model google/gemma-4-26B-A4B-it --thinking off --batch-size 72 \
    --adapter Gogo2015/gemma-4-26B-A4B-it-brief-v2-lora
python brief/run_eval.py --model google/gemma-4-26B-A4B-it --thinking on --batch-size 72 \
    --adapter Gogo2015/gemma-4-26B-A4B-it-brief-v2-lora
```
