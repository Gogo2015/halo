# brief, gpt-oss

Halo Competition, track `ft-gpt-oss`. Model: `openai/gpt-oss-20b`.

Goal: the same answers in fewer generated tokens. gpt-oss always reasons before it answers, and at its default
effort it writes about 600 tokens on a problem it can solve in 200. The tuned model should keep the base
model's accuracy on multi-step problems and write fewer completion tokens, reasoning included, with no system
prompt and no effort setting from the caller.

Status, 2026-12-07: **v2 exact 50/50 soup of stabilized offline GRPO + 3× clean SFT (`gptoss-v7-soup-500-sft`)**
is the candidate. On locked `eval_test` (480 items, three seeds, default effort, no system prompt, transformers + PEFT,
1× H200) it scores **0.7234 ± 0.0030** against 0.4381 for the base model and 0.7016 for v1 SFT (`gptoss-v3-sft`,
**+0.0218**, 3.3× lower seed std). It writes **182.0 tokens** a reply against 583.9 for base (31% of base tokens) and
216.8 for v1 SFT, while raising accuracy within 2,048 tokens from 0.9243 (v1 SFT) to **0.9354 ± 0.0000** (449/480 on
all three seeds, vs 0.9514 for base). Through vLLM 0.32.0 it scores **0.7166 ± 0.0049** (0.9257 correct, 185.9 tokens)
vs 0.4256 for base and 0.6488 for base low+terse. On canonical HF `regress` (n=500, cap 1,024) it scores 0.880 GSM8K
(152.8t, 0% trunc), 0.720 MMLU (113.7t, 0% trunc), **0.9792** Format (matching base 0.9792, +4.2pp over v1 SFT), and
0.950 Tools (matching base 0.950; 1.000 on vLLM).

The eval, its problem generators and the tools here are the ones of my `ft-gemma` entry (branch `work`), and
that entry's configs, training sets and results are still in this folder. Everything named `gptoss-*` or
`gpt-oss-20b-*` belongs to this entry: configs in `configs/`, the sets the configs train on in `train/`, a
summary of every run in `results/`. The writeup is `competition/space/index.html`.

## The eval

- Problems come from generators in `tasks.py`: 12 families, 4 difficulty levels, one checkable answer each.
- Six families are for training (`TRAIN_FAMILIES`), six for the eval (`EVAL_FAMILIES`). They do not overlap, so
  the headline set tests problem types the model was never trained on.
- Scoring is exact match on the last `Answer:` line. No judge model, no API, standard library only.
- A completion counts toward `acc_at[B]` if it is correct and took at most B tokens. For gpt-oss the count is
  every token after the generation prompt: the analysis channel (its reasoning), the final channel and the
  markers between them. The headline is `budget_avg_acc`: the mean of `acc_at[B]` over B = 64, 128, 256, 512,
  1024, 2048.
- The answer is read from the final channel only. A reply with no final channel (a tool call, a commentary
  channel, reasoning that never closed) is wrong.
- Generation stops at 2,049 tokens, one past the largest budget. A completion cut there is wrong, so
  `accuracy` equals `acc_at[2048]`.
- Fixed sets in `data/`: `eval_dev` (144, for choosing settings), `eval_test` (480, headline),
  `infamily_test` (240, train families at unseen seeds). `--fresh-seed <n>` generates other items of the same
  kind.
- Sampling: temperature 1.0, top_p 0.95, top_k 64.
- Reasoning effort is a line of the system message that gpt-oss's chat template writes. With no `--effort` the
  template writes its default, `Reasoning: medium`. `--effort low` and `--effort high` set the others.

Two backends give the same score within the noise (0.644 and 0.651 for one adapter on `eval_dev`):

- `--backend hf`, the default: transformers `generate`, the adapter loaded through PEFT. The judged numbers come
  from it. A batch waits for its longest row, so a seed of `eval_test` takes 30 to 57 minutes on one H100.
- `--backend served_raw`: Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`), completions
  endpoint on token ids, with the same prompt and the same stop tokens. A seed of `eval_dev` takes about 15
  seconds. Sampling and
  every dev score below went through it. `modal_app.py::served` starts the server and runs it.

```bash
python brief/run_eval.py --model openai/gpt-oss-20b --batch-size 120                     # base model, eval_test
python brief/run_eval.py --model openai/gpt-oss-20b --batch-size 120 --adapter <adapter> # tuned model
python -m pytest brief/tests -q                                                          # CPU tests
```

"Terse" below is the system prompt "Use as few tokens as you can. Write only the calculations you need, with no
explanation, then the answer line." Numbers in brackets are the sample standard deviation over the sampling
seeds.

## Probe, 2026-12-04

Is there anything to gain? 48 evenly spaced `eval_dev` items, sampling seed 0, transformers path, one H100.

| Setting | budget_avg_acc | correct within 2,048 | mean completion tokens |
|---|---|---|---|
| effort high | 0.271 | 0.813 | 1,128 |
| effort medium, the default | 0.427 | 0.958 | 531 |
| effort low | 0.563 | 0.938 | 258 |
| effort medium, terse prompt | 0.549 | 0.938 | 334 |
| effort low, terse prompt | 0.635 | 0.896 | 190 |

At the default effort 470 of the 531 tokens are reasoning. The best setting a caller can reach with no
training is low effort with the terse prompt, and it is less accurate than the default, 0.896 against 0.958:
5 of its 48 replies were wrong, 2 of them a tool call or a commentary channel with no answer.

## Base model on eval_dev

144 items, seeds 0 1 2, through vLLM.

| Setting | budget_avg_acc | correct within 2,048 | mean completion tokens | of which reasoning |
|---|---|---|---|---|
| effort medium, the default | 0.416 (0.011) | 0.968 (0.004) | 626 | 551 |
| effort medium, terse prompt | 0.516 (0.014) | 0.958 (0.018) | 406 | 367 |
| effort low | 0.574 (0.023) | 0.942 (0.024) | 297 | 193 |
| effort low, terse prompt | 0.645 (0.014) | 0.919 (0.021) | 199 | 166 |

The first row is the baseline: what the eval command gives for the base model. The last row is the bar. A tuned
model that needs no prompt and no effort setting has to beat a caller who sets both.

```bash
modal run brief/modal_app.py::served --model openai/gpt-oss-20b --set eval_dev --seeds 0,1,2 \
    --settings low+sys,low,medium+sys,medium --system-prompt '<terse>'
```

## Sampling the base model, 2026-12-04

Both training arms learn from the base model's own replies. The pool is the 1,080 train-family problems of the
Gemma entry (fresh seed 4004: 30 per family and level at levels 1 to 4, and 30 per cell of `arith_chain`,
`date_offset` and `code_trace` at levels 5 to 8). Each problem is answered at four settings with three sampling
seeds: 12 replies a problem, 12,960 in all, 13 minutes through vLLM. Every reply is kept with its grade and
its length.

| Setting | problems | samples correct | cut at the cap | mean completion tokens |
|---|---|---|---|---|
| effort low | levels 1 to 4 | 0.896 | 0.000 | 300 |
| effort low, terse | levels 1 to 4 | 0.862 | 0.000 | 188 |
| effort medium | levels 1 to 4 | 0.906 | 0.077 | 656 |
| effort medium, terse | levels 1 to 4 | 0.925 | 0.025 | 445 |
| effort low | levels 5 to 8 | 0.711 | 0.002 | 564 |
| effort low, terse | levels 5 to 8 | 0.636 | 0.001 | 417 |
| effort medium | levels 5 to 8 | 0.652 | 0.331 | 1,362 |
| effort medium, terse | levels 5 to 8 | 0.745 | 0.168 | 1,009 |

10,718 of the 12,960 replies hold the right answer. 1,258 replies are off-format: cut at the cap, a tool call,
a commentary channel or a second analysis channel. Those count as wrong and never become a training reply,
which leaves 10,353 correct replies.

```bash
modal run brief/modal_app.py::served --model openai/gpt-oss-20b --set infamily_test --fresh-seed 4004 \
    --per-cell 30 --seeds 0,1,2 --settings low+sys,low,medium+sys,medium --system-prompt '<terse>'
modal run brief/modal_app.py::served --model openai/gpt-oss-20b --set infamily_test --fresh-seed 4004 \
    --per-cell 30 --seeds 0,1,2 --levels 5,6,7,8 --families arith_chain,date_offset,code_trace \
    --settings low+sys,low,medium+sys,medium --system-prompt '<terse>'
```

## The two arms

Both train the same LoRA (rank 16 on the attention projections `q_proj`, `k_proj`, `v_proj`, `o_proj`) on the
same sampled replies, with the system prompt and the effort setting removed from every row: a row's prompt is
what the eval sends at the default effort.

- **SFT, the baseline.** One reply per problem: the shortest correct one from a setting that got the problem
  right on every sample of at most 1,024 tokens (`build_train.py --selection reliable --max-tokens 1024`). The
  length filter runs before the reliability check, so a wrong or cut sample past 1,024 tokens does not rule its
  setting out: 32 of the 949 v3 rows come from such a setting. The model learns to
  write that reply.
- **Offline GRPO, the one change.** Every finished, on-format reply of a problem, right or wrong, with a
  reward. Halo's `OfflineGRPOTrainer` ranks the replies of one problem against each other and pushes the model
  toward the ones above the middle and away from the ones below. The reward is the metric with its steps
  smoothed (`scoring.budget_reward`): 0 for a wrong reply, 1 for a correct one of at most 64 tokens, and 1/6
  less for every doubling of its length. A problem whose replies all have the same reward teaches nothing and
  is left out.

Both run with `reset_sinks: false` and `attn_implementation: eager`. Halo's SFT default turns gpt-oss's
attention sinks off for training, while the eval and any server load the hub model with them on, so both arms
keep them live and frozen.

One setting in the SFT config is there for Halo 1.3.0, the version in the public image. Its SFT loss trains an
assistant span up to a turn terminator. gpt-oss closes its analysis channel with `<|end|>`, which is not one,
so a row trained only its final channel: 11 tokens a row in the smoke run. `eos_token: "<|end|>"` in the config
names it as one, and both channels train (244 tokens a row on the v1 set). Offline GRPO trains the whole reply
without it.

## SFT on data v1, 2026-12-04

949 rows, mean 240 tokens (180 at levels 1 to 4, 392 at levels 5 to 8). 549 rows come from low effort with the
terse prompt or without it at levels 1 to 4, and 32 from the default setting. 3 epochs, 714 steps, learning
rate 1e-4, 654 seconds on one H100 (`configs/gptoss-v1-sft.yaml`).

`eval_dev`, default effort, no system prompt, seeds 0 1 2, through vLLM:

| Checkpoint | budget_avg_acc | correct within 2,048 | mean completion tokens |
|---|---|---|---|
| 238, epoch 1 | 0.609 (0.015) | 0.921 (0.021) | 271 |
| 476, epoch 2 | 0.651 (0.004) | 0.958 (0.012) | 266 |
| 714, epoch 3 | 0.634 (0.002) | 0.961 (0.004) | 282 |

Epoch 2 on the transformers path: 0.644 (0.009), 0.951 (0.014), 259 tokens. So the tuned model with nothing set
is level with the best prompted setting of the base model (0.645) and more accurate than it (0.958 against
0.919). It does not beat it.

```bash
python brief/build_train.py --completions <the eight sampling folders> --selection reliable --max-tokens 1024 \
    --out brief/train/gptoss-v1_sft.jsonl --grpo-out brief/train/gptoss-v1_grpo.jsonl
modal run brief/modal_app.py::fit --config brief/configs/gptoss-v1-sft.yaml --name gptoss-v1-sft
modal run brief/modal_app.py::served --model openai/gpt-oss-20b --set eval_dev --seeds 0,1,2 --settings medium \
    --adapters /mnt/halo/checkpoints/gptoss-v1-sft/checkpoint-476
```

## Offline GRPO on data v1, 2026-12-04

1,049 problems, 10,381 replies, 1,013 of them with reward 0, mean reward 0.595. One optimizer step holds 8
replies, so one pass is 1,298 steps.

The first run used the settings of Halo's shipped offline GRPO recipe (`configs/gptoss-v1-grpo.yaml`: learning
rate 1e-4, `loss_type: dapo`, the floor under a below-median reply ramped from -0.5). `eval_dev` as above:

| Step | budget_avg_acc | correct within 2,048 | mean completion tokens |
|---|---|---|---|
| 100 | 0.166 (0.017) | 0.208 (0.018) | 983 |
| 200 | 0.409 (0.044) | 0.530 (0.052) | 242 |
| 300 | 0.335 (0.010) | 0.396 (0.012) | 1,015 |
| 400 | 0.554 (0.058) | 0.729 (0.061) | 282 |
| 600 | 0.606 (0.002) | 0.801 (0.004) | 228 |
| 800 | 0.592 (0.022) | 0.759 (0.028) | 394 |
| 1,000 | 0.571 (0.032) | 0.762 (0.040) | 310 |
| 1,298 | 0.603 (0.007) | 0.808 (0.014) | 252 |

The model lost its accuracy inside the first 100 steps and never got it back. Three more runs changed one
thing or two against that recipe, all on the same set:

| Run | step 200 | step 600 | step 1,000 | step 1,298 |
|---|---|---|---|---|
| learning rate 1e-5 | 0.661, 0.847 | 0.173, 0.206 | 0.208, 0.250 | 0.278, 0.331 |
| `loss_type: grpo`, floor fixed at -1.0, learning rate 2e-5 | 0.695, 0.854 | 0.635, 0.822 | 0.621, 0.803 | 0.628, 0.799 |
| the same with `policy_gradient_formulation: reinforce` | 0.630, 0.889 | 0.502, 0.655 | 0.470, 0.625 | 0.512, 0.669 |

Each cell is `budget_avg_acc`, then the share correct. Every run is best near step 200 and gets worse after
it. The best point, 0.695, is above SFT's 0.651 and ten points less accurate. `loss_type: grpo` averages each
reply over its own tokens before the step's mean, so a 1,000-token reply does not weigh ten times a 100-token
one, and that was the most stable of the three.

One thing came out of these runs. GRPO's short replies keep the reasoning and drop the working that gpt-oss
writes a second time in the final channel. At step 200 of the second run in the table a reply has 149 reasoning
tokens and 7 after them, against 226 and 40 for the SFT model and 551 and 75 for the base model. About a
quarter of the correct sampled replies end with a one-line final channel, so SFT on the shortest sampled reply
learns it only in part.

```bash
modal run brief/modal_app.py::fit --config brief/configs/gptoss-v1-grpo.yaml --method grpo/offline \
    --name gptoss-v1-grpo
modal run brief/modal_app.py::fit --config brief/configs/gptoss-v1-grpo.yaml --method grpo/offline \
    --name gptoss-grpo-eq --overrides loss_type=grpo,min_log_prob=-1.0,initial_min_log_prob=-1.0,learning_rate=2e-5
```

## Data v2, a second round, 2026-12-04

Self-distillation again: the v1 adapter (epoch 2) answered the same 1,080 problems at the same four settings,
and the rule chose from both rounds. 977 rows, mean 185 tokens, 805 of them from the second round
(`configs/gptoss-v2-sft.yaml`).

| Checkpoint | budget_avg_acc | correct within 2,048 | mean completion tokens |
|---|---|---|---|
| 245, epoch 1 | 0.633 (0.014) | 0.843 (0.004) | 204 |
| 490, epoch 2 | 0.655 (0.002) | 0.868 (0.007) | 199 |
| 735, epoch 3 | 0.656 (0.023) | 0.866 (0.026) | 209 |

Shorter and nine points less accurate, for the same headline. Not kept.

## Data v3, the answer once, 2026-12-05

What GRPO found, written into the data. gpt-oss reasons in its analysis channel and then writes the working
out again in the final channel. Where the analysis of a sampled reply already holds the answer, v3 cuts the
final channel down to its `Answer:` line (`build_train.py --answer-only`) and recounts the reply's tokens.
8,391 of the 12,960 samples are cut this way. The analysis channel is never edited, and a reply whose analysis
does not hold the answer keeps its final channel.

The rule then runs as in v1: 949 rows, mean 208 tokens (152 at levels 1 to 4, 350 at levels 5 to 8), 931 of
them with a one-line final channel. Same recipe (`configs/gptoss-v3-sft.yaml`), 516 seconds.

| Checkpoint | budget_avg_acc | correct within 2,048 | mean completion tokens |
|---|---|---|---|
| 238, epoch 1 | 0.701 (0.020) | 0.928 (0.024) | 207 |
| 476, epoch 2 | 0.710 (0.024) | 0.947 (0.028) | 210 |
| 714, epoch 3 | 0.704 (0.015) | 0.931 (0.014) | 219 |

0.710 against 0.651 for v1 at the same epoch, with accuracy inside the noise of v1's. Epoch 2 is the SFT
candidate. Its long family is `logic_order`: 763 tokens a reply there on seed 0, against 77 to 138 on the other
five.

```bash
python brief/build_train.py --completions <the eight sampling folders> --selection reliable --max-tokens 1024 \
    --answer-only --out brief/train/gptoss-v3_sft.jsonl --grpo-out brief/train/gptoss-v3_grpo.jsonl
modal run brief/modal_app.py::fit --config brief/configs/gptoss-v3-sft.yaml --name gptoss-v3-sft
```

## Offline GRPO on data v3, 2026-12-05

The same edited replies as the SFT arm: 1,051 problems, 10,493 replies, 1,025 with reward 0, mean reward
0.647. Two runs from the most stable v1 settings (`loss_type: grpo`, floor fixed at -1.0):

| Run | step 100 | step 200 | step 300 | step 400 | step 500 |
|---|---|---|---|---|---|
| learning rate 1e-5, 500 steps | 0.729, 0.926 | 0.737, 0.926 | 0.733, 0.924 | 0.737, 0.900 | 0.736, 0.903 |
| learning rate 2e-5, `kl_beta: 0.1`, 800 steps | 0.544, 0.951 | 0.649, 0.958 | 0.535, 0.850 | 0.195, 0.236 | 0.144, 0.178 |

The first run is stable: the headline is flat from step 100 to the end and the accuracy slips two points
after step 300. It is `configs/gptoss-v3-grpo.yaml`, 500 steps on 4,000 of the replies, 596 seconds. The KL
penalty toward the base model did the opposite of what it is for: that run fell apart after step 200, and its
replies grew to 1,500 tokens.

```bash
modal run brief/modal_app.py::fit --config brief/configs/gptoss-v3-grpo.yaml --method grpo/offline \
    --name gptoss-v3-grpo-slow
```

## SFT or GRPO, 2026-12-05

On `eval_dev` GRPO at step 200 leads SFT by 0.027 and is two points less accurate, and 144 items cannot settle
either gap. So both were scored on 432 fresh items of the eval families (fresh seed 888, 18 per family and
level, none in a fixed set), seeds 0 and 1, through vLLM. The rule was set before the run: the higher headline
if its lead is clear of the noise, and otherwise the more accurate model.

| Model | budget_avg_acc | correct within 2,048 | mean completion tokens |
|---|---|---|---|
| SFT v3, epoch 2 | 0.711 (0.005) | 0.932 (0.011) | 212 |
| SFT v3, epoch 3 | 0.710 (0.008) | 0.942 (0.010) | 225 |
| GRPO v3, step 200 | 0.728 (0.008) | 0.918 (0.011) | 151 |
| GRPO v3, step 300 | 0.729 (0.011) | 0.914 (0.010) | 148 |
| GRPO v3, step 500 | 0.721 (0.002) | 0.890 (0.002) | 139 |

Differences per item, averaged over the seeds, from `compare.py`, with a 95% interval from 10,000 resamples of
the 432 items:

| Difference | budget_avg_acc | correct within 2,048 |
|---|---|---|
| GRPO step 200 minus SFT epoch 2 | +0.017 (0.000 to +0.034) | -0.014 (-0.036 to +0.008) |
| GRPO step 300 minus SFT epoch 2 | +0.018 (+0.001 to +0.035) | -0.017 (-0.041 to +0.005) |
| SFT epoch 3 minus SFT epoch 2 | -0.001 (-0.013 to +0.011) | +0.010 (-0.007 to +0.027) |

GRPO's lead at step 200 has an interval that ends at zero, and it gives up accuracy for it. By the rule the
candidate is SFT v3 at epoch 2: the task is the same answers in fewer tokens, and it is the one whose accuracy
stays near the base model's. GRPO is the shorter and the less accurate of the two.

```bash
modal run brief/modal_app.py::served --model openai/gpt-oss-20b --set eval_dev --fresh-seed 888 --per-cell 18 \
    --seeds 0,1 --settings medium --adapters <the adapter directories, comma-separated>
python brief/compare.py <one output directory> <the other>
```

## eval_test, 2026-12-05

`eval_test` was not used for any choice before these runs. 480 items, default effort, no system prompt, seeds
0 1 2.

The judged path: transformers, batch 120, one H100, one job per seed. `results/eval_test/*/summary.json` of
these two runs is built from the three completion files with the eval's own `summarize` and `across_seeds`.

| Model | budget_avg_acc | correct within 2,048 | mean completion tokens | of which reasoning | cut at the cap |
|---|---|---|---|---|---|
| base | 0.438 (0.004) | 0.951 (0.009) | 584 | 506 | 0.034 |
| SFT v3, epoch 2 | 0.702 (0.010) | 0.924 (0.011) | 217 | 211 | 0.009 |

The tuned model minus the base model, per item, from `compare.py`: +0.264 (+0.249 to +0.278) on the headline
and -0.027 (-0.047 to -0.007) on accuracy. It writes 37% of the tokens, and it is 2.7 points less accurate.

All models through vLLM, same items and seeds:

| Model | Setting | budget_avg_acc | correct within 2,048 | mean completion tokens |
|---|---|---|---|---|
| base | default | 0.426 (0.004) | 0.941 (0.008) | 607 |
| base | default effort, terse prompt | 0.517 (0.004) | 0.963 (0.008) | 415 |
| base | effort low | 0.573 (0.003) | 0.947 (0.011) | 291 |
| base | effort low, terse prompt | 0.649 (0.008) | 0.913 (0.010) | 207 |
| SFT v1, epoch 2 | default | 0.638 (0.005) | 0.929 (0.011) | 255 |
| SFT v3, epoch 2 | default | 0.710 (0.004) | 0.935 (0.009) | 213 |
| GRPO v3, step 200 | default | 0.721 (0.012) | 0.904 (0.020) | 150 |
| GRPO v3, step 500, the end of the run | default | 0.733 (0.005) | 0.899 (0.005) | 135 |

Correct within each budget, mean over the seeds:

| Model | Setting | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|---|
| base | default | 0.000 | 0.010 | 0.199 | 0.560 | 0.844 | 0.941 |
| base | effort low, terse prompt | 0.065 | 0.388 | 0.766 | 0.860 | 0.902 | 0.913 |
| SFT v3, epoch 2 | default | 0.207 | 0.576 | 0.787 | 0.849 | 0.906 | 0.935 |
| GRPO v3, step 500 | default | 0.205 | 0.662 | 0.842 | 0.890 | 0.899 | 0.899 |

![Correct within a token budget, eval_test, through vLLM](results/eval_test/gptoss_budget_curve.svg)

Differences per item, averaged over the seeds, with a 95% interval from 10,000 resamples of the 480 items:

| Difference, through vLLM | budget_avg_acc | correct within 2,048 |
|---|---|---|
| SFT v3 minus base at the default | +0.284 (+0.269 to +0.299) | -0.006 (-0.025 to +0.013) |
| SFT v3 minus base, default effort, terse prompt | +0.193 (+0.178 to +0.207) | -0.028 (-0.045 to -0.013) |
| SFT v3 minus base at effort low | +0.137 (+0.121 to +0.153) | -0.013 (-0.028 to +0.002) |
| SFT v3 minus base at effort low, terse prompt | +0.061 (+0.046 to +0.076) | +0.022 (+0.005 to +0.040) |
| SFT v3 minus SFT v1 | +0.072 (+0.059 to +0.085) | +0.006 (-0.010 to +0.021) |
| GRPO v3 step 200 minus SFT v3 | +0.011 (-0.003 to +0.026) | -0.031 (-0.049 to -0.012) |
| GRPO v3 step 500 minus SFT v3 | +0.023 (+0.008 to +0.037) | -0.036 (-0.056 to -0.017) |
| GRPO v3 step 500 minus base at the default | +0.307 (+0.291 to +0.323) | -0.042 (-0.062 to -0.023) |

What the numbers say:

- The SFT model with nothing set beats every setting of the base model on the headline, the best prompted one
  by 0.061, and it is 2.2 points more accurate than that one.
- What it costs against the base model at the default depends on the engine: 2.7 points of accuracy on the
  transformers path, with an interval that stays below zero, and 0.6 through vLLM, with one that does not. The
  two engines do not draw the same samples. Taken together it gives up one to three points.
- Offline GRPO is the shorter model, 135 tokens a reply, and the highest headline, 0.733. It gives up 3.6 points of
  accuracy against SFT for 0.023. At a budget of 1,024 tokens or more it is behind SFT, and behind the base
  model at 2,048.
- The answer-only edit of v3 adds 0.072 over v1 with accuracy unchanged. It is the largest single gain after
  the first SFT run.

Where the SFT model's misses are, on the transformers path, as share correct, base then tuned:
`logic_order` 0.771 and 0.854, `schedule` 0.958 and 0.867, `ledger` 0.996 and 0.950, `seq_next` 1.000 and
0.950, `grid_walk` 0.988 and 0.963, `unit_rate` 0.996 and 0.963. By level: 0.992, 0.978, 0.925, 0.911 for the
base model and 0.958, 0.931, 0.919, 0.889 for the tuned one. The two fail in different ways. Of the base
model's 70 wrong replies, 49 are cut at the cap, 13 have no `Answer:` line (the ones read end on the bare
value, and the eval holds a reply to the format the prompt asks for) and 8 give a wrong answer. Of the tuned
model's 109, 13 are cut and 96 give a wrong answer. It is more accurate than the base model on `logic_order`,
where 44 of the base model's replies run into the cap, and less accurate on the other five, where its short
reasoning slips. `logic_order` is still its long family: 750 tokens a reply, against 74 to 134 on the others.

A seed of `eval_test` on the transformers path took 57 minutes for the base model and 30 to 43 for the tuned
one.

```bash
modal run brief/modal_app.py::baseline --model openai/gpt-oss-20b --set eval_test --seeds 0 --batch-size 120
modal run brief/modal_app.py::baseline --model openai/gpt-oss-20b --set eval_test --seeds 0 --batch-size 120 \
    --adapter /mnt/halo/checkpoints/gptoss-v3-sft/checkpoint-476          # each once per seed: 0, 1, 2
modal run brief/modal_app.py::served --model openai/gpt-oss-20b --set eval_test --seeds 0,1,2 \
    --settings low+sys,low,medium+sys,medium --system-prompt '<terse>'
modal run brief/modal_app.py::served --model openai/gpt-oss-20b --set eval_test --seeds 0,1,2 --settings medium \
    --adapters <the four adapter directories, comma-separated>
python brief/compare.py <one output directory> <the other>
python brief/plot_budget_curve.py --out brief/results/eval_test/gptoss_budget_curve.svg \
    --run "<label>=<output directory>"                                     # once per curve
```

A served run's summary names the base model only. Its adapter is in the directory's name.

## Regression check, 2026-12-05

`regress.py` asks whether the tuned model still does ordinary work. 476 items, none like the training data:
200 GSM8K test problems and 200 MMLU test questions (a fixed random draw of each, asked with no format
instruction), 56 format instructions over 8 topics with a programmatic check on 48 of them, and 20 tool-call
requests with five tools on offer. One sampling seed, default effort, cap 1,024 tokens, transformers path.

| Kind | n | base passes | tuned passes | base mean tokens | tuned mean tokens | base cut at the cap | tuned cut |
|---|---|---|---|---|---|---|---|
| math (GSM8K) | 200 | 0.845 | 0.895 | 393 | 166 | 0.055 | 0.000 |
| knowledge (MMLU) | 200 | 0.660 | 0.735 | 438 | 136 | 0.110 | 0.005 |
| format instructions | 56, 48 checked | 0.979 | 0.938 | 517 | 294 | 0.161 | 0.036 |
| tool calls | 20 | 0.950 | 1.000 | 55 | 42 | 0.000 | 0.000 |

Per question, tuned minus base: +0.050 (+0.010 to +0.090) passes and -227 tokens on math, +0.075 (0.000 to
+0.150) and -302 tokens on knowledge, -0.042 (-0.125 to +0.042) and -211 tokens on the format instructions.

The gain on math and knowledge is the cap, not knowledge: a cut reply nearly always fails, and the base model is cut on 11
math and 22 knowledge questions (2 of the 22 passed). On the replies that finished, the two pass at the same rate: 0.894 and 0.895
on math, 0.730 and 0.739 on knowledge. So on questions unlike the training problems the adapter leaves what
the model gets right where it was and answers in 31% to 42% of the tokens.

On the format instructions the tuned model misses 3 of 48: a JSON object and two all-capitals replies. The
base model misses one, a reply cut at the cap. On the eight plain "Explain ..." prompts the tuned model writes
486 words on average and the base model 377, so it does not turn every reply terse. What it cuts is the
reasoning: 33 reasoning tokens a reply on the instructions, against 279.

This is one seed, so it would show a clear drop and not a small one.

```bash
modal run brief/modal_app.py::regress --model openai/gpt-oss-20b --public-items 200 --max-new-tokens 1024
modal run brief/modal_app.py::regress --model openai/gpt-oss-20b --public-items 200 --max-new-tokens 1024 \
    --adapter /mnt/halo/checkpoints/gptoss-v3-sft/checkpoint-476
python brief/compare.py <tuned regress directory> <base regress directory> --kind math
```

## From a clean clone, 2026-12-05

A check that the training command gives the adapter from the repository alone. A fresh clone of the branch
mounted at `/workspace` in Halo's unmodified image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, one H100, no
token, no environment variable set:

```bash
halo launch sft brief/configs/gptoss-v3-sft.yaml -n 1 --output_dir=/tmp/gptoss-v3-sft --report_to=none
```

714 steps in 664 seconds, 730 with the model load, and nothing written into the checkout. The loss is the
first run's at all 142 logged steps, and `checkpoint-476/adapter_model.safetensors` has the first run's
SHA-256, `9793756c...2478d`. So the scores above are the retrained adapter's scores.

The two runs did not use the same Halo code. The first ran through `modal_app.py`, which adds `brief/` to the
Halo 1.3.0 the image holds. The clean run mounts the whole clone, so it runs the clone's `halo/`, the
competition branch. That code closes a gpt-oss analysis span itself, and the image's does not (see "The two
arms"). With `eos_token: "<|end|>"` in the config both train the same 604,839 tokens.

Both runs were on 2026-12-05. The chat template writes the current date into the system message of every
rendered row, so a run on another day trains on rows that differ in that one line, and its adapter file will
not have this SHA-256. I have not measured how far its scores move.

## The one command of the manifest, 2026-12-05

`run.command` in `competition/submission.yaml` has to run on this branch and on the base commit, where `brief/`
does not exist, and finish in a few minutes. It scores 48 evenly spaced `eval_test` items at sampling seed 0
with at most 1,025 new tokens. On this branch it scores the adapter. On the base commit it first downloads
`brief/` from the public fork's archive of commit e2ad0b7e into `/tmp/brief_harness`, then scores the base
model with no adapter, on the base commit's own Halo.

Each side ran from a fresh clone mounted at `/workspace` in the unmodified image, one H100, the model already
cached:

| Side | budget_avg_acc | correct within 1,024 | mean tokens | seconds |
|---|---|---|---|---|
| base commit db5cca3f, base model | 0.441 | 0.875 | 465.9 | 247 |
| this branch at e2ad0b7e, adapter | 0.7222 | 0.9375 | 211.8 | 246 |

Neither run left a file in its clone. The cap of 1,025 keeps the base model's side to four minutes, and it
counts a reply past 1,024 tokens as wrong, so the base model's 0.875 here is lower than its 0.951 on the full
eval. The slice is a check that the command runs and shows the gap. The measurement is the full eval above.

The two runs could not use the public addresses: the public fork does not hold the commit yet and the adapter
is not on the Hub yet. The adapter was read from a directory and the archive from a file made with
`git archive`, through the same code path. The command has to be run once more after both are public. The
download of the model, about 14 GB, was not timed.

## Found on the way

- **Halo 1.3.0 SFT trains only the final channel of a gpt-oss row** unless `<|end|>` is named as a terminator.
  The run does not fail. It trains 11 tokens a row and the model learns nothing about its reasoning.
- **vLLM refuses a LoRA beside gpt-oss with `--moe-backend triton`** ("kernel does not support LoRA"), the flag
  Halo's compose file sets. Without the flag it serves the adapter, and its scores agree with the transformers
  path. `modal_app.py::served --adapters` drops the flag when it serves adapters.
- **Halo's shipped offline GRPO settings are too strong for this data.** At learning rate 1e-4 the model lost
  three quarters of its accuracy in 100 steps. A tenth of the rate, `loss_type: grpo` and a fixed floor made it
  stable.
- **`kl_beta: 0.1` made offline GRPO worse here**, not safer.

## v2: 3× Pool + Stabilized Offline GRPO (`prob_weighted`) + Exact 50/50 SFT Soup, 2026-12-07

Upgrades `ft-gpt-oss` from v1 SFT (`gptoss-v3-sft`, `0.7016 / 92.43% / 216.8t`) by scaling base-model sampling 3×,
diagnosing the root cause of offline GRPO collapse in `halo/trainers/grpo/objective/offline_loss.py`, and souping the
stabilized offline GRPO adapter 50/50 with 3× clean SFT directly on `openai/gpt-oss-20b`.

### Data & root-cause fix

- **3× base-model pool**: 3,240 unique `TRAIN_FAMILIES` problems (`fresh4004`, `fresh5005`, `fresh6006`, levels 1–8)
  sampled directly from unmodified `openai/gpt-oss-20b` via vLLM (51,840 replies, 41,884 correct, 3,787 off-format
  dropped, 22,961 final channels trimmed to `Answer:` when analysis already held the answer). Hosted at
  `Gogo2015/brief-gpt-oss-v2-data`:
  - `gptoss-v4-3x_sft.jsonl`: 2,801 reliable shortest-correct rows (mean 183.7t, max 1,018).
  - `gptoss-v7-sweet_grpo.jsonl`: 3,170 problem groups / 25,129 replies (3,692 reward-0 wrong replies,
    `accuracy_floor=0.20`, mean reward 0.6558).
- **Offline GRPO root cause**: `policy_gradient_formulation: reinforce` (`L = -log π · A`) + `min_log_prob: -1.5`
  applied uniform downward pressure on low-probability negative-advantage tokens all the way to `π = 0.22`, collapsing
  GSM8K to `0.640` and Format to `0.604`. Switching to Halo's self-damping `prob_weighted` formulation
  (`L = -π · A`) with `min_log_prob: -1.0`, `r=16`, `lr=1.0e-5`, `best_completion_emphasis: 0.0`, `kl_beta: 0.01`,
  and `accuracy_floor: 0.20` (`brief/configs/gptoss-v7-grpo-sweet.yaml`) eliminated late-step collapse (`v7-sweet-500`
  kept Format `0.9792` and Tools `1.000` on n=500).
- **Exact 50/50 soup**: `brief/compose_lora.py --weight-first 0.5 --weight-second 0.5` concatenates
  `gptoss-v7-grpo-sweet/checkpoint-500` (`r=16, alpha=32`) and `gptoss-v4-sft/checkpoint-352` (`r=32, alpha=64`)
  directly on `openai/gpt-oss-20b` into one exact `r=48, lora_alpha=96` PEFT adapter
  (`Gogo2015/gpt-oss-20b-brief-v2-lora`). Both arms train directly from base (avoiding recursive compression drift
  seen in Stage-2 `v5-iter-sft` / `v5-iter-sdpg`).

### v4–v7 ablation progression (vLLM 0.32.0 on 1× H200)

| Run | `eval_dev` (3 seeds) | `fresh888` (2 seeds) | GSM8K (n=500) | MMLU (n=500) | Format (48) | Tools (20) |
|---|---|---|---|---|---|---|
| `v4-sft-352` (3× SFT, r=32) | 0.7083 / 92.8% (208t) | 0.7153 / 94.0% (208t) | 0.894 (134t) | 0.768 (111t) | 0.9583 | 1.000 |
| `v4-sdpg-352` (3× SDPG, r=32) | 0.7010 / 90.3% (187t) | 0.7137 / 91.4% (189t) | 0.878 (120t) | 0.758 (94t) | 0.9792 | 1.000 |
| `s2p-450-half` (Stage-2 GRPO damped) | 0.7064 / 92.1% (193t) | 0.7201 / 93.9% (202t) | 0.864 (134t) | 0.742 (113t) | 0.9792 | 1.000 |
| `v5-sft-534` (recursive Stage-2 SFT) | 0.7064 / 91.2% (195t) | 0.6889 / 89.0% (192t) | 0.886 (91t) | 0.778 (86t) | 1.0000 | 1.000 |
| `v6-base-200` (direct GRPO, kl=0.05) | 0.7052 / 94.7% (211t) | 0.7062 / 94.4% (211t) | 0.882 (181t) | 0.672 (147t) | 0.9583 | 1.000 |
| `v7-sweet-500` (stabilized GRPO, r=16) | 0.7160 / 93.3% (194t) | 0.7041 / 91.4% (201t) | 0.848 (174t) | 0.670 (139t) | 0.9792 | 1.000 |
| `v7-soup-300-sft` (50/50 step-300 + SFT) | 0.7292 / 94.9% (175t) | 0.7249 / 94.3% (193t) | 0.864 (154t) | 0.730 (116t) | 0.9375 | 1.000 |
| **`v7-soup-500-sft` (selected)** | **0.7350 / 95.4% (178t)** | **0.7213 / 94.1% (186t)** | 0.854 (151t) | 0.734 (113t) | **0.9792** | **1.000** |

### Locked canonical `eval_test` & `regress` (1× H200)

`eval_test` (480 items, seeds 0 1 2, default effort, no system prompt):

| Backend | `budget_avg_acc` | `@64` | `@128` | `@256` | `@512` | `@1024` | `@2048` (`accuracy`) | mean tokens | reasoning tokens |
|---|---|---|---|---|---|---|---|---|---|
| **transformers + PEFT (judged)** | **0.7234 (0.0030)** | 0.2028 | 0.5979 | 0.8097 | 0.8736 | 0.9208 | **0.9354 (0.0000)** | 182.0 (7.5) | 176.7 |
| **vLLM 0.32.0 (LoRA)** | **0.7166 (0.0049)** | 0.2042 | 0.5889 | 0.8076 | 0.8639 | 0.9090 | 0.9257 (0.0060) | 185.9 (5.3) | 180.6 |

Effort scaling preserved on `eval_dev` (144×3, vLLM): `low = 146.5t (0.7149 / 88.4%)`, `default(medium) = 178.4t
(0.7350 / 95.4%)`, `high = 621.7t (0.4502 / 91.9%)`.

Canonical HF `regress` (n=500 math/knowledge, cap 1,024, seed 0, `results/regress/gptoss-v2-final-regress-n500/summary.json`):
- GSM8K **0.880** (152.8t, 0% trunc), MMLU **0.720** (113.7t, 0% trunc), Format **0.9792** (280.4t; matches base
  0.9792; `open` plain Explain = 485 words), Tools **0.950** (19/20; matches base 0.950; 20/20 on vLLM).

### `run.command` verification (1× H200)

`run.command` 48-item slice verification (`results/repro_h200/`, `--limit 48 --seeds 0 --batch-size 48
--max-new-tokens 1025`, 1× H200, Halo 1.3.0 image, Hub adapter `Gogo2015/gpt-oss-20b-brief-v2-lora`, same job,
`clean_workspace=True`):
- Base model: `0.43056` (`0.89583` acc, `518.7t`) — `204 s` cold (with model download) / `184 s` cached (identical score).
- v2 Hub adapter: **`0.73611`** (`0.93750` acc, `182.5t`) — `182 s` cached (beats v1 SFT slice `0.72222`).

```bash
# Retrain both arms directly from base using Hub datasets, then soup 50/50
hf download Gogo2015/brief-gpt-oss-v2-data gptoss-v4-3x_sft.jsonl gptoss-v7-sweet_grpo.jsonl \
    --repo-type dataset --local-dir /tmp/brief-data
halo launch sft brief/configs/gptoss-v4-sft.yaml -n 1 \
    --dataset=/tmp/brief-data/gptoss-v4-3x_sft.jsonl --output_dir=/tmp/gptoss-v4-sft --report_to=none
halo launch grpo/offline brief/configs/gptoss-v7-grpo-sweet.yaml -n 1 \
    --dataset=/tmp/brief-data/gptoss-v7-sweet_grpo.jsonl --output_dir=/tmp/gptoss-v7-grpo-sweet --report_to=none
python brief/compose_lora.py --first /tmp/gptoss-v7-grpo-sweet/checkpoint-500 \
    --second /tmp/gptoss-v4-sft/checkpoint-352 --weight-first 0.5 --weight-second 0.5 \
    --out /tmp/gptoss-v7-soup-500-sft

# Evaluate locked eval_test directly in Halo 1.3.0
python brief/run_eval.py --model openai/gpt-oss-20b --batch-size 120 \
    --adapter Gogo2015/gpt-oss-20b-brief-v2-lora
```
