# brief

Halo Competition, track `ft-gemma`. Model: `google/gemma-4-26B-A4B-it`.

Goal: the same answers in fewer generated tokens. A local model that reasons for 2,000 tokens on a problem that
needs 200 is slow for no gain. The tuned model should keep the base model's accuracy on multi-step problems and
spend fewer completion tokens, reasoning included.

Status: base model scored on `eval_dev` (2026-12-03). The pipeline smoke test passed. No real fine-tune yet.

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
- Fresh items of the same kind: `--fresh-seed <n>`.

```bash
python brief/build_sets.py                                           # rebuild data/, byte-identical
python brief/run_eval.py --model google/gemma-4-26B-A4B-it           # base model, eval_test, seeds 0 1 2
python brief/run_eval.py --model google/gemma-4-26B-A4B-it --adapter <adapter>
python brief/run_eval.py --model google/gemma-4-26B-A4B-it --fresh-seed 777
python -m pytest brief/tests -q                                      # CPU tests
```

The base model is scored three ways: thinking on, thinking off, and thinking on with Halo's
`Reasoning effort: low` line. The baseline in the manifest is the best of the three on `eval_dev`.
A tuned model has to beat a prompt change, not only the default.

## On Modal

```bash
modal run brief/modal_app.py::baseline      # base model on eval_dev, 3 seeds
modal run brief/modal_app.py::smoke         # 20 LoRA steps, then the eval with the adapter
```

## Planned method

Shortest-correct self-distillation. Sample several completions per training problem from the base model, keep
the correct ones, take the shortest, and train a LoRA on those with Halo SFT. Not started. The baseline above
sets the bar: a tuned model has to beat thinking off at 0.440, so it has to be right in well under 500 tokens.
