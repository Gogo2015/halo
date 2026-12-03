# brief

Halo Competition, track `ft-gemma`. Model: `google/gemma-4-26B-A4B-it`.

Goal: the same answers in fewer generated tokens. A local model that reasons for 2,000 tokens on a problem that
needs 200 is slow for no gain. The tuned model should keep the base model's accuracy on multi-step problems and
spend fewer completion tokens, reasoning included.

Status: eval code written and tested on CPU with a mock model. Nothing has run on a GPU. No baseline number yet.

## The eval

- Problems come from generators in `tasks.py`: 12 families, 4 difficulty levels, one checkable answer each.
- Six families are for training (`TRAIN_FAMILIES`), six for the eval (`EVAL_FAMILIES`). They do not overlap, so
  the headline set tests problem types the model was never trained on.
- Scoring is exact match on the last `Answer:` line. No judge model, no API, standard library only.
- A completion counts toward `acc_at[B]` if it is correct and took at most B tokens, reasoning included.
  The headline is `budget_avg_acc`: the mean of `acc_at[B]` over B = 64, 128, 256, 512, 1024, 2048.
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
the correct ones, take the shortest, and train a LoRA on those with Halo SFT. Not started: it waits on the
baseline, which decides whether the base model wastes enough tokens for this to be worth doing.
