# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: none
- Team lead: @Gogo2015
- Branch of the public fork that holds the final code: gpt-oss

## What changed and why

gpt-oss-20b reasons before every answer, and at its default effort it spends 583.9 tokens on a short
problem of the eval. This submission is a LoRA that makes it answer in fewer tokens, reasoning included, with no system
prompt and no effort setting. The base model answers 1,080 generated problems at low and default effort, each
with and without a terse system prompt. Where the analysis channel of a reply already holds the answer, its
final channel is cut down to the answer line. Halo SFT trains on the shortest correct reply of each of 949
problems, with the prompt and the effort setting removed. Offline GRPO on a set of 10,493 finished replies of
the same sampling was run as the one change against it: it ends shorter and less accurate, so the submitted adapter
is the SFT one. The eval, the data builder, the configs and the summary of every run are in `brief/`. Nothing
in `halo/` is changed.

## Result

`budget_avg_acc` on `brief/data/eval_test.jsonl`: exact-match accuracy within B completion tokens, averaged
over B = 64, 128, 256, 512, 1024 and 2048. 480 problems from six families held out of training, no system
prompt, the default reasoning effort, three sampling seeds, transformers with batch 120, one H100, training
seed 0.

| | base model | adapter |
|---|---|---|
| budget_avg_acc | 0.4381 | 0.7016 |
| correct within 2,048 tokens | 0.9514 | 0.9243 |
| mean completion tokens | 583.9 | 216.8 |

- Through vLLM 0.32.0: 0.4256 for the base model and 0.71 for the adapter, correct within 2,048 tokens 0.941
  and 0.9347.
- Base model through vLLM with no training: 0.5172 under a terse system prompt, 0.5729 at low effort, 0.6488
  with both. With both it is correct on 0.9125.
- Offline GRPO at the end of its run, through vLLM: 0.7326, correct on 0.8986, 135.1 tokens a reply.
- 432 other fresh problems through vLLM: 0.7106 for the adapter and 0.7278 for offline GRPO at step 200,
  correct on 0.9317 and 0.9178.
- 200 GSM8K test problems, cap 1,024 tokens: pass rate 0.845 and 0.895, mean tokens 393.4 and 166.45.
- 200 MMLU test questions, cap 1,024 tokens: pass rate 0.66 and 0.735, mean tokens 438.3 and 135.8.
- 56 format instructions, 48 checked: pass rate 0.9792 and 0.9375. 20 tool-call requests: 0.95 and 1.
- The slice that `run.command` scores, 48 problems at seed 0: 0.441 and 0.7222.

The other measured points are in `result.points` of the manifest.

## How to reproduce

```bash
bash -c "if [ -f brief/run_eval.py ]; then python brief/run_eval.py --model openai/gpt-oss-20b --adapter Gogo2015/gpt-oss-20b-brief-lora --limit 48 --seeds 0 --batch-size 48 --max-new-tokens 1025; else python -c \"import io, tarfile, urllib.request as u; t = tarfile.open(fileobj=io.BytesIO(u.urlopen('https://github.com/Gogo2015/halo/archive/e2ad0b7e976b25984a0c885784fffeb13f8afc53.tar.gz').read())); t.extractall('/tmp/brief_harness', [m for m in t if '/brief/' in m.name], filter='data')\" && PYTHONPATH=. python /tmp/brief_harness/halo-e2ad0b7e976b25984a0c885784fffeb13f8afc53/brief/run_eval.py --model openai/gpt-oss-20b --limit 48 --seeds 0 --batch-size 48 --max-new-tokens 1025; fi"
```

One H100, 4.1 minutes with the model already cached. It scores the adapter on 48 of the 480 problems, with at
most 1,025 new tokens a reply, and prints the summary. `brief/` is new in this submission, so on the base
commit the command downloads `brief/` from the public fork at commit e2ad0b7e into `/tmp` and scores the base
model, with no adapter, on the same 48 problems. The base commit took 247 s and the submission 246 s. The full
eval is `finetune.eval_command`, and the training run is `finetune.command`.

## What it builds on

Nothing. `builds_on` is empty.

## Limits

The adapter is less accurate than the base model at its default, 0.9243 against 0.9514. Offline GRPO scores
higher on the headline and is less accurate again, so it is not the submitted adapter. The final channels of
the training replies are edited. There is one training seed. The eval problems are generated and in English.
GSM8K, MMLU, format instructions and tool calls were run at one seed with a cap of 1,024 tokens.

## Acknowledgment

- Rules read and accepted by: @Gogo2015, 2026-12-03
