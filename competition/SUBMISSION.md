# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: modal
- Team lead: @Gogo2015
- Branch of the public fork that holds the final code: work

## What changed and why

Gemma 4 26B A4B answers a short reasoning problem correctly and spends about 524 tokens on it. This
submission is a LoRA that makes it answer in fewer tokens with no system prompt. The base model answers 1,080
generated problems under two system prompts that ask for a short reply. For each problem the shortest correct
reply from a prompt that was right on every sample is kept, and Halo SFT trains on the 979 kept rows with the
system prompt removed. The eval, the data builder, the configs and the summary of every run are in `brief/`.
Nothing in `halo/` is changed.

## Result

`budget_avg_acc` on `brief/data/eval_test.jsonl`: exact-match accuracy within B completion tokens, averaged
over B = 64, 128, 256, 512, 1024 and 2048. 480 problems from six families held out of training, no system
prompt, thinking off, three sampling seeds, one H100, training seed 0.

| | base model | adapter |
|---|---|---|
| budget_avg_acc | 0.434 | 0.7262 |
| correct within 2,048 tokens | 0.9917 | 0.968 |
| mean completion tokens | 524 | 174.6 |

- Base model under a "be brief" system prompt: 0.6147. Under a terse system prompt: 0.6963.
- Through vLLM 0.32.0 with the merged checkpoint: 0.434 for the base model and 0.731 for the adapter.
- 432 other fresh problems: 0.4372 and 0.7386.
- 500 GSM8K test problems: pass rate 0.91 and 0.92, mean tokens 218.8 and 147.2.
- 500 MMLU test questions: pass rate 0.822 and 0.808, mean tokens 336 and 245.6.
- Dev set with thinking on: 0.0552 and 0.2901.
- The slice that `run.command` scores, 48 problems at seed 0: 0.4341 and 0.6944.

The other measured points are in `result.points` of the manifest.

## How to reproduce

```bash
bash -c "if [ -f brief/run_eval.py ]; then python brief/run_eval.py --model google/gemma-4-26B-A4B-it --adapter Gogo2015/gemma-4-26B-A4B-it-brief-lora --thinking off --limit 48 --seeds 0 --batch-size 48; else python -c \"import io, tarfile, urllib.request as u; t = tarfile.open(fileobj=io.BytesIO(u.urlopen('https://github.com/Gogo2015/halo/archive/e56dddcb4db60b8f14aad56127901edcf3407d5e.tar.gz').read())); t.extractall('/tmp/brief_harness', [m for m in t if '/brief/' in m.name], filter='data')\" && PYTHONPATH=. python /tmp/brief_harness/halo-e56dddcb4db60b8f14aad56127901edcf3407d5e/brief/run_eval.py --model google/gemma-4-26B-A4B-it --thinking off --limit 48 --seeds 0 --batch-size 48; fi"
```

One H100, 5.6 minutes with the model download. It scores the adapter on 48 of the 480 problems and
prints the summary. `brief/` is new in this submission, so on the base commit the command downloads `brief/`
from the public fork at commit e56dddcb into `/tmp` and scores the base model, with no adapter, on the same 48
problems. With the model already cached, the base commit took 287 s and the submission 185 s. The full eval is `finetune.eval_command`, and the training run is `finetune.command`.

## What it builds on

Nothing. `builds_on` is empty.

## Limits

The adapter is less accurate than the unprompted base model, 0.968 against 0.9917. A system prompt gets most
of the gain with no training: the adapter leads the terse prompt by 0.0299. There is one training seed. The
eval problems are generated and in English. Training and scoring used thinking off.

## Acknowledgment

- Rules read and accepted by: @Gogo2015, 2026-12-03
