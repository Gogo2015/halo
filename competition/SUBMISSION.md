# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: none
- Team lead: @Gogo2015
- Branch of the public fork that holds the final code: gpt-oss

## What changed and why

At its default reasoning effort, `openai/gpt-oss-20b` spends 583.9 tokens (reasoning included) on short multi-step
problems. Our v1 SFT entry cut length to 216.8 tokens (`0.7016`, `0.9243` accuracy) while v1 offline GRPO lost
accuracy (`0.8986`). This v2 submission scales base-model sampling 3× (3,240 training-family problems, 51,840 replies,
answer-only final-channel trimming), fixes offline GRPO negative-token collapse by switching from `reinforce` to
Halo's self-damping `prob_weighted` formulation (`min_log_prob=-1.0`, `r=16`, `lr=1e-5`, `kl_beta=0.01`,
`accuracy_floor=0.20`), and composes it 50/50 with 3× clean SFT (`r=32`) via `brief/compose_lora.py` into one exact
`r=48, lora_alpha=96` PEFT adapter directly on `openai/gpt-oss-20b`. Nothing in `halo/` is changed.

## Result

`budget_avg_acc` on `brief/data/eval_test.jsonl` (480 items from six unseen families, default effort, no system
prompt, seeds 0 1 2, transformers + PEFT, 1× H200, training seed 0):

| Metric | base model | v2 GRPO+SFT soup |
|---|---|---|
| `budget_avg_acc` | 0.4381 | **0.7234** |
| correct within 2,048 | 0.9514 | **0.9354** |
| mean completion tokens | 583.9 | **182.0** |
| correct within 128 / 256 | 0.0146 / 0.2083 | **0.5979 / 0.8097** |

- Against v1 SFT (`gptoss-v3-sft`, transformers): `0.7234` vs `0.7016` headline and `0.9354` vs `0.9243` accuracy.

- Through vLLM 0.32.0 on `eval_test` (3 seeds): `0.7166` (`0.9257` correct, `185.9t`) vs `0.4256` base default, `0.5172` default+terse, `0.5729` low, `0.6488` low+terse (`0.9125` correct), and `0.71` v1 SFT.
- Effort control preserved on `eval_dev` (vLLM, 3 seeds): `0.7149` at low effort (`146.5t`), `0.735` at default, `0.4502` at high effort (`621.7t`).
- 432 fresh items (`fresh888`, vLLM, 2 seeds): `0.7213` (`0.941` correct) vs `0.7106` (`0.9317` correct) for v1 SFT.
- Canonical HF `regress` (cap 1,024, seed 0; v2 n=500 vs base n=200): GSM8K `0.88` (`152.8t`) vs `0.845` (`393.4t`), MMLU `0.72` (`113.7t`) vs `0.66` (`438.3t`), Format `0.9792` (exact match with base `0.9792`), Tools `0.95` HF / `1.0` vLLM (vs `0.95` base).
- `run.command` slice (48 items, seed 0, cap 1,025, same H200 job): `0.4306` base vs `0.7361` v2 Hub adapter.

All other measured points (including v1–v7 ablations and slowdowns) are in `result.points` of `competition/submission.yaml`.

## How to reproduce

```bash
bash -c "if [ -f brief/run_eval.py ]; then python brief/run_eval.py --model openai/gpt-oss-20b --adapter Gogo2015/gpt-oss-20b-brief-v2-lora --limit 48 --seeds 0 --batch-size 48 --max-new-tokens 1025; else python -c \"import io, tarfile, urllib.request as u; t = tarfile.open(fileobj=io.BytesIO(u.urlopen('https://github.com/Gogo2015/halo/archive/refs/heads/gpt-oss.tar.gz').read())); t.extractall('/tmp/brief_harness', [m for m in t if '/brief/' in m.name], filter='data')\" && PYTHONPATH=. python /tmp/brief_harness/halo-gpt-oss/brief/run_eval.py --model openai/gpt-oss-20b --limit 48 --seeds 0 --batch-size 48 --max-new-tokens 1025; fi"
```

1× H200, 3.4 minutes cold (204 s cold base, 184 s cached base, 182 s cached v2 Hub adapter, zero files left in `/workspace`). Full evaluation is `finetune.eval_command`, and full two-arm SFT + offline GRPO + soup training is `finetune.command`.

## What it builds on

Nothing. `builds_on` is empty.

## Limits

Accuracy within 2,048 tokens is lower than the default base model (`0.9354` vs `0.9514` on transformers, `0.9257` vs
`0.941` on vLLM). Final channels of training replies are trimmed to `Answer:` when analysis already holds the answer.
One training seed; synthetic English eval; GSM8K/MMLU/format/tools ran at 1 seed with cap 1,024.

## Acknowledgment

- Rules read and accepted by: @Gogo2015, 2026-12-03
