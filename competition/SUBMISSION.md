# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: modal
- Team lead: @Gogo2015
- Branch of the public fork that holds the final code: work

## What changed and why

Gemma 4 26B A4B spends 524.1 tokens on short multi-step problems with thinking off, and hits the 2,049-token cap on
most items with thinking on (score 0.0552 on dev). This v2 submission upgrades our earlier v1 SFT adapter (`0.7263`
off, `0.2901` on dev) to a dual-mode exact 50/50 LoRA soup (`r=64, lora_alpha=128`) trained with Halo
privileged-context self-distillation (`self-distill` / SDPG) across 6,100 reliable dual-mode rows sampled solely from
base `google/gemma-4-26B-A4B-it` on 3,240 training-family problems. Two complementary `r=32` SDPG arms (concise
direct hint + word-safe step hint, attention + dense shared MLP, vision tower excluded) are combined via
`brief/compose_lora.py`. Nothing in `halo/` is changed.

## Result

`budget_avg_acc` on `brief/data/eval_test.jsonl` (480 items from six unseen families, exact match on `Answer:`, mean
of `acc_at[B]` over B = 64..2048), no system prompt, seeds 0 1 2, transformers + PEFT, 1× H200, training seed 0:

| Metric | base (think off) | v2 SDPG soup (think off) | v2 SDPG soup (think on) |
|---|---|---|---|
| `budget_avg_acc` | 0.4339 | **0.7491** | **0.715** |
| correct within 2,048 | 0.9917 | 0.9542 | 0.9431 |
| mean completion tokens | 524.1 | **154.0** | **180.2** |
| correct within 128 tokens | 0.0 | **0.6146** | 0.5396 |

- Against v1 SFT (`brief-v2`, transformers, thinking off): `0.7491` vs `0.7263` headline (`0.9542` vs `0.9681` correct).

- Base under system prompts on `eval_test`: `0.6147` ("be brief"), `0.6963` (terse, `0.9417` correct).
- Through vLLM 0.32.0 on `eval_test` (3 seeds): `0.7399` (`0.9569` correct, `160.0t`) thinking off vs `0.4339` base; `0.7097` (`0.9375` correct) thinking on.
- 432 fresh items (`fresh777`, vLLM, 2 seeds): `0.7533` off (vs `0.4371` base, `0.7076` base terse), `0.6985` on.
- Canonical HF `regress` (n=500, cap 768): GSM8K `0.926` in `102.2t` (vs `0.91` / `218.9t` base), MMLU `0.796` in `206.3t` (vs `0.822` / `336.0t`), Format `0.9792` (vs `1.0`), Tools `0.95` HF / `1.0` vLLM (vs `1.0`).
- `run.command` slice (48 items, seed 0, same H200 job): `0.434` base vs `0.7292` v2 Hub adapter.

All other measured points (including v1/v2 ablations and slowdowns) are in `result.points` of `competition/submission.yaml`.

## How to reproduce

```bash
bash -c "if [ -f brief/run_eval.py ]; then python brief/run_eval.py --model google/gemma-4-26B-A4B-it --adapter Gogo2015/gemma-4-26B-A4B-it-brief-v2-lora --thinking off --limit 48 --seeds 0 --batch-size 48; else python -c \"import io, tarfile, urllib.request as u; t = tarfile.open(fileobj=io.BytesIO(u.urlopen('https://github.com/Gogo2015/halo/archive/e56dddcb4db60b8f14aad56127901edcf3407d5e.tar.gz').read())); t.extractall('/tmp/brief_harness', [m for m in t if '/brief/' in m.name], filter='data')\" && PYTHONPATH=. python /tmp/brief_harness/halo-e56dddcb4db60b8f14aad56127901edcf3407d5e/brief/run_eval.py --model google/gemma-4-26B-A4B-it --thinking off --limit 48 --seeds 0 --batch-size 48; fi"
```

1× H200, 4.1 minutes cold (243 s cold base, 215 s cached base, 139 s cached v2 Hub adapter, zero files left in `/workspace`). Full evaluation is `finetune.eval_command`, and full two-arm SDPG + soup training is `finetune.command`.

## What it builds on

Nothing. `builds_on` is empty.

## Limits

Thinking-off accuracy within 2,048 tokens is lower than the unprompted base model (`0.9542` vs `0.9917`) and v1 SFT
(`0.9681`). MMLU at n=500 drops from `0.822` to `0.796` (1 seed), tool calling is `0.95` on HF (`1.0` on vLLM),
single training seed, synthetic English eval.

## Acknowledgment

- Rules read and accepted by: @Gogo2015, 2026-12-03
