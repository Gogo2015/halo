# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: none
- Team lead: `@Gogo2015`
- Branch of the public fork that holds the final code: `ft-meta`

## What changed and why

Post-trained `meta-models/Muse-Glimmer-30B` (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`) into a single standalone 728-tensor PEFT LoRA adapter (`r=64, alpha=128` on the 52 language-model layers' 7 linear projections) for **DiagTrace**: executing structured engineering diagrams directly from pixels (`flowchart`, `dag_path`, `fsm`, `circuit`) with zero teacher models or external APIs.

- **Stage 1 (Halo VLM LoRA SFT, 270 steps / 2 epochs):** `4,000` programmatically generated ID diagrams (`TRAIN_THEMES` light palettes and shallower topologies only; 0% `spec_hash` overlap with GRPO/dev/test) + `160` `openai/gsm8k` train + `160` `HuggingFaceM4/ChartQA` train replay rows, supervising Muse Glimmer's native `to=self` (`reasoning_content`) and `to=user` (`Final answer: <ans>`) channels.
- **Stage 2 (Halo VLM Offline GRPO + 50/50 LoRA soup):** Sampled `k=6` on-policy rollouts from `sft270` across visually perturbed ID diagrams (never touching OOD themes or extended topologies), `ChartQA train`, and `GSM8K train`, kept `264` non-degenerate groups (`1,584` scored completions), and trained the same LoRA adapter directly in Halo's `OfflineGRPOTrainer` (`is_vlm=True`, `dapo`, `prob_weighted`, `z_norm`, `kl_beta=0.0`, chunked log-probs). Strict `eval_dev` + regression selection chose the 50/50 weight soup `soup_grpo66` (`sft270` + `grpo66`).

## Result

- **Headline:** `0.6817 → 0.9067` (`+22.50 pts`) exact-match diagram execution accuracy on `eval_test`.
- **Conditions:** 1× NVIDIA H200, `meta-models/Muse-Glimmer-30B` base vs `Gogo2015/muse-glimmer-30b-diagtrace-lora`, 400 held-out `eval_test` items (`300` ID + `100` OOD unseen dark/mono themes & deeper topologies), 3 sampling seeds (`0, 1, 2` = `1,200` evaluations per model), `reasoning_effort="low"`, `max_new_tokens=2048`, `temperature=0.6`, `top_p=0.95`, training seed `42`.
- `eval_test overall (400 × 3)`: `0.6817 → 0.9067` (`+22.50 pts`, Stage 1 SFT `0.8975`)
- `eval_test ID (300 × 3)`: `0.7778 → 0.9911` (`+21.33 pts`)
- `eval_test OOD (100 × 3)`: `0.3933 → 0.6533` (`+26.00 pts`, `+3.33 pts` over Stage 1 SFT `0.6200`)
- `eval_test flowchart / dag_path / fsm / circuit`: `0.7000 → 0.9067`, `0.7767 → 0.9267`, `0.8467 → 0.9333`, `0.4033 → 0.8600` (`+45.67 pts` on circuits)
- `eval_test mean completion tokens`: `888.6 → 145.3` (`6.1×` fewer tokens) · `format adherence`: `0.9783 → 0.9992`
- `fresh_999 (200 unseen items, seed 0)`: `0.6650 → 0.9050` (`+24.00 pts`)
- `ChartQA test (160 items, general VLM check)`: `0.8313 → 0.8938` (`+6.25 pts`)
- `GSM8K test (120 items, general text math check)`: `0.9500 → 0.9167` (`-3.33 pts` vs base; recovered `+5.84 pts` over Stage 1 SFT's `0.8583`)
- `eval_fast HF backend check (48 items, greedy, 0 extra installs)`: `0.5625 → 0.9375` (`870.0 → 144.0` tokens, `152 s` wall on tuned)

## How to reproduce

```bash
python diagtrace/run_eval.py --model meta-models/Muse-Glimmer-30B --adapter Gogo2015/muse-glimmer-30b-diagtrace-lora --set eval_fast --backend hf --batch-size 8 --seeds 0 --greedy --reasoning-effort low --max-new-tokens 1536 --out /tmp/diagtrace_eval_fast.json
```

Needs 1× H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (zero extra installs); takes ~3 minutes (`152 s` wall on tuned, `606 s` cold on base without `--adapter`). Full `400 × 3` `eval_test` runs with `--set eval_test --seeds 0,1,2 --max-new-tokens 2048` (or faster with `--backend served` on `halo:vllm-0.32.0-1.3.0`). Artifacts are committed under `competition/artifacts/ft-meta/`.

## What it builds on

Nothing beyond Halo (`base_commit` `d18283633f241412d888c2d9a3c3858698be38bd`), `meta-models/Muse-Glimmer-30B` (Apache-2.0), and public splits of `openai/gsm8k` and `HuggingFaceM4/ChartQA`. No teacher LLM was used.

## Limits

OOD 3-stage combinational logic circuits remain the hardest subset (`0.4400` vs `0.2800` base), where crossing wires at `672×448` still cause occasional gate-input swaps. General GSM8K text math sits `3.33 pts` below base (`0.9167` vs `0.9500`), though Stage 2 GRPO recovered `+5.84 pts` from Stage 1 SFT (`0.8583`). Tuned and evaluated at `reasoning_effort="low"`; higher effort settings were not tuned.

## Acknowledgment

- Rules read and accepted by: @Gogo2015, 2026-12-03
