# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Best-use tracks: none
- Team lead: `@Gogo2015`
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why

Hybrid Mamba-2 + Attention reasoning models like Nemotron-3.5-Lightning-30B-A3B average `3,658.3` completion tokens yet frequently fail chronological state tracking, rollback replay, and policy precedence auditing in noisy distributed-system logs. We built **LogTrace** (`logtrace/`), a zero-teacher programmatic auditing suite across four families (`kv_tx`, `rbac_audit`, `incident_rca`, `flag_rollout`) with disjoint seed ranges, automated `spec_hash` overlap checks, and 25% unseen OOD `syslog_prose` logs at ~2.2× length held out from training.

We post-trained rank-64 PEFT LoRA adapters (`alpha=128`) on all 6 attention layers (`q/k/v/o_proj`) and all 23 Mamba-2 layers (`in_proj`) in three steps on 1× NVIDIA H200:

1. **Stage 1 — Halo LoRA SFT** (`scripts/training/sft.py`, `logtrace/configs/nemotron-3.5-lightning-logtrace-sft.yaml`): Trained on `4,000` ID-format (`kv_structured`) LogTrace rows plus `480` public train-split replay rows (GSM8K train + ARC-Challenge train). Checkpoint `sft500` lifted `eval_dev` from `45.50%` to `95.00%`, **but regressed GSM8K (`82.50% -> 75.83%`)**.
2. **Stage 2 — On-Policy Halo Offline GRPO (DAPO)** (`logtrace/train_offline_grpo.py`, `logtrace/configs/nemotron-3.5-lightning-logtrace-grpo.yaml`): Sampled `1,150 × 6` on-policy rollouts from `sft500` on longer-horizon ID-only (`kv_structured`) LogTrace prompts plus GSM8K train (`pass@1=71.75% -> pass@6=95.50%`) and ARC-Challenge train (`285` non-degenerate groups), then ran Halo's `OfflineGRPOTrainer` (`dapo`, `z_norm`).
3. **Dev-Selected Weight-Space LoRA Soup** (`logtrace/soup_lora.py`): Unanchored GRPO alone drifted in verbosity (`772.0` avg tokens, `83.00%` dev), whereas linearly interpolating Stage 1 and Stage 2 LoRA weights (`soup30 = 0.30 * sft500 + 0.70 * grpo534`) dominated both parents on `eval_dev` (`96.50%`, `100.00%` ID, `85.42%` OOD, `193.0` tokens) and general benchmarks (`87.50%` GSM8K, `90.62%` ARC-Challenge).

## Result

- **Headline (`eval_test`, `400 × 3 = 1,200`, 1× H200, vLLM `0.32.0`, `max_new_tokens=4096`):** `46.33% ± 2.02%` → **`95.92% ± 0.63%`** (**`+49.59 pp`**).
  - ID (`300 × 3`): `52.67%` → **`98.78%`** | Unseen OOD 2.2× syslog/prose (`100 × 3`): `27.33%` → **`87.33%`** (**`+60.00 pp`**).
  - By family (`eval_test` 3-seed mean): `kv_tx` `34.33% -> 92.00%` (OOD `0.00% -> 76.00%`), `rbac_audit` `50.00% -> 95.67%`, `incident_rca` `87.00% -> 96.67%`, `flag_rollout` `14.00% -> 99.33%`.
  - Format compliance: `35.00% -> 99.42%` | Avg completion tokens: `3,658.3 -> 203.6` (**`18.0×` fewer**).
- **Fresh unseen split `fresh_999` (`200`, seed 0):** `50.00%` → **`97.00%`** (`100.00%` ID, `25.00% -> 87.50%` OOD, `3,641.4 -> 212.2` tokens).
- **General-capability regressions (both improved):** GSM8K (`120` test) `82.50% -> 87.50%` (`+5.00 pp`), ARC-Challenge (`160` test) `88.75% -> 90.62%`.
- **Single-command `--backend hf` repro (`eval_fast`, `48` items, `1536` tokens, `hopper-1.3.0`):** `12.50%` (`263.8 s`) → **`95.83%`** (`119.6 s`, `203.5` avg tokens).

## How to reproduce

```bash
python logtrace/run_eval.py --backend hf --set eval_fast --seeds 0 --max-new-tokens 1536 --batch-size 16
python logtrace/run_eval.py --backend hf --adapter Gogo2015/nemotron-3.5-lightning-logtrace-lora --set eval_fast --seeds 0 --max-new-tokens 1536 --batch-size 16
```

Runs inside the public Halo Hopper image on 1× H200 in `119.6 s` (~2 minutes) for the adapter and `263.8 s` for base; full 3-seed `eval_test` and `fresh_999` artifacts are committed under `competition/artifacts/ft-nemotron/`, and all 9 unit tests in `logtrace/tests/test_logtrace.py` pass.

## What it builds on

Halo (`base_commit` `d18283633f241412d888c2d9a3c3858698be38bd`), `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, and public `openai/gsm8k` and `allenai/ai2_arc` (`ARC-Challenge`) train/test splits for replay and regression checks. Zero teacher models were used.

## Limits

Uses synthetic programmatic operational logs for single-turn verdicts rather than proprietary production traces or multi-turn tool-use remediation. Unseen OOD `kv_tx` rollback chains (`76.00%`) remain the primary error mode. LoRA adapts attention (`q/k/v/o_proj`) and Mamba-2 `in_proj` only (excluding MoE experts and Mamba `out_proj` for stock PEFT and vLLM compatibility).

## Acknowledgment

- Rules read and accepted by: @Gogo2015, 2026-12-03
