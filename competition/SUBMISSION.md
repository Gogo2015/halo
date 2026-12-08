# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `other`
- Reference row (optimization tracks): `qwen3-4b-offline-grpo-1gpu`
- Best-use tracks: none
- Team lead: `@Gogo2015`
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

Four modular optimizations remove Hopper bottlenecks in Halo's Hugging Face model and optimizer paths without altering training numerics or touching any reference-benchmark config:

1. **Hopper FlashAttention-3 default for unpinned text offline GRPO** (`scripts/training/grpo/offline.py`, `halo/models/attention/selection.py`): On Hopper, Halo turns cuDNN SDPA off due to `pytorch/pytorch#196678`, so unpinned offline GRPO fell through `"sdpa"` to Ampere `sm_80` mem-efficient SDPA on padded 2D batches. Unpinned Hopper text offline GRPO now selects `flash_attention_3` when available.
2. **Transparent backbone-level padded unpadding** (`halo/models/attention/padded_unpad.py`, `halo/model_loading/model_preparation.py`): Under FlashAttention, 2D-padded CausalLM batches are compacted once before the backbone with pure-device `cu_seqlens` and exact RoPE column positions (`indices % seq_len`), running attention, MLP, and `lm_head` only over real tokens before scattering logits back to `(B, S, V)`.
3. **Dense Qwen3 Liger spec + token-threshold dispatch** (`halo/model_loading/liger/family_specs.py`, `halo/model_loading/liger/fused_modules.py`): Adds a delegating `LigerFamilySpec` for dense `qwen3` and routes fused GLU/RoPE Triton kernels only when token count is at least 1,024, using native ATen on small launch-bound batches where Python Triton dispatch costs more than it saves.
4. **Hopper fused `AdamWBF16` with reusable pinned staging** (`halo/optimizers/adamw_bf16.py`): Enables Hopper (`sm_90`) in multi-tensor fused launch (398 per-tensor launches per step down to 2) and reuses double-buffered pinned host/device table buffers instead of calling `cudaHostAlloc`/`cudaHostFree` each step.

## Result

- **Headline:** `7.07 -> 11.9 samples/s/GPU` (**`1.686×`**, `+68.6%` geometric mean over 2 of 2 points, both outside noise).
- **Conditions:** 1× NVIDIA H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), `Qwen/Qwen3-4B-Instruct-2507`, reference row `qwen3-4b-offline-grpo-1gpu` (`openbmb/UltraFeedback` train rollout set), 100 steps, seed 42, 1 discarded warm-up launch + 3 interleaved repeats per side vs `base_commit` `d18283633f241412d888c2d9a3c3858698be38bd`. All checks passed on every repeat (`finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`); peak allocated memory `31.5 -> 31.5 GiB` (batch 1) and `31.6 -> 31.5 GiB` (batch 8); 398/398 parameters stepped on every repeat.
- `seq 6k, batch 1`: `4.43 -> 5.04 samples/s/GPU` (`1.136×`)
- `seq 6k, batch 8`: `11.3 -> 28.2 samples/s/GPU` (`2.501×`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

Needs 1× H200 GPU; takes ~3 minutes from an empty scratch root and Hugging Face cache (72 s warm on HEAD, 114 s warm on base). Full 3-repeat artifacts are committed under `competition/artifacts/opt-hf/`.

## What it builds on

Nothing beyond Halo (`base_commit` `d18283633f241412d888c2d9a3c3858698be38bd`) and the libraries already in Halo's 1.3.0 image (PyTorch, Transformers, FlashAttention-3, Liger-Kernel, Triton).

## Limits

Measured only on 1× NVIDIA H200 (Hopper `sm_90`) on `qwen3-4b-offline-grpo-1gpu`. Blackwell GPUs (B200/B300) already select FlashAttention-4 and fused `AdamWBF16`, so only padded unpadding and the adaptive Liger threshold apply there. Padded unpadding only activates on 2D-padded CausalLM batches under FlashAttention and does not affect packed 1D `cu_seqlens` SFT runs. The 1,024-token Liger threshold was calibrated on Qwen3-4B on Hopper and was not swept across other model sizes or multi-GPU layouts.

## Acknowledgment

- Rules read and accepted by: @Gogo2015, 2026-12-03
