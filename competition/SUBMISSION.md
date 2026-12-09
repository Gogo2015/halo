# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@Gogo2015`
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

Unmodified Halo trains `meta-models/Muse-Glimmer-30B` LoRA SFT through eager PyTorch centered RMSNorm, unfused SiLU-gated MLP/attention-gate ops, a full `[tokens × 202k]` FP32 softcap logits plane (causing OOM at `seq 32k`), per-forward FP32→BF16 LoRA adapter casts (~1,456 casts/step), and full activation recomputation across every decoder layer even when tens of GiB of H200 VRAM sit idle.

Five modular optimizations in `halo/kernels/muse_glimmer.py`, `halo/models/families/muse_glimmer.py`, and `halo/model_loading/model_preparation.py` (zero `.github/sensitive-paths` or reference-kit edits) fix these directly while matching base losses and exact batch digests:

1. **Fused Muse-Glimmer Triton kernels** (`halo/kernels/muse_glimmer.py`): Fused centered RMSNorm (`1 + weight`, FP32 accumulation), fused SiLU-gated SwiGLU MLP, and fused attention output gating.
2. **Chunked fused LM-head + tanh-softcap cross-entropy** (`halo/kernels/muse_glimmer.py`): Computes softcapped cross-entropy in token chunks without materializing the full `[tokens × 202k]` logits tensor, unlocking `seq 32k, batch 1` (`113.7 GiB` peak allocated) where base OOMs.
3. **Version-cached BF16 LoRA linear** (`halo/models/families/muse_glimmer.py`): Custom autograd BF16 LoRA path with `(weight._version, dtype, data_ptr)`-keyed weight caching, eliminating redundant FP32→BF16 adapter casts per step.
4. **Fused projections & direct attention dispatch** (`halo/models/families/muse_glimmer.py`): Combines QKV/gate-up work and streams directly through Halo's fast attention backend.
5. **Memory-aware selective activation checkpointing** (`halo/models/families/muse_glimmer.py`): Dynamically skips activation recomputation on the trailing `k` decoder layers within a conservative `92%` VRAM ceiling (and drops to `0` skipped layers on smaller GPUs or very large token batches; toggleable via `HALO_MUSE_GLIMMER_SELECTIVE_CKPT=0`).

## Result

- **Headline:** `2,396.0 -> 3,585.7 tokens/s/GPU` (**`1.4966×`**, **`+49.66%`** geometric mean over all `9` both-fit points, `9/9` outside noise, zero slowdowns) **plus `seq 32k, batch 1` unlocked at `3,073.0 tokens/s/GPU` (`113.7 GiB`) where base OOMs**.
- **Per-point speedups (1× H200, 3 interleaved repeats, base → head tokens/s/GPU):**
  - `1k×1`: `1,838.6 -> 3,430.8` | `1k×16`: `2,588.8 -> 3,506.8`
  - `2k×1`: `2,200.5 -> 4,039.1` | `2k×8`: `2,569.4 -> 3,465.9`
  - `4k×1`: `2,428.1 -> 4,274.3` | `4k×5`: `2,556.1 -> 3,387.6` (`125.3 -> 117.6 GiB`)
  - `8k×1`: `2,492.1 -> 3,618.7` | `8k×2`: `2,523.3 -> 3,378.0`
  - `16k×1`: `2,477.4 -> 3,287.0` | `32k×1`: `OOM -> 3,073.0` (`113.7 GiB`)
- **Conditions & verification:** Official unmodified `compare.py run muse-glimmer-30b-sft-lora-1gpu --repeats 3` (`87` launches, `11,007.3 s`) on `1× NVIDIA H200` (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) against `base_commit` `d18283633f241412d888c2d9a3c3858698be38bd`. Every check passed on every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`), all `728/728` updated parameters matched base, all `32` runnable CPU tests pass (`6` skipped) with `ruff check`, and FP32 GPU kernel parity matched within `9.54e-7` loss diff / `5.59e-9` dH max diff.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Runs on 1× H200 in ~2 minutes; verified from fresh `git archive` exports of HEAD (`4,230.6 tokens/s/GPU`, `step1_loss 1.0684`) vs `base_commit` (`2,414.5 tokens/s/GPU`, `step1_loss 1.0681`, identical `batch_digests_sha256`). Full 3-repeat official artifacts are committed under `competition/artifacts/opt-meta/`.

## What it builds on

Nothing beyond Halo (`base_commit` `d18283633f241412d888c2d9a3c3858698be38bd`) and packages preinstalled in Halo 1.3.0 (`torch`, `triton`, `transformers`, `peft`).

## Limits

Targets `meta-models/Muse-Glimmer-30B` text SFT/LoRA on Hopper/Blackwell CUDA GPUs. Memory-aware selective checkpointing activates only for single-GPU runs (`world_size == 1`) and uses free GPU VRAM up to `92%` (falling back automatically to `0` skipped layers on tighter memory budgets). Multi-GPU FSDP2/TP2 and vision-tower training were not benchmarked here.

## Acknowledgment

- Rules read and accepted by: @Gogo2015, 2026-12-03
