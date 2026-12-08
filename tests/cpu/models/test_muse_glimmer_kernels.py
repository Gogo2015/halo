"""CPU unit tests for Muse Glimmer optimization patches, cache invalidation, and selective checkpointing."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.models.families.muse_glimmer import (
    _cached_low_precision_weight,
    apply_muse_glimmer_patches,
    compute_selective_checkpoint_skip,
)


@pytest.mark.cpu
def test_cached_low_precision_weight_invalidates_on_inplace_update() -> None:
    lin = nn.Linear(16, 8, bias=False, dtype=torch.float32)
    c1 = _cached_low_precision_weight(lin, torch.bfloat16)
    c2 = _cached_low_precision_weight(lin, torch.bfloat16)
    assert c1 is c2
    assert c1.dtype == torch.bfloat16
    assert torch.equal(c1, lin.weight.detach().to(torch.bfloat16))

    with torch.no_grad():
        lin.weight.add_(1.0)
    c3 = _cached_low_precision_weight(lin, torch.bfloat16)
    assert c3 is not c1
    assert torch.equal(c3, lin.weight.detach().to(torch.bfloat16))


@pytest.mark.cpu
def test_compute_selective_checkpoint_skip_adapts_to_vram_and_tokens() -> None:
    common = {
        "num_layers": 52,
        "hidden_size": 5120,
        "intermediate_size": 16384,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "allocated_bytes": 60 * (1024**3),
        "trainable_params": 383_385_600,
    }
    # On 140 GiB H200: short sequence skips most/all layers; long sequence checkpoints conservatively.
    skip_1k = compute_selective_checkpoint_skip(**common, tokens=1024, total_memory_bytes=140 * (1024**3))
    skip_4k = compute_selective_checkpoint_skip(**common, tokens=4096, total_memory_bytes=140 * (1024**3))
    skip_16k = compute_selective_checkpoint_skip(**common, tokens=16384, total_memory_bytes=140 * (1024**3))
    skip_64k = compute_selective_checkpoint_skip(**common, tokens=65536, total_memory_bytes=140 * (1024**3))
    assert skip_1k == 52
    assert 40 <= skip_4k <= 52
    assert 5 <= skip_16k < skip_4k
    assert skip_64k < skip_16k
    assert compute_selective_checkpoint_skip(**common, tokens=131072, total_memory_bytes=140 * (1024**3)) == 0

    # On 80 GiB H100: zero skipped layers -> never increases OOM risk on smaller GPUs.
    skip_h100 = compute_selective_checkpoint_skip(**common, tokens=4096, total_memory_bytes=80 * (1024**3))
    assert skip_h100 == 0


@pytest.mark.cpu
def test_apply_muse_glimmer_patches_is_idempotent() -> None:
    apply_muse_glimmer_patches()
    apply_muse_glimmer_patches()
