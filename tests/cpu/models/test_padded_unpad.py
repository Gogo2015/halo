#!/usr/bin/env python
"""CPU tests for transparent backbone-level unpadding of 2D-padded CausalLM batches under FlashAttention."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import Gemma2Config, Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from halo.models.attention.padded_unpad import (
    _build_unpad_forward,
    _ScatterLogits,
    install_padded_causal_lm_unpad,
    supports_padded_causal_lm_unpad,
)


class _ToyBackbone(nn.Module):
    """Position-sensitive, document-isolated toy backbone that behaves identically on padded 2D and packed varlen."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.pos_proj = nn.Linear(1, hidden_size, bias=False)
        self.mix = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gradient_checkpointing = False
        self.calls: list[dict] = []

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        use_cache=None,
        cu_seq_lens_q=None,
        cu_seq_lens_k=None,
        max_length_q=None,
        max_length_k=None,
        **kwargs,
    ):
        self.calls.append(
            {
                "shape": tuple(input_ids.shape),
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "cu_seq_lens_q": cu_seq_lens_q,
                "max_length_q": max_length_q,
            }
        )
        bsz, seq = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(bsz, seq)
        pos_feat = self.pos_proj(position_ids.float().unsqueeze(-1) / 16.0)
        h = self.embed(input_ids) + pos_feat

        # Causal prefix mean within each document so any cross-document leak or wrong position changes outputs.
        if cu_seq_lens_q is not None:
            assert bsz == 1
            parts = []
            bounds = cu_seq_lens_q.tolist()
            for start, end in zip(bounds[:-1], bounds[1:], strict=True):
                seg = h[0, start:end]
                prefix = seg.cumsum(dim=0) / torch.arange(1, end - start + 1, device=h.device).unsqueeze(-1)
                parts.append(self.mix(prefix))
            out = torch.cat(parts, dim=0).unsqueeze(0)
        else:
            mask = torch.ones_like(input_ids, dtype=torch.float32) if attention_mask is None else attention_mask.float()
            masked_h = h * mask.unsqueeze(-1)
            counts = mask.cumsum(dim=1).clamp_min(1.0).unsqueeze(-1)
            out = self.mix(masked_h.cumsum(dim=1) / counts)
        return BaseModelOutputWithPast(last_hidden_state=out)


class _ToyCausalLM(nn.Module):
    def __init__(self, attn_impl: str = "flash_attention_3"):
        super().__init__()
        self.config = SimpleNamespace(
            _attn_implementation=attn_impl,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
        )
        self.model = _ToyBackbone()
        self.lm_head = nn.Linear(16, 32, bias=False)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            **kwargs,
        )
        hidden = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) and logits_to_keep > 0 else slice(None)
        return CausalLMOutputWithPast(logits=self.lm_head(hidden[:, slice_indices, :]))


def test_scatter_logits_forward_and_backward_match_dense():
    kept = torch.randn(5, 12, requires_grad=True)
    dest = torch.tensor([1, 2, 4, 5, 7], dtype=torch.long)
    out = _ScatterLogits.apply(kept, dest, 2, 4)
    assert out.shape == (2, 4, 12)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    expected = grad_out.reshape(8, 12).index_select(0, dest)
    assert torch.allclose(kept.grad, expected)


def test_supports_padded_causal_lm_unpad_gates_on_family_rules():
    assert supports_padded_causal_lm_unpad(Qwen3Config(), Qwen3ForCausalLM)
    # Softcapped attention (Gemma 2) is rejected.
    gemma2_cfg = Gemma2Config(attn_logit_softcapping=50.0)
    assert not supports_padded_causal_lm_unpad(gemma2_cfg, Qwen3ForCausalLM)
    assert not supports_padded_causal_lm_unpad(Qwen3Config(), None)


def test_unpad_forward_matches_stock_padded_logits_and_gradients():
    torch.manual_seed(0)
    ref = _ToyCausalLM("flash_attention_3")
    opt = copy.deepcopy(ref)
    wrapped = _build_unpad_forward(_ToyCausalLM.forward)

    # Left-padded prompts + right-padded completions (exact offline GRPO layout).
    input_ids = torch.tensor(
        [
            [0, 0, 5, 7, 9, 11, 0, 0],
            [3, 4, 6, 8, 10, 12, 14, 16],
            [0, 2, 4, 6, 8, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    logits_to_keep = 5  # last 5 columns (1 prompt-last + 4 completion slots)

    ref_logits = ref(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep).logits
    opt_logits = wrapped(opt, input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep).logits

    # Verify backbone saw only the 16 real tokens (not 24 padded tokens).
    assert opt.model.calls[-1]["shape"] == (1, 16)
    assert opt.model.calls[-1]["cu_seq_lens_q"].tolist() == [0, 4, 12, 16]
    assert opt.model.calls[-1]["max_length_q"] == 8

    # Every real position in the kept slice must match bit-for-bit (fp32 exact here).
    kept_mask = attention_mask[:, -logits_to_keep:].bool()
    assert torch.allclose(opt_logits[kept_mask], ref_logits[kept_mask], atol=1e-6)
    assert torch.equal(opt_logits[~kept_mask], torch.zeros_like(opt_logits[~kept_mask]))

    # Gradients from a masked loss (like GRPO completion_mask) must match identically.
    weights = torch.randn_like(ref_logits) * kept_mask.unsqueeze(-1).float()
    (ref_logits * weights).sum().backward()
    (opt_logits * weights).sum().backward()
    for (name, p_ref), (_, p_opt) in zip(ref.named_parameters(), opt.named_parameters(), strict=True):
        assert torch.allclose(p_opt.grad, p_ref.grad, atol=1e-5), f"grad mismatch on {name}"


def test_single_row_unpadded_pins_varlen_bounds_without_gather():
    torch.manual_seed(1)
    model = _ToyCausalLM("flash_attention_3")
    wrapped = _build_unpad_forward(_ToyCausalLM.forward)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    ref_logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=4).logits
    opt_logits = wrapped(model, input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=4).logits
    assert model.model.calls[-1]["shape"] == (1, 6)
    assert model.model.calls[-1]["cu_seq_lens_q"].tolist() == [0, 6]
    assert torch.allclose(opt_logits, ref_logits, atol=1e-6)


def test_guard_falls_back_for_sdpa_use_cache_labels_and_empty_rows():
    model = _ToyCausalLM("sdpa")
    wrapped = _build_unpad_forward(_ToyCausalLM.forward)
    ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])

    wrapped(model, input_ids=ids, attention_mask=mask)
    assert model.model.calls[-1]["cu_seq_lens_q"] is None

    model.config._attn_implementation = "flash_attention_3"
    wrapped(model, input_ids=ids, attention_mask=mask, use_cache=True)
    assert model.model.calls[-1]["cu_seq_lens_q"] is None

    wrapped(model, input_ids=ids, attention_mask=mask, labels=ids)
    assert model.model.calls[-1]["cu_seq_lens_q"] is None

    empty_mask = torch.tensor([[1, 1, 1], [0, 0, 0]])
    wrapped(model, input_ids=ids, attention_mask=empty_mask)
    assert model.model.calls[-1]["cu_seq_lens_q"] is None


def test_install_padded_causal_lm_unpad_is_idempotent():
    cfg = Qwen3Config()
    assert not install_padded_causal_lm_unpad(cfg, "sdpa")
    first = install_padded_causal_lm_unpad(cfg, "flash_attention_3")
    second = install_padded_causal_lm_unpad(cfg, "flash_attention_3")
    assert not second
    # Either this test installed it or an earlier test in the process already had.
    assert isinstance(first, bool)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
