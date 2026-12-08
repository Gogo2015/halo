"""Transparent backbone-level unpadding for 2D-padded CausalLM batches under FlashAttention, avoiding wasted compute on
padding tokens across projections, norms, MLPs, and ``lm_head`` while keeping exact RoPE positions and varlen bounds."""

from __future__ import annotations

import functools
import inspect
import itertools
import logging

import torch
from transformers import AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import compressed_layer_types, has_gated_delta_net_layers
from halo.models.attention.prefix_lm import has_prefix_lm_attention
from halo.models.attention.selection import (
    effective_attn_implementation,
    has_attention_logit_softcap,
    is_flash_attn_implementation,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, resolve_head_transform_spec
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.introspection.model_classes import is_remote_code_class, mapped_model_class
from halo.models.moe.family_specs import attention_reads_row_positions
from halo.models.segment_markers import find_unmarked_sequence_mixer, packing_isolation_is_measured

logger = logging.getLogger(__name__)

_PADDED_UNPAD_ATTR = "_halo_padded_causal_lm_unpad"
_REQUIRED_FORWARD_PARAMS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "position_ids",
        "inputs_embeds",
        "labels",
        "use_cache",
        "logits_to_keep",
    }
)
_BLOCKING_KWARGS = frozenset({"cu_seq_lens_q", "cu_seq_lens_k", "token_type_ids", "cache_position", "shift_labels"})


class _ScatterLogits(torch.autograd.Function):
    """Scatter ``[N, V]`` real-token logits into ``[B, K, V]`` without saving the zero-padded plane for backward."""

    @staticmethod
    def forward(ctx, kept_logits: torch.Tensor, dest: torch.Tensor, batch_size: int, width: int) -> torch.Tensor:
        ctx.save_for_backward(dest)
        out = kept_logits.new_zeros((batch_size * width, kept_logits.size(-1)))
        out.index_copy_(0, dest, kept_logits)
        return out.view(batch_size, width, kept_logits.size(-1))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (dest,) = ctx.saved_tensors
        grad_kept = grad_output.reshape(-1, grad_output.size(-1)).index_select(0, dest)
        return grad_kept, None, None, None


def supports_padded_causal_lm_unpad(model_config, model_class: type | None) -> bool:
    """Whether ``model_class`` is a standard in-library text ``ForCausalLM`` whose packed varlen isolation is measured
    and whose head is an identity projection."""
    if model_config is None or model_class is None or is_remote_code_class(model_class):
        return False
    if config_declares_multimodality(model_config):
        return False
    if has_prefix_lm_attention(model_config) or has_attention_logit_softcap(model_config):
        return False
    if uses_gpt_oss_sinks(model_config) or attention_reads_row_positions(model_config):
        return False
    if has_gated_delta_net_layers(model_config) or find_unmarked_sequence_mixer(model_config) is not None:
        return False
    if compressed_layer_types(model_config) or not packing_isolation_is_measured(model_config):
        return False
    if resolve_head_transform_spec(model_class).transform(model_config) != IDENTITY_HEAD_TRANSFORM:
        return False
    params = inspect.signature(model_class.forward).parameters
    return params.keys() >= _REQUIRED_FORWARD_PARAMS


def _can_unpad_call(
    model,
    *,
    input_ids,
    attention_mask,
    inputs_embeds,
    past_key_values,
    labels,
    use_cache,
    logits_to_keep,
    output_attentions,
    output_hidden_states,
    extra_kwargs: dict,
) -> bool:
    if not is_flash_attn_implementation(effective_attn_implementation(getattr(model, "config", None))):
        return False
    if input_ids is None or input_ids.ndim != 2 or input_ids.numel() == 0:
        return False
    if attention_mask is None or attention_mask.ndim != 2 or attention_mask.shape != input_ids.shape:
        return False
    if inputs_embeds is not None or past_key_values is not None or labels is not None:
        return False
    if not isinstance(logits_to_keep, int) or logits_to_keep < 0:
        return False
    if output_attentions or output_hidden_states:
        return False
    config = model.config
    if getattr(config, "output_attentions", False) or getattr(config, "output_hidden_states", False):
        return False
    if extra_kwargs.get("output_router_logits", False) or (_BLOCKING_KWARGS & extra_kwargs.keys()):
        return False
    backbone = getattr(model, "model", None)
    if backbone is None or getattr(model, "lm_head", None) is None:
        return False
    gc_active = bool(getattr(backbone, "gradient_checkpointing", False)) and model.training
    effective_use_cache = (use_cache if use_cache is not None else getattr(config, "use_cache", False)) and not gc_active
    return not effective_use_cache


def _build_unpad_forward(original_forward):
    signature = inspect.signature(original_forward)
    has_output_attentions = "output_attentions" in signature.parameters
    has_output_hidden_states = "output_hidden_states" in signature.parameters

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        extra_kwargs = dict(arguments.get("kwargs", ()))
        input_ids = arguments["input_ids"]
        attention_mask = arguments["attention_mask"]
        position_ids = arguments["position_ids"]
        logits_to_keep = arguments["logits_to_keep"]
        output_attentions = arguments.get("output_attentions", extra_kwargs.get("output_attentions", False))
        output_hidden_states = arguments.get("output_hidden_states", extra_kwargs.get("output_hidden_states", False))

        cache_obj = (
            arguments.get("past_key_values")
            if arguments.get("past_key_values") is not None
            else arguments.get("cache", extra_kwargs.get("past_key_values", extra_kwargs.get("cache")))
        )

        if not _can_unpad_call(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=arguments["inputs_embeds"],
            past_key_values=cache_obj,
            labels=arguments["labels"],
            use_cache=arguments["use_cache"],
            logits_to_keep=logits_to_keep,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            extra_kwargs=extra_kwargs,
        ):
            return original_forward(self, *args, **kwargs)

        batch_size, seq_len = input_ids.shape
        mask_bool = attention_mask.bool()
        seqlens_list = mask_bool.sum(dim=-1, dtype=torch.int32).tolist()
        if min(seqlens_list) == 0:
            return original_forward(self, *args, **kwargs)

        keep = seq_len if logits_to_keep == 0 else min(logits_to_keep, seq_len)
        backbone_kwargs = dict(extra_kwargs)
        if has_output_attentions:
            backbone_kwargs["output_attentions"] = False
        if has_output_hidden_states:
            backbone_kwargs["output_hidden_states"] = False

        # One full row with no padding skips gather/scatter while pinning varlen bounds once to avoid per-layer
        # packed-sequence probes inside transformers' flash attention path.
        if batch_size == 1 and seqlens_list[0] == seq_len:
            cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=input_ids.device)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=None,
                position_ids=position_ids,
                use_cache=False,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=seq_len,
                max_length_k=seq_len,
                **backbone_kwargs,
            )
            hidden = outputs.last_hidden_state
            if keep < seq_len:
                hidden = hidden[:, -keep:, :]
            return CausalLMOutputWithPast(logits=self.lm_head(hidden))

        cu_seqlens = torch.tensor(
            [0, *itertools.accumulate(seqlens_list)], dtype=torch.int32, device=input_ids.device
        )
        max_len = max(seqlens_list)
        indices = torch.nonzero(mask_bool.reshape(-1), as_tuple=False).flatten()
        flat_input_ids = input_ids.reshape(-1).index_select(0, indices).unsqueeze(0)
        if position_ids is None:
            # Match stock CausalLM column positions so RoPE cos/sin stays identical on left-padded rows.
            flat_position_ids = (indices % seq_len).unsqueeze(0)
        else:
            flat_position_ids = position_ids.expand(batch_size, seq_len).reshape(-1).index_select(0, indices).unsqueeze(0)

        outputs = self.model(
            input_ids=flat_input_ids,
            attention_mask=None,
            position_ids=flat_position_ids,
            use_cache=False,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_len,
            max_length_k=max_len,
            **backbone_kwargs,
        )
        flat_hidden = outputs.last_hidden_state[0]
        start_col = seq_len - keep
        cols = indices % seq_len
        kept_mask = cols >= start_col
        kept_indices = indices[kept_mask]
        if kept_indices.numel() == 0:
            vocab_size = self.lm_head.weight.size(0)
            return CausalLMOutputWithPast(
                logits=flat_hidden.new_zeros((batch_size, keep, vocab_size))
            )
        kept_hidden = flat_hidden[kept_mask]
        kept_logits = self.lm_head(kept_hidden)
        dest = (kept_indices // seq_len) * keep + ((kept_indices % seq_len) - start_col)
        logits = _ScatterLogits.apply(kept_logits, dest, batch_size, keep)
        return CausalLMOutputWithPast(logits=logits)

    setattr(forward, _PADDED_UNPAD_ATTR, True)
    return forward


def install_padded_causal_lm_unpad(model_config, attn_implementation: str | None) -> bool:
    """Wrap an eligible CausalLM class's forward to unpad 2D-padded batches once before layer 0 under FlashAttention."""
    if not is_flash_attn_implementation(attn_implementation):
        return False
    model_class = mapped_model_class(model_config, AutoModelForCausalLM)
    if not supports_padded_causal_lm_unpad(model_config, model_class):
        return False
    if getattr(model_class.forward, _PADDED_UNPAD_ATTR, False):
        return False
    patch_layer_forward(model_class, _build_unpad_forward(model_class.forward))
    return True
