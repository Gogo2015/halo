"""Fused Triton kernels, low-memory softcapped CE head, and BF16 Tensor-Core LoRA for Muse Glimmer.

Idempotent; guarded by ``HALO_MUSE_GLIMMER_KERNELS=1`` (default on). Falls back cleanly to upstream
PyTorch on CPU, fp64, KV-cached generation, or non-standard adapter configurations.
"""

from __future__ import annotations

import functools
import logging

import peft.tuners.lora.layer as peft_lora_layer
import torch
import torch.nn as nn
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_modeling

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.kernels.muse_glimmer import (
    centered_rmsnorm,
    centered_rmsnorm_residual_add,
    fast_bf16_lora_linear,
    fused_muse_head_cross_entropy,
    fused_qk_norm_rope,
    fused_sigmoid_gate_mul,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_kernels"
_SILU_COMBINE = GluCombine.silu()
_FUSED_HEAD_DIMS = (64, 128, 256)
_MIN_SAFETY_GIB = 12 * (1024**3)


def _cached_low_precision_weight(module: nn.Linear, dtype: torch.dtype) -> torch.Tensor:
    """Cache low-precision cast of an FP32 LoRA weight, auto-invalidated on every ``optimizer.step()``."""
    weight = module.weight
    key = (weight._version, dtype, weight.data_ptr())
    cached = getattr(module, "_halo_lp_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    cast = weight.detach().to(dtype)
    module._halo_lp_cache = (key, cast)
    return cast


def compute_selective_checkpoint_skip(
    *,
    num_layers: int,
    tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    total_memory_bytes: int,
    allocated_bytes: int,
    trainable_params: int,
) -> int:
    """Number of trailing decoder layers that can safely skip activation recomputation within GPU VRAM.

    Keeping the last ``k`` layers uncheckpointed avoids overlapping their saved activations with backward
    recomputation of earlier layers: backward frees the trailing layers' activations before any earlier
    checkpointed layer recomputes.
    """
    if num_layers <= 0 or tokens <= 0 or total_memory_bytes <= 0:
        return 0
    # Per-layer saved bf16 activation footprint (norms, residuals, QKV/O/LSE, attn gate, MLP gate/up/silu) + 25% slack.
    per_tok_layer = int(
        1.25 * (2 * (7 * hidden_size + (2 * num_attention_heads + 2 * num_key_value_heads) * head_dim + 3 * intermediate_size) + 4 * num_attention_heads)
    )
    bytes_per_layer = tokens * per_tok_layer
    if bytes_per_layer <= 0:
        return 0
    # Checkpointed inputs stored across all layers + peak backward/head workspace + unallocated AdamW states on step 1.
    ckpt_inputs_bytes = num_layers * tokens * 2 * hidden_size
    opt_reserve_bytes = trainable_params * 12
    workspace_bytes = max(_MIN_SAFETY_GIB, 3 * tokens * (4 * hidden_size + 4 * intermediate_size))
    usable_ceiling = int(total_memory_bytes * 0.92)
    avail = usable_ceiling - allocated_bytes - ckpt_inputs_bytes - opt_reserve_bytes - workspace_bytes
    if avail <= 0:
        return 0
    return min(num_layers, int(avail // bytes_per_layer))


def _patch_text_model_selective_checkpointing() -> None:
    cls = getattr(muse_modeling, "MuseGlimmerTextModel", None)
    if cls is None or getattr(cls.forward, _PATCHED_ATTR, False):
        return
    stock = cls.forward

    @functools.wraps(stock)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        skipped: list[nn.Module] = []
        if (
            self.training
            and getattr(self, "gradient_checkpointing", False)
            and not use_cache
            and env_flag("HALO_MUSE_GLIMMER_SELECTIVE_CKPT", True)
            and len(self.layers) > 0
            and getattr(self.layers[0], "gradient_checkpointing", False)
            and (not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1)
        ):
            ref_tensor = inputs_embeds if inputs_embeds is not None else input_ids
            if ref_tensor is not None and ref_tensor.is_cuda:
                tokens = int(ref_tensor.shape[0] * ref_tensor.shape[1]) if ref_tensor.ndim >= 2 else int(ref_tensor.numel())
                cfg = self.config
                trainable = getattr(self, "_halo_trainable_params", None)
                if trainable is None:
                    trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
                    self._halo_trainable_params = trainable
                dev = ref_tensor.device
                n_skip = compute_selective_checkpoint_skip(
                    num_layers=len(self.layers),
                    tokens=tokens,
                    hidden_size=cfg.hidden_size,
                    intermediate_size=cfg.intermediate_size,
                    num_attention_heads=cfg.num_attention_heads,
                    num_key_value_heads=cfg.num_key_value_heads,
                    head_dim=getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
                    total_memory_bytes=torch.cuda.get_device_properties(dev).total_memory,
                    allocated_bytes=torch.cuda.memory_allocated(dev),
                    trainable_params=trainable,
                )
                if n_skip > 0:
                    skipped = list(self.layers[len(self.layers) - n_skip :])
                    for layer in skipped:
                        layer.gradient_checkpointing = False
        try:
            return stock(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        finally:
            for layer in skipped:
                layer.gradient_checkpointing = True

    setattr(forward, _PATCHED_ATTR, True)
    cls.forward = forward


def _patch_centered_rmsnorm() -> None:
    cls = getattr(muse_modeling, "MuseGlimmerTextCenteredRMSNorm", None)
    if cls is None or getattr(cls.forward, _PATCHED_ATTR, False):
        return
    stock = cls.forward

    @functools.wraps(stock)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.dtype != torch.float64:
            return centered_rmsnorm(hidden_states, self.weight, self.eps)
        return stock(self, hidden_states)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)


def _patch_decoder_layer() -> None:
    cls = muse_modeling.MuseGlimmerTextDecoderLayer
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return
    stock = cls.forward

    @functools.wraps(stock)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if not (hidden_states.is_cuda and hidden_states.dtype != torch.float64):
            return stock(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        residual = hidden_states
        hidden_states = centered_rmsnorm(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = centered_rmsnorm_residual_add(
            hidden_states, residual, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps
        )
        residual = hidden_states
        hidden_states = centered_rmsnorm(
            hidden_states, self.pre_feedforward_layernorm.weight, self.pre_feedforward_layernorm.eps
        )
        hidden_states = self.mlp(hidden_states)
        hidden_states = centered_rmsnorm_residual_add(
            hidden_states, residual, self.post_feedforward_layernorm.weight, self.post_feedforward_layernorm.eps
        )
        return hidden_states

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)


def _patch_text_attention() -> None:
    cls = muse_modeling.MuseGlimmerTextAttention
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return
    stock = cls.forward
    all_attn = muse_modeling.ALL_ATTENTION_FUNCTIONS
    eager_attn = muse_modeling.eager_attention_forward

    @functools.wraps(stock)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        **kwargs,
    ):
        if not (
            hidden_states.is_cuda
            and hidden_states.dtype != torch.float64
            and cache is None
            and self.head_dim in _FUSED_HEAD_DIMS
            and getattr(self.qk_norm, "with_scale", False) is False
        ):
            return stock(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q_raw = self.q_proj(hidden_states).view(hidden_shape)
        k_raw = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        query_states = fused_qk_norm_rope(q_raw, cos, sin, self.qk_norm.eps, self.qk_scale_factor)
        key_states = fused_qk_norm_rope(k_raw, cos, sin, self.qk_norm.eps, 1.0)

        attention_interface = all_attn.get_interface(self.config._attn_implementation, eager_attn)
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        gate = self.gate_proj(hidden_states)
        attn_output = fused_sigmoid_gate_mul(attn_output, gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)


def _patch_text_mlp() -> None:
    cls = muse_modeling.MuseGlimmerTextMLP
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return
    stock = cls.forward

    @functools.wraps(stock)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype != torch.float64:
            use_silu = getattr(self, "_halo_is_silu", None)
            if use_silu is None:
                use_silu = is_silu_activation(self.act_fn)
                self._halo_is_silu = use_silu
            if use_silu:
                return self.down_proj(_SILU_COMBINE(self.gate_proj(x), self.up_proj(x)))
        return stock(self, x)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(cls, forward)


def _patch_causal_lm_head() -> None:
    cls = muse_modeling.MuseGlimmerForConditionalGeneration
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return
    stock = cls.forward
    output_cls = muse_modeling.MuseGlimmerCausalLMOutputWithPast

    @functools.wraps(stock)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        # Take the chunked fused head only on GPU training steps with labels where callers consume loss + token_accuracy.
        use_fused_head = (
            labels is not None
            and self.training
            and not use_cache
            and logits_to_keep == 0
            and kwargs.get("return_dict", True) is not False
            and isinstance(self.lm_head, nn.Linear)
            and self.lm_head.weight.is_cuda
            and self.lm_head.weight.dtype != torch.float64
        )
        if not use_fused_head:
            return stock(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        tcfg = self.config.text_config
        loss, token_accuracy = fused_muse_head_cross_entropy(
            hidden_states,
            self.lm_head.weight,
            self.lm_head.bias,
            labels,
            output_multiplier=tcfg.output_multiplier,
            softcap=tcfg.final_logit_softcapping,
            num_items_in_batch=num_items_in_batch,
        )
        result = output_cls(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        result["token_accuracy"] = token_accuracy
        return result

    setattr(forward, _PATCHED_ATTR, True)
    cls.forward = forward


def _patch_peft_bf16_lora_linear() -> None:
    cls = peft_lora_layer.Linear
    if getattr(cls.forward, _PATCHED_ATTR, False):
        return
    stock = cls.forward

    @functools.wraps(stock)
    def forward(self, x: torch.Tensor, *args, **kwargs):
        if (
            not args
            and not kwargs
            and not self.merged
            and not self.disable_adapters
            and len(self.active_adapters) == 1
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and isinstance(self.base_layer, nn.Linear)
            and self.base_layer.weight.dtype == x.dtype
        ):
            adapter = self.active_adapters[0]
            if (
                adapter in self.lora_A
                and not self.use_dora.get(adapter, False)
                and isinstance(self.lora_dropout[adapter], nn.Identity)
            ):
                lora_a = self.lora_A[adapter]
                lora_b = self.lora_B[adapter]
                if (
                    isinstance(lora_a, nn.Linear)
                    and isinstance(lora_b, nn.Linear)
                    and lora_a.bias is None
                    and lora_b.bias is None
                    and lora_a.weight.dtype == torch.float32
                    and lora_b.weight.dtype == torch.float32
                ):
                    return fast_bf16_lora_linear(
                        x,
                        self.base_layer.weight,
                        self.base_layer.bias,
                        lora_a.weight,
                        lora_b.weight,
                        float(self.scaling[adapter]),
                        a_cast=_cached_low_precision_weight(lora_a, x.dtype),
                        b_cast=_cached_low_precision_weight(lora_b, x.dtype),
                    )
        return stock(self, x, *args, **kwargs)

    setattr(forward, _PATCHED_ATTR, True)
    cls.forward = forward


def _warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile Muse Glimmer Triton kernels once at load time (fwd + bwd) so step 1 pays zero JIT latency."""
    cfg = getattr(model, "config", None)
    if cfg is None or not model_type_matches(cfg, "muse_glimmer"):
        return
    tcfg = text_config(cfg)
    head = model.get_output_embeddings()
    if head is None or not head.weight.is_cuda or head.weight.dtype == torch.float64:
        return

    device = head.weight.device
    dtype = head.weight.dtype
    hidden = tcfg.hidden_size
    head_dim = getattr(tcfg, "head_dim", hidden // tcfg.num_attention_heads)
    inter = tcfg.intermediate_size

    x = torch.zeros((1, 2, hidden), device=device, dtype=dtype, requires_grad=True)
    res = torch.zeros((1, 2, hidden), device=device, dtype=dtype, requires_grad=True)
    w = torch.zeros(hidden, device=device, dtype=dtype)
    y = centered_rmsnorm(x, w, tcfg.rms_norm_eps)
    y2 = centered_rmsnorm_residual_add(y, res, w, tcfg.post_norm_eps)
    torch.autograd.grad(y2.sum(), (x, res))

    if head_dim in _FUSED_HEAD_DIMS:
        q = torch.zeros((1, 2, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((1, 2, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
        qr = fused_qk_norm_rope(q, cos, sin, tcfg.rms_norm_eps, tcfg.qk_scale_factor)
        qn = fused_qk_norm_rope(q, None, None, tcfg.rms_norm_eps, 1.0)
        torch.autograd.grad((qr + qn).sum(), (q,))

    a = torch.zeros((1, 2, head_dim * 2), device=device, dtype=dtype, requires_grad=True)
    g = torch.zeros((1, 2, head_dim * 2), device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(fused_sigmoid_gate_mul(a, g).sum(), (a, g))

    mg = torch.zeros((1, 2, inter), device=device, dtype=dtype, requires_grad=True)
    mu = torch.zeros((1, 2, inter), device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(_SILU_COMBINE(mg, mu).sum(), (mg, mu))

    h_ce = torch.zeros((1, 2, hidden), device=device, dtype=dtype, requires_grad=True)
    lbl = torch.tensor([[1, 2]], device=device, dtype=torch.long)
    loss, _ = fused_muse_head_cross_entropy(
        h_ce,
        head.weight.detach(),
        head.bias.detach() if head.bias is not None else None,
        lbl,
        output_multiplier=tcfg.output_multiplier,
        softcap=tcfg.final_logit_softcapping,
    )
    torch.autograd.grad(loss, (h_ce,))


def apply_muse_glimmer_patches() -> None:
    """Install Muse Glimmer fused Triton kernels, chunked softcap CE head, and BF16 LoRA linear."""
    if not env_flag("HALO_MUSE_GLIMMER_KERNELS", True):
        return
    _patch_centered_rmsnorm()
    _patch_decoder_layer()
    _patch_text_attention()
    _patch_text_mlp()
    _patch_text_model_selective_checkpointing()
    _patch_causal_lm_head()
    _patch_peft_bf16_lora_linear()
    register_kernel_warmup(_warm_muse_glimmer_kernels)
    if is_global_main_process():
        logger.info("Patched Muse Glimmer onto fused Triton kernels, chunked softcapped CE head, and BF16 LoRA linear")
