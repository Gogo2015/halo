#!/usr/bin/env python
"""Stage 2 VLM Offline GRPO continuing directly from a Stage 1 PEFT LoRA adapter on meta-models/Muse-Glimmer-30B.

Loads the base VLM via Halo's standard loader, attaches the Stage 1 SFT LoRA adapter in trainable mode, and runs
Halo's native ``OfflineGRPOTrainer`` (DAPO token-mean loss, prob_weighted PG, chunked log-probs, native image rows)
so the output stays a single standalone 728-tensor PEFT LoRA adapter directly on the base model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from peft import PeftModel

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.render_columns import alias_images_column, render_column_checks_across_ranks
from halo.data.vlm_detection import reject_preprocessed_pixel_columns
from halo.entrypoints.data_setup import (
    load_script_datasets,
    resolve_preference_vlm_run,
)
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.runtime.collectives import barrier
from halo.trainers.grpo.offline.offline_rules import reject_offline_vlm_parallelism
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


@dataclass
class Stage2OfflineGRPOScriptArguments(OfflineGRPOScriptArguments):
    init_adapter_path: str | None = field(
        default=None,
        metadata={"help": "Path to a Stage 1 PEFT LoRA adapter directory to continue optimizing with Offline GRPO."},
    )


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        Stage2OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )
    if not args.init_adapter_path:
        raise ValueError("--init_adapter_path is required for Stage 2 LoRA Offline GRPO")

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="diagtrace-offline-grpo",
        trainer_cls=OfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_script_datasets(
        args, parallelism_config, conversation_field=args.conversation_field
    )
    ds = alias_images_column(ds, args.images_field, str(args.dataset))
    is_vlm = resolve_preference_vlm_run(
        args, model_config, ds, text_only_model=args.text_only_model, method="Offline GRPO"
    )
    if not is_vlm:
        raise RuntimeError("Expected VLM image dataset for diagtrace Stage 2 Offline GRPO")
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_preprocessed_pixel_columns(ds, "Offline GRPO")
    reject_offline_vlm_parallelism(parallelism_config)

    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    policy = load_policy_model(
        context, offline_grpo_config, model_config, args, vlm_run=True, attn_default=requested_attn
    )
    base_model, tokenizer = policy.model, policy.tokenizer
    tokenizer, _ = apply_prompt_completion_window(
        args,
        base_model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)

    # Attach Stage 1 SFT LoRA in trainable mode directly on the base model (single standalone adapter).
    model = PeftModel.from_pretrained(base_model, args.init_adapter_path, is_trainable=True)
    if offline_grpo_config.gradient_checkpointing:
        model.enable_input_require_grads()
    log_model_info(model, tokenizer)

    callbacks = configure_balancing_and_build_callbacks(
        args, offline_grpo_config, model, context, generate_callback=None, multimodal_rows=True
    )
    barrier()

    trainer = OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        processing_class=processing_class,
        peft_config=None,
        ref_model=None,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        is_vlm=True,
    )
    run_trainer(trainer, context, method_name="Offline GRPO (Stage 2 VLM LoRA)", extra_start_log=["modality: vlm"])


if __name__ == "__main__":
    with_distributed_teardown(main)()
