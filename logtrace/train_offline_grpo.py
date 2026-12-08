#!/usr/bin/env python
"""Stage 2 text Offline GRPO continuing directly from a Stage 1 PEFT LoRA adapter on Nemotron-3.5-Lightning."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from peft import PeftModel

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.data_setup import load_script_datasets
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
        script_prefix="logtrace-offline-grpo",
        trainer_cls=OfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config
    ds, dataset_presharded = load_script_datasets(
        args, parallelism_config, conversation_field=args.conversation_field
    )

    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    policy = load_policy_model(
        context, offline_grpo_config, model_config, args, vlm_run=False, attn_default=requested_attn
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

    model = PeftModel.from_pretrained(base_model, args.init_adapter_path, is_trainable=True)
    if offline_grpo_config.gradient_checkpointing:
        model.enable_input_require_grads()
    log_model_info(model, tokenizer)

    callbacks = configure_balancing_and_build_callbacks(
        args, offline_grpo_config, model, context, generate_callback=None, multimodal_rows=False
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
        is_vlm=False,
    )
    run_trainer(trainer, context, method_name="Offline GRPO (Stage 2 Nemotron LoRA)")


if __name__ == "__main__":
    with_distributed_teardown(main)()
