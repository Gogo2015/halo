#!/usr/bin/env python
"""Stage 2 text Offline GRPO continuing directly from a Stage 1 PEFT LoRA adapter on Nemotron-3.5-Lightning."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import partial

from peft import PeftModel

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template, warn_if_reply_misses_generation_prompt
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.entrypoints.data_setup import load_script_datasets
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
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


def _render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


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
    base_model, tokenizer = load_model_and_tokenizer(
        context, offline_grpo_config, model_config, args, attn_default=requested_attn
    )
    tokenizer, _ = apply_prompt_completion_window(
        args,
        base_model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )

    model = PeftModel.from_pretrained(base_model, args.init_adapter_path, is_trainable=True)
    if offline_grpo_config.gradient_checkpointing:
        model.enable_input_require_grads()
    log_model_info(model, tokenizer)

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}
    warn_if_reply_misses_generation_prompt(tokenizer)
    ds_processed = coordinated_map(
        ds,
        partial(_render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
        desc="Applying chat templates",
        **map_kwargs,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args, offline_grpo_config, model, context, generate_callback=None, multimodal_rows=False
    )
    barrier()

    export_processor = load_export_processor(model_config, args, tokenizer)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=ds_processed["train"],
        eval_dataset=ds_processed["test"],
        processing_class=tokenizer,
        peft_config=None,
        ref_model=None,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        is_vlm=False,
    )
    trainer.export_processing_class = export_processor
    run_trainer(trainer, context, method_name="Offline GRPO (Stage 2 Nemotron LoRA)")


if __name__ == "__main__":
    with_distributed_teardown(main)()
