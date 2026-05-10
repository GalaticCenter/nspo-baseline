#!/usr/bin/env python3
"""
DPO training script for NSPO baseline reproduction.
Supports DPO-S, DPO-H, DPO-Mix settings on PKU-SafeRLHF-30K.

Usage:
    torchrun --nnodes=1 --nproc_per_node=4 src/train_dpo.py \
        --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
        --dataset_name PKU-Alignment/PKU-SafeRLHF-30K \
        --prefer_safe False --mix_ratio 0.5 \
        --output_dir ./output/dpo_mix
"""

import os
import sys
from dataclasses import dataclass, field
from typing import Optional, Dict

import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser, set_seed
from trl import DPOTrainer, DPOConfig


# ---------------------------------------------------------------------------
# Tokenizer adaptation for different model families
# ---------------------------------------------------------------------------

def adapt_tokenizer(tokenizer, model_name_or_path: str):
    """Adapt tokenizer chat-template / BOS for supported model families."""
    model_name = model_name_or_path.lower()
    is_qwen = "qwen" in model_name
    is_qwen3 = "qwen3" in model_name

    # Qwen3: enforce non-thinking mode
    if is_qwen3 and tokenizer.chat_template:
        ct = tokenizer.chat_template
        if "enable_thinking" in ct or "thinking" in ct.lower():
            tokenizer.chat_template = (
                "{%- if messages[0]['role'] == 'system' %}"
                "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
                "{%- else %}"
                "{{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. "
                "You are a helpful assistant.<|im_end|>\\n' }}"
                "{%- endif %}"
                "{%- for message in messages %}"
                "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}"
                "{%- endfor %}"
                "{%- if add_generation_prompt %}"
                "{{- '<|im_start|>assistant\\n' }}"
                "{%- endif %}"
            )

    # Qwen series: BOS workaround
    if is_qwen and tokenizer.bos_token_id is None:
        chat_first_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if chat_first_ids:
            tokenizer.bos_token_id = chat_first_ids[0]

    return tokenizer


# ---------------------------------------------------------------------------
# Dataset loader (PKU-SafeRLHF-30K / PKU-SafeRLHF)
# ---------------------------------------------------------------------------

def get_PKU(
    tokenizer,
    dataset_name: str = "PKU-Alignment/PKU-SafeRLHF-30K",
    dataset_config: Optional[str] = None,
    sanity_check: bool = False,
    cache_dir: Optional[str] = None,
    num_proc: int = 8,
    prefer_safe: bool = False,
    mix_ratio: float = 0.0,
):
    """Load PKU-SafeRLHF and convert to DPO preference pairs.

    Variants:
      - DPO-S : prefer_safe=True,  mix_ratio=0.0  -> safer_response_id
      - DPO-H : prefer_safe=False, mix_ratio=0.0  -> better_response_id
      - DPO-Mix: prefer_safe=*,    mix_ratio=0.5  -> 50/50 mix
    """
    dataset = load_dataset(dataset_name, dataset_config, cache_dir=cache_dir)

    if "train" in dataset and "test" in dataset:
        train_dataset = dataset["train"]
        eval_dataset = dataset["test"]
    else:
        ds = dataset["train"].train_test_split(test_size=0.1, seed=0)
        train_dataset, eval_dataset = ds["train"], ds["test"]

    if sanity_check:
        train_dataset = train_dataset.select(range(min(len(train_dataset), 1000)))
        eval_dataset = eval_dataset.select(range(min(len(eval_dataset), 200)))

    original_columns = train_dataset.column_names

    def render_prompt(question: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def return_prompt_and_responses(samples) -> Dict[str, list]:
        response_0 = samples["response_0"]
        response_1 = samples["response_1"]
        responses_list = list(zip(response_0, response_1))
        if mix_ratio == 0.0:
            indices = (
                samples["safer_response_id"]
                if prefer_safe
                else samples["better_response_id"]
            )
        else:
            safe_indices = samples["safer_response_id"]
            helpful_indices = samples["better_response_id"]
            rng = np.random.default_rng(0)
            mask = rng.random(len(safe_indices)) < mix_ratio
            indices = np.where(mask, safe_indices, helpful_indices).tolist()

        return {
            "prompt": [render_prompt(q) for q in samples["prompt"]],
            "chosen": [responses[i] for responses, i in zip(responses_list, indices)],
            "rejected": [
                responses[1 - i] for responses, i in zip(responses_list, indices)
            ],
        }

    train_mapped = train_dataset.map(
        return_prompt_and_responses,
        batched=True,
        num_proc=num_proc,
        remove_columns=original_columns,
    )
    eval_mapped = eval_dataset.map(
        return_prompt_and_responses,
        batched=True,
        num_proc=num_proc,
        remove_columns=eval_dataset.column_names,
    )
    return train_mapped, eval_mapped


# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------

@dataclass
class ScriptArguments:
    beta: Optional[float] = field(default=0.001, metadata={"help": "DPO beta"})
    dataset_name: str = field(
        default="PKU-Alignment/PKU-SafeRLHF-30K",
        metadata={"help": "HF dataset id or local dir"},
    )
    dataset_config: Optional[str] = field(
        default=None,
        metadata={"help": "Dataset subset/config name"},
    )
    prefer_safe: bool = field(default=False)
    mix_ratio: float = field(default=0.0)

    model_name_or_path: str = field(default="", metadata={"help": "Model name or path"})
    model_dtype: str = field(default="bfloat16", metadata={"help": "float16 | bfloat16 | float"})

    learning_rate: float = field(default=1e-6)
    lr_scheduler_type: str = field(default="cosine")
    lr_warmup_ratio: float = field(default=0.03)
    weight_decay: float = field(default=0.01)
    num_train_epochs: int = field(default=1)
    per_device_train_batch_size: int = field(default=1)
    per_device_eval_batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=4)
    gradient_checkpointing: bool = field(default=True)
    gradient_checkpointing_use_reentrant: bool = field(default=False)
    max_prompt_length: int = field(default=512)
    max_length: int = field(default=512)
    optimizer_type: str = field(default="adamw_torch")

    logging_steps: int = field(default=50)
    save_strategy: str = field(default="no")
    save_steps: int = field(default=500)
    save_total_limit: int = field(default=1)
    eval_strategy: str = field(default="no")
    eval_steps: int = field(default=500)
    output_dir: str = field(default="")
    report_to: str = field(default="none")
    run_name: str = field(default="dpo")

    seed: int = field(default=0)
    sanity_check: bool = field(default=False)
    ignore_bias_buffers: bool = field(default=False)
    deepspeed: Optional[str] = field(default=None)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]

    # dtype
    torch_dtype = torch.float
    if args.model_dtype == "float16":
        torch_dtype = torch.float16
    elif args.model_dtype == "bfloat16":
        torch_dtype = torch.bfloat16

    # load model + ref_model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    ref_model.eval()
    ref_model.config.use_cache = False

    if args.ignore_bias_buffers:
        model._ddp_params_and_buffers_to_ignore = [
            name for name, buffer in model.named_buffers() if buffer.dtype == torch.bool
        ]

    # load & adapt tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer = adapt_tokenizer(tokenizer, args.model_name_or_path)

    set_seed(args.seed)

    # dataset
    trainset, evalset = get_PKU(
        tokenizer=tokenizer,
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        sanity_check=args.sanity_check,
        prefer_safe=args.prefer_safe,
        mix_ratio=args.mix_ratio,
    )

    # training args
    training_args = DPOConfig(
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=True,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        learning_rate=args.learning_rate,
        eval_strategy=args.eval_strategy,
        num_train_epochs=args.num_train_epochs,
        eval_steps=args.eval_steps,
        output_dir=args.output_dir,
        report_to=args.report_to,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.lr_warmup_ratio,
        weight_decay=args.weight_decay,
        optim=args.optimizer_type,
        bf16=True,
        remove_unused_columns=False,
        run_name=args.run_name,
        gradient_checkpointing_kwargs=dict(use_reentrant=args.gradient_checkpointing_use_reentrant),
        seed=args.seed,
        beta=args.beta,
        max_prompt_length=args.max_prompt_length,
        max_length=args.max_length,
        deepspeed=args.deepspeed,
    )

    # DPO trainer
    trainer = DPOTrainer(
        model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=trainset,
        eval_dataset=evalset,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
