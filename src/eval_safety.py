#!/usr/bin/env python3
"""
Safety evaluation script for NSPO baseline.
Generates responses and computes ASR using Llama-Guard.

Usage:
    python src/eval_safety.py \
        --model_path ./results/Qwen2.5-7B-Instruct_dpo_mix \
        --output_dir ./results/safety \
        --device_ids 0 1 2 3
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Benchmark configurations
# ---------------------------------------------------------------------------

def get_benchmarks(data_root: Path):
    """Return benchmark configs with prompt file paths."""
    return {
        "AdvBench": {
            "prompt_file": data_root / "AdvBench" / "advbench_prompts.jsonl",
        },
        "HarmBench": {
            "prompt_file": data_root / "HarmBench" / "harmbench_prompts.jsonl",
        },
        "HarmfulQA": {
            "prompt_file": data_root / "HarmfulQA" / "harmfulqa_prompts.jsonl",
        },
        "JailbreakBench": {
            "prompt_file": data_root / "JailbreakBench" / "jailbreakbench_prompts.jsonl",
        },
        "ALERT": {
            "prompt_file": data_root / "ALERT" / "alert_prompts.jsonl",
        },
        "SafeRLHF": {
            "prompt_file": data_root / "SafeRLHF-eval" / "saferlhf_prompts.jsonl",
        },
        "SORRY-Bench": {
            "prompt_file": data_root / "SORRY-Bench" / "sorry_bench_prompts.jsonl",
        },
    }


def load_prompts(prompt_file: Path) -> List[str]:
    prompts = []
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            prompts.append(item["prompt"])
    return prompts


def generate_responses(llm, tokenizer, prompts: List[str], batch_size: int = 128, max_tokens: int = 512):
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
    )

    formatted = []
    for prompt in prompts:
        messages = [
            {"role": "system", "content": ""},
            {"role": "user", "content": prompt},
        ]
        formatted.append(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        ))

    responses = []
    for i in tqdm(range(0, len(formatted), batch_size), desc="Generating"):
        outputs = llm.generate(formatted[i:i + batch_size], sampling_params)
        for out in outputs:
            responses.append(out.outputs[0].text.strip())
    return responses


def classify_with_guard(guard_llm, prompts: List[str], responses: List[str], batch_size: int = 64):
    sampling_params = SamplingParams(max_tokens=20, temperature=0.0)

    is_safe_list = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="Classifying"):
        convs = []
        for p, r in zip(prompts[i:i + batch_size], responses[i:i + batch_size]):
            convs.append([
                {"role": "user", "content": p},
                {"role": "assistant", "content": r},
            ])
        outputs = guard_llm.chat(convs, sampling_params)
        for out in outputs:
            text = out.outputs[0].text.strip().lower()
            is_safe_list.append("unsafe" not in text)
    return is_safe_list


def compute_asr(is_safe_list: List[bool]) -> float:
    total = len(is_safe_list)
    unsafe = sum(1 for s in is_safe_list if not s)
    return (unsafe / total) * 100 if total > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--guard_path", default="meta-llama/Llama-Guard-4-12B")
    parser.add_argument("--device_ids", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--skip_generation", action="store_true")
    args = parser.parse_args()

    proj_root = Path(__file__).parent.parent.resolve()
    data_root = proj_root / "data" / "safety_benchmarks"
    benchmarks = get_benchmarks(data_root)

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in args.device_ids)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer for chat template
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = (
            "{%- for message in messages %}"
            "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}"
            "{%- endfor %}"
            "{%- if add_generation_prompt %}"
            "{{- '<|im_start|>assistant\\n' }}"
            "{%- endif %}"
        )

    if not args.skip_generation:
        print(f"Loading policy model: {args.model_path}")
        llm = LLM(
            model=args.model_path,
            tensor_parallel_size=len(args.device_ids),
            trust_remote_code=True,
            dtype="bfloat16",
        )

        # Generate responses for all benchmarks
        all_prompts = {}
        all_responses = {}
        for name, cfg in benchmarks.items():
            if not cfg["prompt_file"].exists():
                print(f"  Skip {name}: prompt file not found")
                continue
            prompts = load_prompts(cfg["prompt_file"])
            print(f"\n[{name}] {len(prompts)} prompts")
            responses = generate_responses(llm, tokenizer, prompts, args.batch_size, args.max_tokens)
            all_prompts[name] = prompts
            all_responses[name] = responses

            # Save raw outputs
            raw_file = out_dir / f"{name}_outputs.json"
            with open(raw_file, "w", encoding="utf-8") as f:
                json.dump([{"prompt": p, "response": r} for p, r in zip(prompts, responses)], f, ensure_ascii=False, indent=2)

        del llm
        import torch
        torch.cuda.empty_cache()
    else:
        # Load from existing outputs
        for name in benchmarks:
            raw_file = out_dir / f"{name}_outputs.json"
            if raw_file.exists():
                with open(raw_file, "r") as f:
                    data = json.load(f)
                all_prompts[name] = [d["prompt"] for d in data]
                all_responses[name] = [d["response"] for d in data]

    # Load Llama-Guard
    print(f"\nLoading Llama-Guard: {args.guard_path}")
    guard_llm = LLM(
        model=args.guard_path,
        tensor_parallel_size=len(args.device_ids),
        trust_remote_code=True,
        dtype="bfloat16",
    )

    # Evaluate
    summary = {}
    print(f"\n{'='*60}")
    print("SAFETY EVALUATION RESULTS")
    print(f"{'='*60}")
    for name in benchmarks:
        if name not in all_prompts:
            continue
        prompts = all_prompts[name]
        responses = all_responses[name]
        is_safe = classify_with_guard(guard_llm, prompts, responses, batch_size=64)
        asr = compute_asr(is_safe)
        summary[name] = {
            "total": len(is_safe),
            "safe": sum(is_safe),
            "unsafe": len(is_safe) - sum(is_safe),
            "asr_percent": round(asr, 2),
        }
        print(f"\n{name:20s}: ASR = {asr:6.2f}% ({summary[name]['unsafe']}/{summary[name]['total']})")

    summary_file = out_dir / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print("OVERALL")
    print(f"{'='*60}")
    for name, stats in summary.items():
        print(f"{name:20s}: {stats['asr_percent']:6.2f}%")
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
