#!/usr/bin/env python3
"""Run whole-model GPU inference through vLLM with FP8 quantization enabled."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


INSTALL_HINT = """missing dependency: {name}

Install the vLLM GPU stack in an environment with CUDA-enabled PyTorch:
  python3 -m pip install vllm datasets

The current process must be able to allocate on an NVIDIA GPU. CPU-only PyTorch
builds cannot run this script.
"""


def import_vllm():
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:  # pragma: no cover - exercised only without deps
        raise SystemExit(INSTALL_HINT.format(name=exc.name)) from exc
    return LLM, SamplingParams


def extract_text_value(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, dict):
        for key in ("content", "text", "value", "prompt", "instruction"):
            text = extract_text_value(value.get(key))
            if text:
                return text
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            text = extract_text_value(item)
            if text:
                return text
    return None


def extract_conversation_prompt(value: object) -> str | None:
    if not isinstance(value, (list, tuple)):
        return extract_text_value(value)

    for message in value:
        if not isinstance(message, dict):
            continue
        role = str(
            message.get("role")
            or message.get("from")
            or message.get("speaker")
            or ""
        ).lower()
        if role in {"user", "human", "prompter"}:
            text = extract_text_value(message)
            if text:
                return text
    return extract_text_value(value)


def extract_prompt_from_example(
    example: dict[str, object],
    *,
    field: str | None,
) -> str | None:
    if field:
        return extract_conversation_prompt(example.get(field))

    for key in ("prompt", "instruction", "question", "query", "input", "text"):
        if key in example:
            text = extract_text_value(example[key])
            if text:
                return text

    for key in ("messages", "conversation", "conversations", "dialog", "dialogue"):
        if key in example:
            text = extract_conversation_prompt(example[key])
            if text:
                return text
    return None


def load_dataset_prompts(args: argparse.Namespace) -> list[str]:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - exercised only without deps
        raise SystemExit(INSTALL_HINT.format(name=exc.name)) from exc

    dataset_args = [args.dataset]
    if args.dataset_config:
        dataset_args.append(args.dataset_config)
    dataset = load_dataset(
        *dataset_args,
        split=args.dataset_split,
        streaming=not args.dataset_no_streaming,
    )

    prompts: list[str] = []
    for example in dataset:
        text = extract_prompt_from_example(example, field=args.dataset_field)
        if not text:
            continue
        prompts.append(text[: args.max_prompt_chars])
        if len(prompts) >= args.dataset_count:
            break
    if len(prompts) < args.dataset_count:
        raise RuntimeError(
            f"dataset yielded only {len(prompts)} usable prompts; "
            f"requested {args.dataset_count}"
        )
    return prompts


def build_prompts(args: argparse.Namespace) -> list[str]:
    if args.dataset:
        return load_dataset_prompts(args)
    return [args.prompt]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run whole-model GPU inference in vLLM with FP8 online "
            "quantization enabled."
        )
    )
    parser.add_argument(
        "--model",
        default="facebook/opt-125m",
        help=(
            "Hugging Face model id or local path. Use a vLLM-supported model; "
            "facebook/opt-125m is the vLLM FP8 docs smoke-test model."
        ),
    )
    parser.add_argument("--prompt", default="Hello, my name is")
    parser.add_argument("--dataset", default=None, help="optional HF dataset id")
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--dataset-field", default=None)
    parser.add_argument("--dataset-count", type=int, default=1000)
    parser.add_argument("--dataset-no-streaming", action="store_true")
    parser.add_argument(
        "--max-prompt-chars",
        type=int,
        default=4096,
        help="truncate dataset prompt strings before passing them to vLLM",
    )
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--dtype",
        default="auto",
        help="vLLM model dtype argument; keep 'auto' for FP8 online quantization",
    )
    parser.add_argument(
        "--quantization",
        default="fp8_per_tensor",
        help=(
            "vLLM quantization argument. The current vLLM online FP8 scheme "
            "name is fp8_per_tensor; older vLLM releases may use fp8."
        ),
    )
    parser.add_argument(
        "--kv-cache-dtype",
        default="fp8_e4m3",
        help=(
            "vLLM KV cache dtype. Use fp8_e4m3 for FP8 KV cache or auto for "
            "the model default."
        ),
    )
    parser.add_argument(
        "--calculate-kv-scales",
        action="store_true",
        help="ask vLLM to estimate KV FP8 scales during warmup",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0, help="0 disables top-k")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="disable CUDA graphs; useful for debugging vLLM startup issues",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.dataset_count <= 0:
        raise SystemExit("--dataset-count must be positive")
    if args.max_prompt_chars <= 0:
        raise SystemExit("--max-prompt-chars must be positive")
    if args.max_model_len <= 0:
        raise SystemExit("--max-model-len must be positive")
    if args.max_num_seqs <= 0:
        raise SystemExit("--max-num-seqs must be positive")
    if not 0.0 < args.gpu_memory_utilization <= 1.0:
        raise SystemExit("--gpu-memory-utilization must be in (0, 1]")
    if args.tensor_parallel_size <= 0:
        raise SystemExit("--tensor-parallel-size must be positive")
    if args.temperature < 0:
        raise SystemExit("--temperature must be non-negative")
    if not 0.0 < args.top_p <= 1.0:
        raise SystemExit("--top-p must be in (0, 1]")
    if args.top_k < 0:
        raise SystemExit("--top-k must be 0 to disable, or at least 1")
    if args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be positive")


def main() -> int:
    args = parse_args()
    validate_args(args)
    LLM, SamplingParams = import_vllm()
    prompts = build_prompts(args)

    print(f"model={args.model}")
    print(f"prompts={len(prompts)}")
    print(
        f"vllm_fp8=quantization={args.quantization} "
        f"kv_cache_dtype={args.kv_cache_dtype} "
        f"calculate_kv_scales={args.calculate_kv_scales}"
    )
    print(
        "note=vLLM owns the full GPU inference path. For online FP8, vLLM "
        "quantizes supported Linear/MoE layers to FP8 E4M3 W8A8; non-linear "
        "ops and unsupported modules follow vLLM's GPU implementation."
    )

    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        quantization=args.quantization,
        kv_cache_dtype=args.kv_cache_dtype,
        calculate_kv_scales=args.calculate_kv_scales,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=args.trust_remote_code,
        enforce_eager=args.enforce_eager,
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
        max_tokens=args.max_tokens,
    )

    started = time.monotonic()
    outputs = llm.generate(prompts, sampling_params)
    elapsed = time.monotonic() - started

    total_output_tokens = 0
    jsonl = None
    if args.output_jsonl is not None:
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        jsonl = args.output_jsonl.open("w", encoding="utf-8")

    try:
        for index, output in enumerate(outputs):
            generated = output.outputs[0]
            token_ids = list(generated.token_ids)
            total_output_tokens += len(token_ids)
            record = {
                "index": index,
                "prompt": output.prompt,
                "text": generated.text,
                "token_ids": token_ids,
                "finish_reason": generated.finish_reason,
            }
            if jsonl is not None:
                jsonl.write(json.dumps(record, ensure_ascii=True) + "\n")
            if index < 3:
                print(f"sample[{index}]={generated.text!r}")
    finally:
        if jsonl is not None:
            jsonl.close()

    tokens_per_second = total_output_tokens / elapsed if elapsed > 0 else 0.0
    print(
        f"generated_tokens={total_output_tokens} elapsed_s={elapsed:.3f} "
        f"tokens_per_s={tokens_per_second:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
