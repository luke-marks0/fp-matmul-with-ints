# GPU FP8 GEMM and Integerized Strategy Batches

This repo runs real NVIDIA GPU E4M3 FP8 GEMM through cuBLASLt and compares the
FP32 GPU output with integerized matmul strategies over the same FP8 operand
bytes.

## FP8 Inference Policy

Developers should never emulate FP8 operations off-GPU for experiments that are
intended to measure genuine FP8 inference behavior. FP8 inference measurements
must use real hardware FP8 kernels, such as NVIDIA Tensor Core paths exposed
through cuBLASLt or an inference engine that is confirmed to dispatch actual
FP8 GPU matmuls. CPU-side byte quantization, decode-to-FP32 matmuls, or other
software FP8 simulations are useful only for debugging representation logic and
must be labeled as emulation.

## Requirements

- NVIDIA GPU with FP8 Tensor Core support
- CUDA toolkit with `nvcc`
- cuBLASLt
- vLLM with CUDA-enabled PyTorch for whole-model GPU FP8 inference

The first run compiles `gpu_fp8_gemm.cu` into `build/gpu_fp8_gemm`, then reuses
that binary until the CUDA source changes.

## Files

- `tiny_fp_matmul.py`: builds and runs the E4M3 cuBLASLt FP8 GEMM demo
- `gpu_fp8_gemm.cu`: CUDA/cuBLASLt helper, including file IO hooks for exact
  FP8 input bytes and FP32 output bytes
- `compare_integerized_matmul.py`: runs many random matmuls and compares
  strategy error metrics
- `run_vllm_fp8_inference.py`: runs full language-model inference through
  vLLM with FP8 online quantization and FP8 E4M3 KV cache enabled
- `strategies/`: one Python file per integer matmul strategy
- `fp8_int/fp8.py`: FP8 decode/format helpers
- `fp8_int/matrix.py`: FP8 and integer matrix containers
- `fp8_int/integer.py`: baseline integerization and integer matmul helpers
- `fp8_int/error.py`: error metrics against GPU FP32 output
- `fp8_int/gpu_backend.py`: Python wrapper for the CUDA helper
- `fp8_int/strategy_api.py`: context/helper API used by strategy files

## GPU FP8 Demo

```bash
python3 tiny_fp_matmul.py --shape 256x256x256
python3 tiny_fp_matmul.py --self-test
```

The multiply itself is executed by cuBLASLt with FP8 input tensors and FP32
accumulation/output.

## Batch Strategy Comparison

Run every strategy in `strategies/` over 100 random matmuls:

```bash
python3 compare_integerized_matmul.py --shape 16x16x16 --samples 100
```

Run an explicit list over 1000 matmuls:

```bash
python3 compare_integerized_matmul.py \
  --shape 16x16x16 \
  --samples 1000 \
  --strategies baseline,coarser_scale
```

The runner prints a sample progress bar to stderr. Use `--no-progress` when
capturing logs or running under another progress reporter.

List available strategy files:

```bash
python3 compare_integerized_matmul.py --list-strategies
```

The comparison runner computes the GPU result once per sampled matmul, applies
each selected strategy to the same operands, aggregates all output-element
errors, and ranks strategies by RMS error.

## Whole-GPU vLLM FP8 Inference

Use this path when the requirement is genuine full inference on GPU, not a
Python/CPU model wrapper around selected GPU matmuls. `run_vllm_fp8_inference.py`
constructs the model in vLLM and lets vLLM own scheduling, KV cache, attention,
and generation kernels.

Install vLLM in a CUDA-enabled environment:

```bash
python3 -m pip install -r requirements-vllm.txt
```

Run a small vLLM-supported model with online FP8 quantization:

```bash
python3 run_vllm_fp8_inference.py \
  --model facebook/opt-125m \
  --prompt "Hello, my name is" \
  --max-tokens 16
```

The default uses vLLM's current online FP8 scheme name,
`--quantization fp8_per_tensor`, which uses FP8 E4M3 W8A8 for supported
Linear/MoE weights and activations, and `--kv-cache-dtype fp8_e4m3` for FP8
E4M3 KV cache storage. If you are pinned to an older vLLM release, use
`--quantization fp8`. See the vLLM online quantization and KV cache docs:
https://docs.vllm.ai/en/stable/features/quantization/online/
https://docs.vllm.ai/en/v0.18.1/features/quantization/quantized_kvcache/

Run the same full-GPU FP8 path over 1000 real prompts from Hugging Face:

```bash
python3 run_vllm_fp8_inference.py \
  --model facebook/opt-125m \
  --dataset HuggingFaceH4/ultrachat_200k \
  --dataset-split train_sft \
  --dataset-count 1000 \
  --max-tokens 16 \
  --output-jsonl results/vllm_fp8_outputs.jsonl
```

vLLM online quantization intentionally follows vLLM's supported-kernel contract.
Non-linear operations and any unsupported modules remain in vLLM's normal GPU
execution path; they are not CPU FP8 emulation.

## Controlled FP8 Language-Model Logit Comparison

`compare_fp8_lm_logits.py` loads a real pretrained GPT-2-family causal language
model from Hugging Face, quantizes every model parameter and every intermediate
activation to E4M3 FP8 bytes, then runs the same forward pass twice:

- reference: each matmul uses the real cuBLASLt E4M3 FP8 GPU GEMM helper with
  FP32 output; tiny shapes are zero-padded to Tensor Core-compatible multiples
  of 16 and sliced back afterward
- integer replacement: each matmul uses the baseline shared-scale integer dot
  product over the same FP8 bytes

All non-matmul operations are shared by the two runs. The final logits are kept
as FP32 measurement values so the script can report the effect of the matmul
replacement directly. The script also reports Token-DiFR margin scores from
Karvonen et al., "DiFR: Inference Verification Despite Nondeterminism"
(arXiv:2511.20621): claimed tokens are sampled from the integer-logit path with
shared Gumbel-Max noise, and the FP8-reference logits score the clipped
post-Gumbel margin.

This script exists for controlled matmul replacement measurements. It is not the
whole-model GPU inference path; use `run_vllm_fp8_inference.py` when measuring
genuine vLLM FP8 serving behavior.

Install the language-model dependencies:

```bash
python3 -m pip install -r requirements-lm.txt
```

For CPU-only PyTorch wheels, install PyTorch first from the CPU index, then the
remaining dependencies:

```bash
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python3 -m pip install transformers safetensors datasets
```

Run the quick smoke test on a tiny pretrained GPT-2:

```bash
python3 compare_fp8_lm_logits.py \
  --model sshleifer/tiny-gpt2 \
  --prompt "The quick brown fox" \
  --trace-matmuls
```

The default FP8 reference backend is `--fp8-reference-backend gpu`, which builds
and calls the cuBLASLt helper, so it requires the CUDA toolkit, cuBLASLt, and an
NVIDIA GPU with FP8 Tensor Core support. `--fp8-reference-backend emulated`
exists only for debugging byte-level logic and must not be used for FP8
inference measurements.

Token-DiFR sampling parameters default to the paper's non-greedy setting
(`temperature=1.0`, `top_k=50`, `top_p=0.95`) with a configurable clipping
threshold:

```bash
python3 compare_fp8_lm_logits.py \
  --model distilgpt2 \
  --prompt "The quick brown fox" \
  --token-difr-seed 42 \
  --token-difr-max-margin 100
```

Use a larger GPT-2-family model when runtime is acceptable:

```bash
python3 compare_fp8_lm_logits.py --model distilgpt2 --prompt "The quick brown fox"
```

Evaluate aggregate logit error over real prompts from a Hugging Face dataset:

```bash
python3 compare_fp8_lm_logits.py \
  --model sshleifer/tiny-gpt2 \
  --dataset HuggingFaceH4/ultrachat_200k \
  --dataset-split train_sft \
  --dataset-count 1000 \
  --dataset-max-prompt-tokens 32
```

Dataset prompts are grouped by token length and batched without padding, so
padding tokens do not affect the causal attention path. The loader can also use
simple text datasets via `--dataset-field text`.

## Strategy Files

Each strategy is a separate Python file in `strategies/` with an `apply`
function:

```python
from fp8_int.strategy_api import StrategyContext, exact_scale_matmul
from fp8_int.matrix import IntegerizedMatrix

NAME = "my_strategy"
DESCRIPTION = "Short description."

def apply(context: StrategyContext) -> IntegerizedMatrix:
    return exact_scale_matmul(context)
```

`StrategyContext` provides:

- `fmt`: E4M3 FP8 format
- `a`, `b`: sampled FP8 operand matrices
- `default_scale_exp`: finest shared exact input scale for the format
- `sample_index`: zero-based sample number

Strategies may use helpers from `fp8_int.integer` directly when they need custom
integerization or accumulation behavior.

## Notes

For this cuBLASLt demo, `M`, `K`, and `N` must be multiples of 16.
