# GPU FP8 GEMM and Integerized Strategy Batches

This repo runs real NVIDIA GPU E4M3 FP8 GEMM through cuBLASLt and compares the
FP32 GPU output with integerized matmul strategies over the same FP8 operand
bytes.

## Requirements

- NVIDIA GPU with FP8 Tensor Core support
- CUDA toolkit with `nvcc`
- cuBLASLt

The first run compiles `gpu_fp8_gemm.cu` into `build/gpu_fp8_gemm`, then reuses
that binary until the CUDA source changes.

## Files

- `tiny_fp_matmul.py`: builds and runs the E4M3 cuBLASLt FP8 GEMM demo
- `gpu_fp8_gemm.cu`: CUDA/cuBLASLt helper, including file IO hooks for exact
  FP8 input bytes and FP32 output bytes
- `compare_integerized_matmul.py`: runs many random matmuls and compares
  strategy error metrics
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
