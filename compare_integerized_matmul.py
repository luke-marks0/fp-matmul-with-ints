#!/usr/bin/env python3
"""Run batch integerized FP8 matmul strategies against real GPU FP8 GEMM."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import tiny_fp_matmul as gpu_launcher
from fp8_int.error import (
    CellError,
    compare_integer_result,
    format_error,
    summarize_errors,
)
from fp8_int.fp8 import FORMATS, default_input_scale_exp
from fp8_int.gpu_backend import GpuBackendConfig, build_gpu_binary, run_gpu_matmul
from fp8_int.matrix import Fp8Matrix, IntegerizedMatrix
from fp8_int.strategy_api import StrategyContext
from fp8_int.strategy_loader import (
    LoadedStrategy,
    discover_strategy_names,
    load_strategies,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_STRATEGIES_DIR = ROOT / "strategies"


def parse_strategy_names(text: str) -> list[str]:
    names = [item.strip() for item in text.split(",") if item.strip()]
    if not names:
        raise argparse.ArgumentTypeError("strategy list must not be empty")
    return names


def validate_integer_result(
    strategy: LoadedStrategy,
    result: IntegerizedMatrix,
    rows: int,
    cols: int,
) -> None:
    if result.rows != rows or result.cols != cols:
        raise ValueError(
            f"strategy {strategy.name} returned {result.rows}x{result.cols}, "
            f"expected {rows}x{cols}"
        )


def print_results_table(
    strategy_errors: dict[str, list[CellError]],
    *,
    samples: int,
) -> None:
    rows = []
    for name, errors in strategy_errors.items():
        stats = summarize_errors(errors)
        rows.append((stats.rms_error, name, stats))
    rows.sort(key=lambda item: item[0])

    print("results:")
    print(
        "strategy             samples elements   rms_error   max_abs    "
        "mean_abs   max_rel    exact"
    )
    for _, name, stats in rows:
        print(
            f"{name:<20.20} {samples:>7} {stats.elements:>8} "
            f"{format_error(stats.rms_error):>10} "
            f"{format_error(stats.max_abs_error):>9} "
            f"{format_error(stats.mean_abs_error):>9} "
            f"{format_error(stats.max_rel_error):>9} "
            f"{stats.exact}/{stats.finite}"
        )


def format_duration(seconds: float) -> str:
    if seconds == float("inf"):
        return "--:--"
    seconds = max(0, int(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:d}:{sec:02d}"


def print_progress(done: int, total: int, start_time: float) -> None:
    width = 32
    fraction = done / total
    filled = min(width, int(width * fraction))
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.monotonic() - start_time
    rate = done / elapsed if elapsed > 0 and done > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else float("inf")
    sys.stderr.write(
        f"\r[{bar}] {done}/{total} {fraction * 100:5.1f}% "
        f"elapsed {format_duration(elapsed)} eta {format_duration(eta)}"
    )
    if done == total:
        sys.stderr.write("\n")
    sys.stderr.flush()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Apply strategy files to many E4M3 FP8 matmuls and report "
            "integerized-matmul error vs real GPU FP8 GEMM."
        )
    )
    parser.add_argument(
        "--shape",
        type=gpu_launcher.parse_shape,
        default=(16, 16, 16),
        metavar="MxKxN",
        help="matrix shape for A[M,K] x B[K,N]; cuBLASLt FP8 requires multiples of 16 here",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="number of random matmuls to evaluate",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--nonzero",
        action="store_true",
        help="sample only nonzero finite FP8 values",
    )
    parser.add_argument(
        "--strategies-dir",
        type=Path,
        default=DEFAULT_STRATEGIES_DIR,
        help="directory containing strategy .py files",
    )
    parser.add_argument(
        "--strategies",
        type=parse_strategy_names,
        default=None,
        help="comma-separated strategy module names; default is every .py file in --strategies-dir",
    )
    parser.add_argument(
        "--list-strategies",
        action="store_true",
        help="list available strategy module names and exit",
    )
    parser.add_argument(
        "--workspace-mb",
        type=int,
        default=64,
        help="maximum cuBLASLt heuristic workspace in MiB",
    )
    parser.add_argument(
        "--fast-accum",
        action="store_true",
        help="enable cuBLASLt FP8 fast accumulation mode",
    )
    parser.add_argument(
        "--build-dir",
        default=str(gpu_launcher.DEFAULT_BUILD_DIR),
        help="directory for the compiled helper binary",
    )
    parser.add_argument("--rebuild", action="store_true", help="force nvcc rebuild")
    parser.add_argument("--nvcc", help="path to nvcc")
    parser.add_argument(
        "--arch",
        help="CUDA architecture to compile for, for example sm_120; auto-detected by default",
    )
    parser.add_argument(
        "--gpu-log",
        action="store_true",
        help="print the cuBLASLt helper summary for the first sample",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="suppress the sample progress bar",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.list_strategies:
        for name in discover_strategy_names(args.strategies_dir):
            print(name)
        return 0
    if args.samples <= 0:
        parser.error("--samples must be positive")
    if args.workspace_mb < 0:
        parser.error("--workspace-mb must be non-negative")

    m, k, n = args.shape
    if m % 16 != 0 or k % 16 != 0 or n % 16 != 0:
        parser.error("real cuBLASLt FP8 GEMM requires M, K, and N to be multiples of 16")

    strategy_names = args.strategies or discover_strategy_names(args.strategies_dir)
    try:
        strategies = load_strategies(args.strategies_dir, strategy_names)
    except (FileNotFoundError, ImportError, TypeError) as exc:
        parser.error(str(exc))

    fmt = FORMATS["fp8_e4m3"]
    default_scale_exp = default_input_scale_exp(fmt)
    gpu_config = GpuBackendConfig(
        seed=args.seed,
        workspace_mb=args.workspace_mb,
        fast_accum=args.fast_accum,
        build_dir=args.build_dir,
        rebuild=args.rebuild,
        nvcc=args.nvcc,
        arch=args.arch,
    )
    binary = build_gpu_binary(gpu_config)

    rng = random.Random(args.seed)
    strategy_errors: dict[str, list[CellError]] = {
        strategy.name: [] for strategy in strategies
    }
    first_gpu_log: str | None = None
    show_progress = not args.no_progress and args.samples > 1
    progress_start = time.monotonic()
    if show_progress:
        print_progress(0, args.samples, progress_start)

    for sample_index in range(args.samples):
        a = Fp8Matrix.random(fmt, m, k, rng, nonzero=args.nonzero)
        b = Fp8Matrix.random(fmt, k, n, rng, nonzero=args.nonzero)
        gpu_c, gpu_log = run_gpu_matmul(binary, a, b, gpu_config)
        if sample_index == 0:
            first_gpu_log = gpu_log

        context = StrategyContext(
            fmt=fmt,
            a=a,
            b=b,
            default_scale_exp=default_scale_exp,
            sample_index=sample_index,
        )
        for strategy in strategies:
            try:
                int_c = strategy.apply(context)
                validate_integer_result(strategy, int_c, m, n)
            except Exception as exc:
                parser.error(
                    f"strategy {strategy.name} failed on sample {sample_index}: {exc}"
                )
            strategy_errors[strategy.name].extend(
                compare_integer_result(gpu_c, int_c)
            )
        if show_progress:
            print_progress(sample_index + 1, args.samples, progress_start)

    print(
        f"format=fp8_e4m3 shape={m}x{k}x{n} samples={args.samples} "
        f"seed={args.seed} default_input_scale=2^{default_scale_exp}"
    )
    print(
        "gpu reference: same FP8 operands -> cuBLASLt FP8 GEMM -> FP32 output"
    )
    print(
        "strategies: "
        + ", ".join(f"{strategy.name} ({strategy.path.name})" for strategy in strategies)
    )
    if args.gpu_log and first_gpu_log:
        print("gpu backend, first sample:")
        for line in first_gpu_log.rstrip().splitlines():
            print(f"  {line}")
    print_results_table(strategy_errors, samples=args.samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
