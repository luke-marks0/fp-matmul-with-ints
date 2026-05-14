#!/usr/bin/env python3
"""Build and run a real GPU FP8 GEMM through cuBLASLt.

The old version of this file was a CPU-side tiny-float simulator. This version
uses CUDA FP8 storage types and cuBLASLt so the matrix multiply itself is
executed by the GPU FP8 GEMM path.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CUDA_SOURCE = ROOT / "gpu_fp8_gemm.cu"
DEFAULT_BUILD_DIR = ROOT / "build"


def parse_shape(text: str) -> tuple[int, int, int]:
    cleaned = text.lower().replace(" ", "")
    for sep in ("x", ","):
        parts = cleaned.split(sep)
        if len(parts) == 3:
            try:
                dims = tuple(int(part) for part in parts)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    "shape must be MxKxN, for example 256x256x256"
                ) from exc
            if all(dim > 0 for dim in dims):
                return dims
    raise argparse.ArgumentTypeError(
        "shape must be MxKxN, for example 256x256x256"
    )


def find_nvcc(user_value: str | None) -> str:
    if user_value:
        return user_value
    found = shutil.which("nvcc")
    if found:
        return found
    fallback = Path("/usr/local/cuda/bin/nvcc")
    if fallback.exists():
        return str(fallback)
    raise SystemExit("nvcc was not found; install CUDA or pass --nvcc /path/to/nvcc")


def detect_cuda_arch() -> str:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            text=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "sm_90"

    first_line = result.stdout.strip().splitlines()[0].strip()
    major_minor = first_line.replace(".", "")
    if not major_minor.isdigit():
        return "sm_90"
    return f"sm_{major_minor}"


def binary_is_stale(binary: Path) -> bool:
    if not binary.exists():
        return True
    return CUDA_SOURCE.stat().st_mtime > binary.stat().st_mtime


def build_binary(args: argparse.Namespace) -> Path:
    if not CUDA_SOURCE.exists():
        raise SystemExit(f"missing CUDA source: {CUDA_SOURCE}")

    build_dir = Path(args.build_dir).resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    binary = build_dir / "gpu_fp8_gemm"

    if not args.rebuild and not binary_is_stale(binary):
        return binary

    nvcc = find_nvcc(args.nvcc)
    arch = args.arch or detect_cuda_arch()
    cmd = [
        nvcc,
        "-std=c++17",
        "-O3",
        f"-arch={arch}",
        str(CUDA_SOURCE),
        "-lcublasLt",
        "-lcublas",
        "-o",
        str(binary),
    ]

    print("building GPU FP8 GEMM binary:")
    print("  " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    return binary


def run_binary(binary: Path, args: argparse.Namespace) -> int:
    m, k, n = args.shape
    cmd = [
        str(binary),
        "--shape",
        f"{m}x{k}x{n}",
        "--seed",
        str(args.seed),
        "--range",
        str(args.value_range),
        "--workspace-mb",
        str(args.workspace_mb),
        "--verify-samples",
        str(args.verify_samples),
    ]
    if args.no_values:
        cmd.append("--no-values")
    if args.verify:
        cmd.append("--verify")
    else:
        cmd.append("--no-verify")
    if args.fast_accum:
        cmd.append("--fast-accum")
    return subprocess.run(cmd).returncode


def run_self_test(args: argparse.Namespace) -> int:
    binary = build_binary(args)
    tests = ["64x64x64"]
    for shape in tests:
        cmd = [
            str(binary),
            "--shape",
            shape,
            "--seed",
            "0",
            "--range",
            "1.0",
            "--verify",
            "--no-values",
        ]
        print("self-test:", " ".join(cmd))
        completed = subprocess.run(cmd)
        if completed.returncode != 0:
            return completed.returncode
    print("self-test passed")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a real GPU FP8 GEMM with cuBLASLt Tensor Core kernels."
    )
    parser.add_argument(
        "--shape",
        type=parse_shape,
        default=(256, 256, 256),
        metavar="MxKxN",
        help="GEMM shape for A[M,K] x B[K,N]",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--range",
        dest="value_range",
        type=float,
        default=1.0,
        help="host input values are sampled uniformly from [-range, range]",
    )
    parser.add_argument(
        "--workspace-mb",
        type=int,
        default=64,
        help="maximum cuBLASLt heuristic workspace in MiB",
    )
    parser.add_argument(
        "--verify",
        dest="verify",
        action="store_true",
        default=True,
        help="compare the GPU output against a CPU FP8-decode/FP32 reference",
    )
    parser.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="skip CPU reference comparison",
    )
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=4096,
        help="number of output elements to check when full verification is too large",
    )
    parser.add_argument(
        "--fast-accum",
        action="store_true",
        help="enable cuBLASLt FP8 fast accumulation mode",
    )
    parser.add_argument(
        "--no-values",
        action="store_true",
        help="do not print sample FP8 input bytes and FP32 output values",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="build and run a small E4M3 GPU FP8 GEMM check",
    )
    parser.add_argument(
        "--build-dir",
        default=str(DEFAULT_BUILD_DIR),
        help="directory for the compiled helper binary",
    )
    parser.add_argument("--rebuild", action="store_true", help="force nvcc rebuild")
    parser.add_argument("--nvcc", help="path to nvcc")
    parser.add_argument(
        "--arch",
        help="CUDA architecture to compile for, for example sm_120; auto-detected by default",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.value_range <= 0:
        parser.error("--range must be positive")
    if args.workspace_mb < 0:
        parser.error("--workspace-mb must be non-negative")
    if args.verify_samples <= 0:
        parser.error("--verify-samples must be positive")
    try:
        if args.self_test:
            return run_self_test(args)
        binary = build_binary(args)
        return run_binary(binary, args)
    except subprocess.CalledProcessError as exc:
        return exc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
