from __future__ import annotations

import argparse
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import tiny_fp_matmul as gpu_launcher

from .matrix import Fp8Matrix


@dataclass(frozen=True)
class GpuBackendConfig:
    seed: int = 0
    workspace_mb: int = 64
    fast_accum: bool = False
    build_dir: str = str(gpu_launcher.DEFAULT_BUILD_DIR)
    rebuild: bool = False
    nvcc: str | None = None
    arch: str | None = None


def build_gpu_binary(config: GpuBackendConfig) -> Path:
    build_args = argparse.Namespace(
        build_dir=config.build_dir,
        rebuild=config.rebuild,
        nvcc=config.nvcc,
        arch=config.arch,
    )
    return gpu_launcher.build_binary(build_args)


def run_gpu_matmul(
    binary: Path,
    a: Fp8Matrix,
    b: Fp8Matrix,
    config: GpuBackendConfig,
) -> tuple[list[float], str]:
    if a.cols != b.rows:
        raise ValueError(f"shape mismatch: {a.rows}x{a.cols} times {b.rows}x{b.cols}")
    if a.fmt.name != "fp8_e4m3" or b.fmt.name != "fp8_e4m3":
        raise ValueError("GPU FP8 matmul is fixed to fp8_e4m3")

    with tempfile.TemporaryDirectory(prefix="fp8-int-compare-") as tmp:
        tmpdir = Path(tmp)
        a_path = tmpdir / "a.bin"
        b_path = tmpdir / "b.bin"
        d_path = tmpdir / "d.bin"
        a_path.write_bytes(a.to_bytes())
        b_path.write_bytes(b.to_bytes())

        cmd = [
            str(binary),
            "--shape",
            f"{a.rows}x{a.cols}x{b.cols}",
            "--a-file",
            str(a_path),
            "--b-file",
            str(b_path),
            "--d-file",
            str(d_path),
            "--seed",
            str(config.seed),
            "--range",
            "1.0",
            "--workspace-mb",
            str(config.workspace_mb),
            "--verify-samples",
            "1",
            "--no-verify",
            "--no-values",
        ]
        if config.fast_accum:
            cmd.append("--fast-accum")

        completed = subprocess.run(cmd, text=True, capture_output=True)
        if completed.returncode != 0:
            if completed.stdout:
                print(completed.stdout, end="")
            if completed.stderr:
                print(completed.stderr, end="")
            raise SystemExit(completed.returncode)

        expected_bytes = a.rows * b.cols * struct.calcsize("<f")
        data = d_path.read_bytes()
        if len(data) != expected_bytes:
            raise RuntimeError(
                f"GPU output file has {len(data)} bytes, expected {expected_bytes}"
            )
        values = [item[0] for item in struct.iter_unpack("<f", data)]
        return values, completed.stdout
