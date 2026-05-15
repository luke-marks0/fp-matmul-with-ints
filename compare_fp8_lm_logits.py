#!/usr/bin/env python3
"""Compare logits from a fully E4M3-quantized GPT-2-style language model.

The model parameters and intermediate activations are represented as FP8 E4M3
bytes. The forward pass has one switch point: matmul dispatch. In the reference
run, matmuls use real cuBLASLt FP8 GEMM by default. In the integer run, the
same FP8 bytes are converted to the baseline exact shared-scale integers and
multiplied with an integer dot product.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass

from fp8_int.fp8 import FORMATS, default_input_scale_exp
from fp8_int.gpu_backend import GpuBackendConfig, build_gpu_binary, run_gpu_matmul
from fp8_int.integer import code_to_scaled_integer
from fp8_int.matrix import Fp8Matrix


INSTALL_HINT = """missing dependency: {name}

Install the language-model dependencies, for example:
  python3 -m pip install torch transformers safetensors datasets

For CPU-only PyTorch wheels:
  python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch
  python3 -m pip install transformers safetensors datasets
"""


try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover - exercised only without deps
    raise SystemExit(INSTALL_HINT.format(name=exc.name)) from exc

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:  # pragma: no cover - exercised only without deps
    raise SystemExit(INSTALL_HINT.format(name=exc.name)) from exc

import tiny_fp_matmul as gpu_launcher


FP8_FORMAT = FORMATS["fp8_e4m3"]
FP8_INPUT_SCALE_EXP = default_input_scale_exp(FP8_FORMAT)
FP8_PRODUCT_SCALE_EXP = FP8_INPUT_SCALE_EXP * 2


@dataclass(frozen=True)
class QuantizedLayerNorm:
    weight: torch.Tensor
    bias: torch.Tensor
    eps: float


@dataclass(frozen=True)
class QuantizedLinear:
    weight: torch.Tensor
    bias: torch.Tensor | None


@dataclass(frozen=True)
class QuantizedBlock:
    ln_1: QuantizedLayerNorm
    attn_qkv: QuantizedLinear
    attn_proj: QuantizedLinear
    ln_2: QuantizedLayerNorm
    mlp_fc: QuantizedLinear
    mlp_proj: QuantizedLinear


@dataclass(frozen=True)
class LogitStats:
    elements: int
    max_abs: float
    mean_abs: float
    rms: float
    max_rel: float
    mean_rel: float


@dataclass(frozen=True)
class TokenDifrStats:
    tokens: int
    exact: int
    claimed_filtered: int
    clipped: int
    mean_margin: float
    max_margin: float
    exact_rate: float


class LogitErrorAccumulator:
    def __init__(self) -> None:
        self.elements = 0
        self.sum_abs = 0.0
        self.sum_sq = 0.0
        self.max_abs = 0.0
        self.sum_rel = 0.0
        self.max_rel = 0.0

    def update(self, reference: torch.Tensor, candidate: torch.Tensor) -> None:
        diff = candidate - reference
        abs_diff = diff.abs()
        rel = abs_diff / reference.abs().clamp_min(1.0)
        self.elements += reference.numel()
        self.sum_abs += float(abs_diff.sum())
        self.sum_sq += float((diff * diff).sum())
        self.max_abs = max(self.max_abs, float(abs_diff.max()))
        self.sum_rel += float(rel.sum())
        self.max_rel = max(self.max_rel, float(rel.max()))

    def to_stats(self) -> LogitStats:
        if self.elements == 0:
            return LogitStats(0, math.nan, math.nan, math.nan, math.nan, math.nan)
        return LogitStats(
            elements=self.elements,
            max_abs=self.max_abs,
            mean_abs=self.sum_abs / self.elements,
            rms=math.sqrt(self.sum_sq / self.elements),
            max_rel=self.max_rel,
            mean_rel=self.sum_rel / self.elements,
        )


class TokenDifrAccumulator:
    def __init__(self) -> None:
        self.tokens = 0
        self.exact = 0
        self.claimed_filtered = 0
        self.clipped = 0
        self.sum_margin = 0.0
        self.max_margin = 0.0

    def update(self, stats: TokenDifrStats) -> None:
        self.tokens += stats.tokens
        self.exact += stats.exact
        self.claimed_filtered += stats.claimed_filtered
        self.clipped += stats.clipped
        self.sum_margin += stats.mean_margin * stats.tokens
        self.max_margin = max(self.max_margin, stats.max_margin)

    def to_stats(self) -> TokenDifrStats:
        if self.tokens == 0:
            return TokenDifrStats(0, 0, 0, 0, math.nan, math.nan, math.nan)
        return TokenDifrStats(
            tokens=self.tokens,
            exact=self.exact,
            claimed_filtered=self.claimed_filtered,
            clipped=self.clipped,
            mean_margin=self.sum_margin / self.tokens,
            max_margin=self.max_margin,
            exact_rate=self.exact / self.tokens,
        )


def round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def iter_batch_indices(shape: torch.Size | tuple[int, ...]):
    if not shape:
        yield ()
        return
    yield from itertools.product(*(range(dim) for dim in shape))


class E4M3Quantizer:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        decoded: list[float] = []
        integerized: list[int] = []
        finite_values: list[float] = []
        finite_codes: list[int] = []
        for code in range(256):
            value = FP8_FORMAT.decode(code)
            if value.kind == "finite":
                as_float = value.to_float()
                integer = code_to_scaled_integer(
                    FP8_FORMAT, code, FP8_INPUT_SCALE_EXP
                )
                finite_values.append(as_float)
                finite_codes.append(code)
            else:
                as_float = math.nan
                integer = 0
            decoded.append(as_float)
            integerized.append(integer)

        self.decode_lut = torch.tensor(decoded, dtype=torch.float32, device=device)
        self.integer_lut = torch.tensor(
            integerized, dtype=torch.int64, device=device
        )
        self.codebook_values = torch.tensor(
            finite_values, dtype=torch.float32, device=device
        )
        self.codebook_codes = torch.tensor(
            finite_codes, dtype=torch.uint8, device=device
        )
        self.max_finite = max(abs(value) for value in finite_values)
        self.native_float8 = getattr(torch, "float8_e4m3fn", None)

    def quantize(self, values: torch.Tensor) -> torch.Tensor:
        values = values.to(device=self.device, dtype=torch.float32)
        values = torch.nan_to_num(
            values, nan=0.0, posinf=self.max_finite, neginf=-self.max_finite
        )
        values = values.clamp(-self.max_finite, self.max_finite)

        if self.native_float8 is not None:
            try:
                return values.to(self.native_float8).view(torch.uint8).clone()
            except RuntimeError:
                pass

        return self._quantize_with_codebook(values)

    def _quantize_with_codebook(self, values: torch.Tensor) -> torch.Tensor:
        flat = values.reshape(-1)
        output = torch.empty(flat.numel(), dtype=torch.uint8, device=self.device)
        chunk_size = max(1, 1_000_000 // self.codebook_values.numel())
        for start in range(0, flat.numel(), chunk_size):
            end = min(start + chunk_size, flat.numel())
            distances = (flat[start:end, None] - self.codebook_values[None, :]).abs()
            indices = distances.argmin(dim=1)
            output[start:end] = self.codebook_codes[indices]
        return output.reshape(values.shape)

    def dequantize(self, codes: torch.Tensor) -> torch.Tensor:
        return self.decode_lut[codes.to(device=self.device, dtype=torch.long)]

    def integerize(self, codes: torch.Tensor) -> torch.Tensor:
        return self.integer_lut[codes.to(device=self.device, dtype=torch.long)]


class Fp8Matmul:
    def __init__(
        self,
        quantizer: E4M3Quantizer,
        mode: str,
        *,
        fp8_backend: str = "gpu",
        gpu_binary: object | None = None,
        gpu_config: GpuBackendConfig | None = None,
    ) -> None:
        if mode not in {"fp8", "int"}:
            raise ValueError(f"unknown matmul mode: {mode}")
        if fp8_backend not in {"gpu", "emulated"}:
            raise ValueError(f"unknown FP8 backend: {fp8_backend}")
        if mode == "fp8" and fp8_backend == "gpu":
            if gpu_binary is None or gpu_config is None:
                raise ValueError("GPU FP8 backend requires a built cuBLASLt helper")
        self.quantizer = quantizer
        self.mode = mode
        self.fp8_backend = fp8_backend
        self.gpu_binary = gpu_binary
        self.gpu_config = gpu_config
        self.calls = 0
        self.shapes: Counter[tuple[tuple[int, ...], tuple[int, ...]]] = Counter()
        self.output_scale = math.ldexp(1.0, FP8_PRODUCT_SCALE_EXP)

    def __call__(self, a_codes: torch.Tensor, b_codes: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.shapes[(tuple(a_codes.shape), tuple(b_codes.shape))] += 1
        if self.mode == "fp8":
            if self.fp8_backend == "gpu":
                return self._gpu_fp8_matmul(a_codes, b_codes)
            return torch.matmul(
                self.quantizer.dequantize(a_codes),
                self.quantizer.dequantize(b_codes),
            )

        a_int = self.quantizer.integerize(a_codes)
        b_int = self.quantizer.integerize(b_codes)
        accum = torch.matmul(a_int, b_int)
        return (accum.to(torch.float64) * self.output_scale).to(torch.float32)

    def _gpu_fp8_matmul(
        self,
        a_codes: torch.Tensor,
        b_codes: torch.Tensor,
    ) -> torch.Tensor:
        if a_codes.dim() < 2 or b_codes.dim() < 2:
            raise ValueError("GPU FP8 matmul requires tensors with rank >= 2")
        if a_codes.shape[-1] != b_codes.shape[-2]:
            raise ValueError(
                f"shape mismatch: {tuple(a_codes.shape)} @ {tuple(b_codes.shape)}"
            )
        if self.gpu_binary is None or self.gpu_config is None:
            raise ValueError("GPU FP8 backend was not initialized")

        batch_shape = torch.broadcast_shapes(a_codes.shape[:-2], b_codes.shape[:-2])
        m, k = a_codes.shape[-2:]
        n = b_codes.shape[-1]
        a_expanded = a_codes.expand(batch_shape + (m, k)).detach().cpu()
        b_expanded = b_codes.expand(batch_shape + (k, n)).detach().cpu()
        outputs: list[torch.Tensor] = []
        for batch_index in iter_batch_indices(batch_shape):
            a_matrix = a_expanded[batch_index] if batch_index else a_expanded
            b_matrix = b_expanded[batch_index] if batch_index else b_expanded
            outputs.append(self._gpu_fp8_matmul_2d(a_matrix, b_matrix))

        if batch_shape:
            return torch.stack(outputs).reshape(batch_shape + (m, n))
        return outputs[0]

    def _gpu_fp8_matmul_2d(
        self,
        a_codes: torch.Tensor,
        b_codes: torch.Tensor,
    ) -> torch.Tensor:
        m, k = a_codes.shape
        _, n = b_codes.shape
        m_pad = round_up(m, 16)
        k_pad = round_up(k, 16)
        n_pad = round_up(n, 16)

        a_padded = torch.zeros((m_pad, k_pad), dtype=torch.uint8)
        b_padded = torch.zeros((k_pad, n_pad), dtype=torch.uint8)
        a_padded[:m, :k] = a_codes.to(dtype=torch.uint8)
        b_padded[:k, :n] = b_codes.to(dtype=torch.uint8)

        fp8_a = Fp8Matrix(
            FP8_FORMAT,
            m_pad,
            k_pad,
            [int(value) for value in a_padded.reshape(-1).tolist()],
        )
        fp8_b = Fp8Matrix(
            FP8_FORMAT,
            k_pad,
            n_pad,
            [int(value) for value in b_padded.reshape(-1).tolist()],
        )
        values, _ = run_gpu_matmul(
            self.gpu_binary,
            fp8_a,
            fp8_b,
            self.gpu_config,
        )
        padded_output = torch.tensor(
            values,
            dtype=torch.float32,
            device=self.quantizer.device,
        ).reshape(m_pad, n_pad)
        return padded_output[:m, :n]


class QuantizedGpt2:
    def __init__(
        self,
        model: torch.nn.Module,
        quantizer: E4M3Quantizer,
    ) -> None:
        if getattr(model.config, "model_type", None) != "gpt2":
            raise ValueError(
                "compare_fp8_lm_logits.py currently supports GPT-2-family "
                f"models only, got model_type={model.config.model_type!r}"
            )
        self.quantizer = quantizer
        self.config = model.config
        self.hidden_size = model.config.n_embd
        self.num_heads = model.config.n_head
        self.head_dim = self.hidden_size // self.num_heads
        if self.head_dim * self.num_heads != self.hidden_size:
            raise ValueError("n_embd must be divisible by n_head")

        transformer = model.transformer
        self.wte = self._quantize_param(transformer.wte.weight)
        self.wpe = self._quantize_param(transformer.wpe.weight)
        self.blocks = [
            QuantizedBlock(
                ln_1=self._layer_norm(block.ln_1),
                attn_qkv=self._linear(block.attn.c_attn),
                attn_proj=self._linear(block.attn.c_proj),
                ln_2=self._layer_norm(block.ln_2),
                mlp_fc=self._linear(block.mlp.c_fc),
                mlp_proj=self._linear(block.mlp.c_proj),
            )
            for block in transformer.h
        ]
        self.ln_f = self._layer_norm(transformer.ln_f)
        self.lm_head = QuantizedLinear(
            weight=self._quantize_param(model.lm_head.weight.T.contiguous()),
            bias=None,
        )

    def _quantize_param(self, param: torch.Tensor) -> torch.Tensor:
        return self.quantizer.quantize(param.detach())

    def _layer_norm(self, module: torch.nn.LayerNorm) -> QuantizedLayerNorm:
        return QuantizedLayerNorm(
            weight=self._quantize_param(module.weight),
            bias=self._quantize_param(module.bias),
            eps=module.eps,
        )

    def _linear(self, module: torch.nn.Module) -> QuantizedLinear:
        bias = module.bias
        return QuantizedLinear(
            weight=self._quantize_param(module.weight),
            bias=self._quantize_param(bias) if bias is not None else None,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        matmul_mode: str,
        fp8_backend: str = "gpu",
        gpu_binary: object | None = None,
        gpu_config: GpuBackendConfig | None = None,
    ) -> tuple[torch.Tensor, Fp8Matmul]:
        matmul = Fp8Matmul(
            self.quantizer,
            matmul_mode,
            fp8_backend=fp8_backend,
            gpu_binary=gpu_binary,
            gpu_config=gpu_config,
        )
        batch, seq_len = input_ids.shape
        if seq_len > self.wpe.shape[0]:
            raise ValueError(
                f"sequence length {seq_len} exceeds position table {self.wpe.shape[0]}"
            )

        position_ids = torch.arange(
            seq_len, dtype=torch.long, device=input_ids.device
        ).unsqueeze(0)
        token_embeddings = self.wte[input_ids]
        position_embeddings = self.wpe[position_ids].expand(batch, -1, -1)
        hidden = self.quantizer.quantize(
            self.quantizer.dequantize(token_embeddings)
            + self.quantizer.dequantize(position_embeddings)
        )

        for block in self.blocks:
            residual = hidden
            hidden = self._layer_norm_forward(hidden, block.ln_1)
            qkv = self._linear_forward(hidden, block.attn_qkv, matmul)
            query, key, value = qkv.split(self.hidden_size, dim=-1)
            query = self._split_heads(query, batch, seq_len)
            key = self._split_heads(key, batch, seq_len)
            value = self._split_heads(value, batch, seq_len)

            scores = self.quantizer.dequantize(
                self.quantizer.quantize(matmul(query, key.transpose(-1, -2)))
            )
            if getattr(self.config, "scale_attn_weights", True):
                scores = self.quantizer.dequantize(
                    self.quantizer.quantize(scores / math.sqrt(self.head_dim))
                )
            causal_mask = torch.ones(
                seq_len, seq_len, dtype=torch.bool, device=input_ids.device
            ).tril()
            scores = scores.masked_fill(
                ~causal_mask.view(1, 1, seq_len, seq_len), -1e4
            )
            probs = self.quantizer.quantize(torch.softmax(scores, dim=-1))
            context = self.quantizer.quantize(matmul(probs, value))
            context = self._merge_heads(context, batch, seq_len)
            attn_output = self._linear_forward(context, block.attn_proj, matmul)
            hidden = self.quantizer.quantize(
                self.quantizer.dequantize(residual)
                + self.quantizer.dequantize(attn_output)
            )

            residual = hidden
            hidden = self._layer_norm_forward(hidden, block.ln_2)
            hidden = self._linear_forward(hidden, block.mlp_fc, matmul)
            hidden = self.quantizer.quantize(
                self._activation(self.quantizer.dequantize(hidden))
            )
            hidden = self._linear_forward(hidden, block.mlp_proj, matmul)
            hidden = self.quantizer.quantize(
                self.quantizer.dequantize(residual)
                + self.quantizer.dequantize(hidden)
            )

        hidden = self._layer_norm_forward(hidden, self.ln_f)
        logits = self._linear_forward(
            hidden, self.lm_head, matmul, quantize_output=False
        )
        return logits, matmul

    def _layer_norm_forward(
        self,
        input_codes: torch.Tensor,
        layer_norm: QuantizedLayerNorm,
    ) -> torch.Tensor:
        output = F.layer_norm(
            self.quantizer.dequantize(input_codes),
            (input_codes.shape[-1],),
            weight=self.quantizer.dequantize(layer_norm.weight),
            bias=self.quantizer.dequantize(layer_norm.bias),
            eps=layer_norm.eps,
        )
        return self.quantizer.quantize(output)

    def _linear_forward(
        self,
        input_codes: torch.Tensor,
        linear: QuantizedLinear,
        matmul: Fp8Matmul,
        *,
        quantize_output: bool = True,
    ) -> torch.Tensor:
        output = matmul(input_codes, linear.weight)
        if linear.bias is not None:
            output = output + self.quantizer.dequantize(linear.bias)
        if quantize_output:
            return self.quantizer.quantize(output)
        return output

    def _activation(self, values: torch.Tensor) -> torch.Tensor:
        name = getattr(self.config, "activation_function", "gelu_new")
        if name in {"gelu_new", "gelu_fast"}:
            return 0.5 * values * (
                1.0
                + torch.tanh(
                    math.sqrt(2.0 / math.pi) * (values + 0.044715 * values.pow(3))
                )
            )
        if name == "gelu":
            return F.gelu(values)
        if name == "relu":
            return F.relu(values)
        raise ValueError(f"unsupported GPT-2 activation: {name}")

    def _split_heads(
        self,
        values: torch.Tensor,
        batch: int,
        seq_len: int,
    ) -> torch.Tensor:
        return (
            values.view(batch, seq_len, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

    def _merge_heads(
        self,
        values: torch.Tensor,
        batch: int,
        seq_len: int,
    ) -> torch.Tensor:
        return (
            values.permute(0, 2, 1, 3)
            .contiguous()
            .view(batch, seq_len, self.hidden_size)
        )


def compute_stats(reference: torch.Tensor, candidate: torch.Tensor) -> LogitStats:
    diff = candidate - reference
    abs_diff = diff.abs()
    rel = abs_diff / reference.abs().clamp_min(1.0)
    return LogitStats(
        elements=reference.numel(),
        max_abs=float(abs_diff.max()),
        mean_abs=float(abs_diff.mean()),
        rms=float(torch.sqrt((diff * diff).mean())),
        max_rel=float(rel.max()),
        mean_rel=float(rel.mean()),
    )


def sample_repeated_exponentials(
    batch: int,
    rows: int,
    cols: int,
    *,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Match the official verifier's per-request RNG order.

    The official DiFR verifier resets the same seed for each sequence and then
    draws one Exponential(1) row per generated token. Dataset mode batches
    independent sequences, so every sequence in the batch receives the same
    per-position random stream.
    """

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    exponentials = []
    for _ in range(rows):
        row = torch.empty(cols, dtype=torch.float32, device=device)
        row.exponential_(generator=generator)
        exponentials.append(row)
    random_exponentials = torch.stack(exponentials, dim=0).unsqueeze(0)
    return random_exponentials.expand(batch, -1, -1)


def apply_vllm_top_k_top_p(
    logits: torch.Tensor,
    *,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    if logits.dim() != 2:
        raise ValueError(f"expected 2D logits, got {tuple(logits.shape)}")

    filtered = logits.float().clone()
    if top_k <= 0 and top_p >= 1.0:
        return filtered

    sorted_logits, sorted_indices = filtered.sort(dim=-1, descending=False)

    if top_k > 0:
        k = min(top_k, sorted_logits.shape[-1])
        threshold = sorted_logits.gather(
            1,
            torch.full(
                (sorted_logits.shape[0], 1),
                sorted_logits.shape[-1] - k,
                device=sorted_logits.device,
                dtype=torch.long,
            ),
        )
        sorted_logits = sorted_logits.masked_fill(
            sorted_logits < threshold, -float("inf")
        )

    if top_p < 1.0:
        sorted_probs = sorted_logits.softmax(dim=-1)
        cumulative_probs = sorted_probs.cumsum(dim=-1)
        remove = cumulative_probs <= 1 - top_p
        remove[:, -1] = False
        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))

    return filtered.scatter(dim=-1, index=sorted_indices, src=sorted_logits)


def official_sampling_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    if temperature > 0.0:
        scaled = logits.float() / max(temperature, 1e-8)
    else:
        idx = torch.argmax(logits, dim=-1)
        scaled = torch.full_like(logits.float(), -float("inf"))
        scaled.scatter_(
            dim=-1,
            index=idx.unsqueeze(-1),
            src=logits.float().gather(1, idx.unsqueeze(-1)),
        )
    return apply_vllm_top_k_top_p(scaled, top_k=top_k, top_p=top_p)


def official_filter_mask(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    filtered = logits.float()
    if temperature > 0.0:
        filtered = filtered / max(temperature, 1e-8)
    filtered = apply_vllm_top_k_top_p(filtered, top_k=top_k, top_p=top_p)
    return ~torch.isfinite(filtered)


def sample_claimed_tokens(
    logits: torch.Tensor,
    random_exponentials: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    sampling_logits = official_sampling_logits(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    probs = torch.softmax(sampling_logits, dim=-1, dtype=torch.float32)
    return (probs / random_exponentials).argmax(dim=-1)


def compute_token_difr(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    seed: int,
    temperature: float,
    top_k: int,
    top_p: float,
    max_margin: float,
) -> TokenDifrStats:
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError(
            "Token-DiFR requires matching logit shapes, got "
            f"{tuple(reference_logits.shape)} and {tuple(candidate_logits.shape)}"
        )

    vocab = reference_logits.shape[-1]
    if reference_logits.dim() == 3:
        batch, rows = reference_logits.shape[:2]
        reference = reference_logits.float()
        candidate = candidate_logits.float()
    else:
        batch = 1
        rows = reference_logits.numel() // vocab
        reference = reference_logits.reshape(batch, rows, vocab).float()
        candidate = candidate_logits.reshape(batch, rows, vocab).float()

    random_exponentials = sample_repeated_exponentials(
        batch,
        rows,
        vocab,
        seed=seed,
        device=reference_logits.device,
    )
    reference_flat = reference.reshape(-1, vocab)
    candidate_flat = candidate.reshape(-1, vocab)
    exponentials_flat = random_exponentials.reshape(-1, vocab)
    claimed_token = sample_claimed_tokens(
        candidate_flat,
        exponentials_flat,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )

    reference_mask = official_filter_mask(
        reference_flat, temperature=temperature, top_k=top_k, top_p=top_p
    )
    random_gumbels = -torch.log(
        exponentials_flat.clamp_min(torch.finfo(torch.float32).tiny)
    )
    reference_scores = reference_flat + temperature * random_gumbels
    reference_scores = reference_scores.masked_fill(reference_mask, -float("inf"))
    verifier_token = reference_scores.argmax(dim=-1)
    row_idx = torch.arange(batch * rows, device=reference_logits.device)

    verifier_value = reference_scores[row_idx, verifier_token]
    claimed_value = reference_scores[row_idx, claimed_token]
    claimed_filtered = reference_mask[row_idx, claimed_token]
    raw_margin = verifier_value - claimed_value
    raw_margin = raw_margin.masked_fill(claimed_filtered, float("inf"))
    clipped_margin = torch.clamp(raw_margin, max=max_margin)
    clipped_margin = torch.nan_to_num(
        clipped_margin, nan=max_margin, posinf=max_margin, neginf=0.0
    )

    exact = int((verifier_token == claimed_token).sum())
    clipped = int((raw_margin > max_margin).sum())
    return TokenDifrStats(
        tokens=batch * rows,
        exact=exact,
        claimed_filtered=int(claimed_filtered.sum()),
        clipped=clipped,
        mean_margin=float(clipped_margin.mean()),
        max_margin=float(clipped_margin.max()),
        exact_rate=exact / (batch * rows) if rows else math.nan,
    )


def format_float(value: float) -> str:
    return f"{value:.8g}"


def print_stats(label: str, stats: LogitStats) -> None:
    print(
        f"{label}: elements={stats.elements} "
        f"max_abs={format_float(stats.max_abs)} "
        f"mean_abs={format_float(stats.mean_abs)} "
        f"rms={format_float(stats.rms)} "
        f"max_rel={format_float(stats.max_rel)} "
        f"mean_rel={format_float(stats.mean_rel)}"
    )


def print_token_difr_stats(label: str, stats: TokenDifrStats) -> None:
    print(
        f"{label}: tokens={stats.tokens} "
        f"mean_margin={format_float(stats.mean_margin)} "
        f"max_margin={format_float(stats.max_margin)} "
        f"exact={stats.exact}/{stats.tokens} "
        f"exact_rate={format_float(stats.exact_rate)} "
        f"claimed_filtered={stats.claimed_filtered} "
        f"clipped={stats.clipped}"
    )


def format_token(tokenizer: AutoTokenizer, token_id: int) -> str:
    text = tokenizer.decode([token_id])
    return repr(text)


def print_topk(
    tokenizer: AutoTokenizer,
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    top_k: int,
) -> None:
    ref_last = reference[0, -1]
    int_last = candidate[0, -1]
    ref_top = torch.topk(ref_last, k=top_k)
    int_top = torch.topk(int_last, k=top_k)
    ref_argmax = int(ref_top.indices[0])
    int_argmax = int(int_top.indices[0])

    logp_ref = torch.log_softmax(ref_last, dim=-1)
    logp_int = torch.log_softmax(int_last, dim=-1)
    p_ref = logp_ref.exp()
    kl = max(0.0, float((p_ref * (logp_ref - logp_int)).sum()))

    print(
        "last-token top1: "
        f"fp8={ref_argmax} {format_token(tokenizer, ref_argmax)} "
        f"int={int_argmax} {format_token(tokenizer, int_argmax)} "
        f"same={ref_argmax == int_argmax}"
    )
    print(f"last-token KL(fp8 || int)={format_float(kl)}")
    print("fp8-reference top logits:")
    print("rank token_id token                 fp8_logit   int_logit   diff")
    for rank, token_id_tensor in enumerate(ref_top.indices, start=1):
        token_id = int(token_id_tensor)
        ref_value = float(ref_last[token_id])
        int_value = float(int_last[token_id])
        print(
            f"{rank:>4} {token_id:>8} "
            f"{format_token(tokenizer, token_id):<20.20} "
            f"{format_float(ref_value):>10} "
            f"{format_float(int_value):>10} "
            f"{format_float(int_value - ref_value):>10}"
        )
    ref_top_ids = {int(item) for item in ref_top.indices}
    only_int = [
        int(item) for item in int_top.indices if int(item) not in ref_top_ids
    ]
    if only_int:
        print(
            "integer-only top-k token ids: "
            + ", ".join(str(token_id) for token_id in only_int)
        )


def print_matmul_summary(label: str, matmul: Fp8Matmul) -> None:
    print(f"{label} matmuls: calls={matmul.calls}")
    for (a_shape, b_shape), count in matmul.shapes.most_common():
        print(f"  {count:>3}x {a_shape} @ {b_shape}")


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


def load_dataset_prompt_ids(
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> list[list[int]]:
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

    prompt_ids: list[list[int]] = []
    scanned = 0
    start_time = time.monotonic()
    for example in dataset:
        scanned += 1
        text = extract_prompt_from_example(example, field=args.dataset_field)
        if not text or len(text) < args.dataset_min_prompt_chars:
            continue
        ids = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=args.dataset_max_prompt_tokens,
        )
        if not ids:
            continue
        prompt_ids.append(ids)
        if len(prompt_ids) % max(1, args.dataset_progress_every) == 0:
            elapsed = max(time.monotonic() - start_time, 1e-9)
            sys.stderr.write(
                f"\rloaded prompts {len(prompt_ids)}/{args.dataset_count} "
                f"(scanned {scanned}, {len(prompt_ids) / elapsed:.2f}/s)"
            )
            sys.stderr.flush()
        if len(prompt_ids) >= args.dataset_count:
            break

    if args.dataset_count > 0:
        sys.stderr.write("\n")
        sys.stderr.flush()
    if len(prompt_ids) < args.dataset_count:
        raise RuntimeError(
            f"dataset yielded only {len(prompt_ids)} usable prompts after "
            f"scanning {scanned} rows; requested {args.dataset_count}"
        )
    return prompt_ids


def iter_length_grouped_batches(
    prompt_ids: list[list[int]],
    *,
    batch_size: int,
) -> list[list[list[int]]]:
    groups: dict[int, list[list[int]]] = defaultdict(list)
    for ids in prompt_ids:
        groups[len(ids)].append(ids)

    batches: list[list[list[int]]] = []
    for length in sorted(groups):
        group = groups[length]
        for start in range(0, len(group), batch_size):
            batches.append(group[start : start + batch_size])
    return batches


def print_progress(
    done: int,
    total: int,
    *,
    start_time: float,
    label: str,
) -> None:
    elapsed = max(time.monotonic() - start_time, 1e-9)
    rate = done / elapsed
    sys.stderr.write(f"\r{label} {done}/{total} ({rate:.2f}/s)")
    if done >= total:
        sys.stderr.write("\n")
    sys.stderr.flush()


def run_logits(
    quantized_model: QuantizedGpt2,
    input_ids: torch.Tensor,
    *,
    fp8_backend: str,
    gpu_binary: object | None,
    gpu_config: GpuBackendConfig | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_logits, _ = quantized_model.forward(
        input_ids,
        matmul_mode="fp8",
        fp8_backend=fp8_backend,
        gpu_binary=gpu_binary,
        gpu_config=gpu_config,
    )
    int_logits, _ = quantized_model.forward(input_ids, matmul_mode="int")
    return fp8_logits, int_logits


def run_dataset_comparison(
    args: argparse.Namespace,
    tokenizer: AutoTokenizer,
    quantized_model: QuantizedGpt2,
    device: torch.device,
    gpu_binary: object | None,
    gpu_config: GpuBackendConfig | None,
) -> None:
    prompt_ids = load_dataset_prompt_ids(tokenizer, args)
    batches = iter_length_grouped_batches(prompt_ids, batch_size=args.dataset_batch_size)

    all_logits = LogitErrorAccumulator()
    last_logits = LogitErrorAccumulator()
    all_difr = TokenDifrAccumulator()
    last_difr = TokenDifrAccumulator()

    processed_prompts = 0
    processed_tokens = 0
    start_time = time.monotonic()
    next_progress = args.dataset_progress_every
    for batch_index, batch_ids in enumerate(batches):
        input_ids = torch.tensor(batch_ids, dtype=torch.long, device=device)
        fp8_logits, int_logits = run_logits(
            quantized_model,
            input_ids,
            fp8_backend=args.fp8_reference_backend,
            gpu_binary=gpu_binary,
            gpu_config=gpu_config,
        )

        all_logits.update(fp8_logits, int_logits)
        last_logits.update(fp8_logits[:, -1:, :], int_logits[:, -1:, :])
        all_difr.update(
            compute_token_difr(
                fp8_logits,
                int_logits,
                seed=args.token_difr_seed,
                temperature=args.token_difr_temperature,
                top_k=args.token_difr_top_k,
                top_p=args.token_difr_top_p,
                max_margin=args.token_difr_max_margin,
            )
        )
        last_difr.update(
            compute_token_difr(
                fp8_logits[:, -1:, :],
                int_logits[:, -1:, :],
                seed=args.token_difr_seed,
                temperature=args.token_difr_temperature,
                top_k=args.token_difr_top_k,
                top_p=args.token_difr_top_p,
                max_margin=args.token_difr_max_margin,
            )
        )

        processed_prompts += len(batch_ids)
        processed_tokens += input_ids.numel()
        should_report = processed_prompts == len(prompt_ids)
        if args.dataset_progress_every > 0 and processed_prompts >= next_progress:
            should_report = True
            while next_progress <= processed_prompts:
                next_progress += args.dataset_progress_every
        if should_report:
            print_progress(
                processed_prompts,
                len(prompt_ids),
                start_time=start_time,
                label="evaluated prompts",
            )

    print(f"model={args.model}")
    print(
        f"dataset={args.dataset} config={args.dataset_config or '-'} "
        f"split={args.dataset_split}"
    )
    print(
        f"prompts={processed_prompts} prompt_tokens={processed_tokens} "
        f"max_prompt_tokens={args.dataset_max_prompt_tokens} "
        f"batch_size={args.dataset_batch_size}"
    )
    print(
        "quantization=all parameters and intermediate activations are "
        "FP8 E4M3 bytes; final logits are measured as FP32 outputs"
    )
    print(f"fp8 reference backend={args.fp8_reference_backend}")
    print(
        f"integer matmul=baseline shared-scale integer dot product "
        f"(input scale=2^{FP8_INPUT_SCALE_EXP})"
    )
    print_stats("dataset all-logit error", all_logits.to_stats())
    print_stats("dataset last-token error", last_logits.to_stats())
    print(
        "token-difr setup: claimed tokens are sampled from integer logits; "
        "verifier scores use fp8-reference logits"
    )
    print(
        f"token-difr params: seed={args.token_difr_seed} "
        f"temperature={format_float(args.token_difr_temperature)} "
        f"top_k={args.token_difr_top_k} "
        f"top_p={format_float(args.token_difr_top_p)} "
        f"max_margin={format_float(args.token_difr_max_margin)}"
    )
    print_token_difr_stats("dataset token-difr all-positions", all_difr.to_stats())
    print_token_difr_stats("dataset token-difr last-token", last_difr.to_stats())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load a pretrained GPT-2-style language model, quantize it fully to "
            "FP8 E4M3, replace only matmuls with the baseline integer "
            "approximation, and compare logits."
        )
    )
    parser.add_argument(
        "--model",
        default="sshleifer/tiny-gpt2",
        help="Hugging Face model id or local path; must be GPT-2-family",
    )
    parser.add_argument(
        "--prompt",
        default="The quick brown fox",
        help="single prompt to evaluate when --dataset is not set",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help=(
            "Hugging Face dataset id for multi-prompt evaluation, for example "
            "lmsys/lmsys-chat-1m"
        ),
    )
    parser.add_argument(
        "--dataset-config",
        default=None,
        help="optional Hugging Face dataset config name",
    )
    parser.add_argument(
        "--dataset-split",
        default="train",
        help="dataset split to read",
    )
    parser.add_argument(
        "--dataset-field",
        default=None,
        help=(
            "field containing prompt text; defaults to common prompt/text/"
            "conversation fields"
        ),
    )
    parser.add_argument(
        "--dataset-count",
        type=int,
        default=1000,
        help="number of usable prompts to evaluate in dataset mode",
    )
    parser.add_argument(
        "--dataset-max-prompt-tokens",
        type=int,
        default=32,
        help="truncate each dataset prompt to this many tokens",
    )
    parser.add_argument(
        "--dataset-min-prompt-chars",
        type=int,
        default=1,
        help="skip extracted prompts shorter than this many characters",
    )
    parser.add_argument(
        "--dataset-batch-size",
        type=int,
        default=8,
        help=(
            "batch size for length-grouped dataset prompts; no padding is used"
        ),
    )
    parser.add_argument(
        "--dataset-progress-every",
        type=int,
        default=50,
        help="print dataset progress every N prompts; use 0 to disable",
    )
    parser.add_argument(
        "--dataset-no-streaming",
        action="store_true",
        help="load the dataset normally instead of using streaming mode",
    )
    parser.add_argument(
        "--fp8-reference-backend",
        choices=("gpu", "emulated"),
        default="gpu",
        help=(
            "FP8 reference matmul backend. 'gpu' uses real cuBLASLt FP8 GEMM; "
            "'emulated' decodes FP8 bytes and uses torch.matmul for debugging only."
        ),
    )
    parser.add_argument(
        "--workspace-mb",
        type=int,
        default=64,
        help="maximum cuBLASLt heuristic workspace in MiB for GPU FP8 matmuls",
    )
    parser.add_argument(
        "--fast-accum",
        action="store_true",
        help="enable cuBLASLt FP8 fast accumulation mode",
    )
    parser.add_argument(
        "--build-dir",
        default=str(gpu_launcher.DEFAULT_BUILD_DIR),
        help="directory for the compiled cuBLASLt FP8 helper binary",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="force rebuilding the cuBLASLt FP8 helper binary",
    )
    parser.add_argument("--nvcc", help="path to nvcc")
    parser.add_argument(
        "--arch",
        help=(
            "CUDA architecture to compile for, for example sm_90; "
            "auto-detected by default"
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device for non-matmul operations; GPU FP8 matmuls use cuBLASLt",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="number of last-token logits to print",
    )
    parser.add_argument(
        "--trace-matmuls",
        action="store_true",
        help="print every distinct matmul shape used by both runs",
    )
    parser.add_argument(
        "--token-difr-seed",
        type=int,
        default=0,
        help="shared seed for Token-DiFR Gumbel-Max noise",
    )
    parser.add_argument(
        "--token-difr-temperature",
        type=float,
        default=1.0,
        help="Token-DiFR sampling temperature; use 0 for greedy",
    )
    parser.add_argument(
        "--token-difr-top-k",
        type=int,
        default=50,
        help="Token-DiFR top-k filter; use 0 to disable",
    )
    parser.add_argument(
        "--token-difr-top-p",
        type=float,
        default=0.95,
        help="Token-DiFR top-p nucleus filter; use 1.0 to disable",
    )
    parser.add_argument(
        "--token-difr-max-margin",
        type=float,
        default=100.0,
        help="Delta_max clipping threshold for Token-DiFR margins",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="load model/tokenizer from the local Hugging Face cache only",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="allow custom model code when loading from Hugging Face",
    )
    return parser.parse_args()


def load_model_and_tokenizer(
    args: argparse.Namespace,
) -> tuple[torch.nn.Module, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    model_kwargs = {
        "local_files_only": args.local_files_only,
        "trust_remote_code": args.trust_remote_code,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float32,
            **model_kwargs,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float32,
            **model_kwargs,
        )
    model.eval()
    return model, tokenizer


def main() -> int:
    args = parse_args()
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive")
    if args.dataset_count <= 0:
        raise SystemExit("--dataset-count must be positive")
    if args.dataset_max_prompt_tokens <= 0:
        raise SystemExit("--dataset-max-prompt-tokens must be positive")
    if args.dataset_min_prompt_chars < 0:
        raise SystemExit("--dataset-min-prompt-chars must be non-negative")
    if args.dataset_batch_size <= 0:
        raise SystemExit("--dataset-batch-size must be positive")
    if args.dataset_progress_every < 0:
        raise SystemExit("--dataset-progress-every must be non-negative")
    if args.workspace_mb < 0:
        raise SystemExit("--workspace-mb must be non-negative")
    if args.token_difr_temperature < 0:
        raise SystemExit("--token-difr-temperature must be non-negative")
    if args.token_difr_top_k < 0:
        raise SystemExit("--token-difr-top-k must be non-negative")
    if not 0.0 < args.token_difr_top_p <= 1.0:
        raise SystemExit("--token-difr-top-p must be in (0, 1]")
    if args.token_difr_max_margin <= 0 or not math.isfinite(
        args.token_difr_max_margin
    ):
        raise SystemExit("--token-difr-max-margin must be finite and positive")
    torch.set_grad_enabled(False)
    device = torch.device(args.device)

    model, tokenizer = load_model_and_tokenizer(args)
    model.to(device=device, dtype=torch.float32)
    quantizer = E4M3Quantizer(device)
    quantized_model = QuantizedGpt2(model, quantizer)
    gpu_config = None
    gpu_binary = None
    if args.fp8_reference_backend == "gpu":
        gpu_config = GpuBackendConfig(
            seed=args.token_difr_seed,
            workspace_mb=args.workspace_mb,
            fast_accum=args.fast_accum,
            build_dir=args.build_dir,
            rebuild=args.rebuild,
            nvcc=args.nvcc,
            arch=args.arch,
        )
        gpu_binary = build_gpu_binary(gpu_config)

    if args.dataset:
        run_dataset_comparison(
            args,
            tokenizer,
            quantized_model,
            device,
            gpu_binary,
            gpu_config,
        )
        return 0

    encoded = tokenizer(args.prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device=device)
    if input_ids.numel() == 0:
        raise SystemExit("prompt produced no tokens")

    fp8_logits, fp8_matmul = quantized_model.forward(
        input_ids,
        matmul_mode="fp8",
        fp8_backend=args.fp8_reference_backend,
        gpu_binary=gpu_binary,
        gpu_config=gpu_config,
    )
    int_logits, int_matmul = quantized_model.forward(input_ids, matmul_mode="int")
    top_k = min(args.top_k, fp8_logits.shape[-1])

    print(f"model={args.model}")
    print(f"prompt={args.prompt!r}")
    print(f"tokens={input_ids.numel()} vocab={fp8_logits.shape[-1]}")
    print(
        "quantization=all parameters and intermediate activations are "
        "FP8 E4M3 bytes; final logits are measured as FP32 outputs"
    )
    print(f"reference matmul backend={args.fp8_reference_backend}")
    print(
        f"integer matmul=baseline shared-scale integer dot product "
        f"(input scale=2^{FP8_INPUT_SCALE_EXP})"
    )
    print_stats("all-logit error", compute_stats(fp8_logits, int_logits))
    print_stats(
        "last-token error",
        compute_stats(fp8_logits[:, -1:, :], int_logits[:, -1:, :]),
    )
    print(
        "token-difr setup: claimed tokens are sampled from integer logits; "
        "verifier scores use fp8-reference logits"
    )
    print(
        f"token-difr params: seed={args.token_difr_seed} "
        f"temperature={format_float(args.token_difr_temperature)} "
        f"top_k={args.token_difr_top_k} "
        f"top_p={format_float(args.token_difr_top_p)} "
        f"max_margin={format_float(args.token_difr_max_margin)}"
    )
    print_token_difr_stats(
        "token-difr all-positions",
        compute_token_difr(
            fp8_logits,
            int_logits,
            seed=args.token_difr_seed,
            temperature=args.token_difr_temperature,
            top_k=args.token_difr_top_k,
            top_p=args.token_difr_top_p,
            max_margin=args.token_difr_max_margin,
        ),
    )
    print_token_difr_stats(
        "token-difr last-token",
        compute_token_difr(
            fp8_logits[:, -1:, :],
            int_logits[:, -1:, :],
            seed=args.token_difr_seed,
            temperature=args.token_difr_temperature,
            top_k=args.token_difr_top_k,
            top_p=args.token_difr_top_p,
            max_margin=args.token_difr_max_margin,
        ),
    )
    print_topk(tokenizer, fp8_logits, int_logits, top_k=top_k)
    if args.trace_matmuls:
        print_matmul_summary("fp8-reference", fp8_matmul)
        print_matmul_summary("integer", int_matmul)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
