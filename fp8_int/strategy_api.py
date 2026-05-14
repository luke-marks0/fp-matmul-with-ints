from __future__ import annotations

from dataclasses import dataclass

from .fp8 import Fp8Format
from .integer import integerize_matrix, integerized_matmul
from .matrix import Fp8Matrix, IntegerizedMatrix


@dataclass(frozen=True)
class StrategyContext:
    fmt: Fp8Format
    a: Fp8Matrix
    b: Fp8Matrix
    default_scale_exp: int
    sample_index: int


def exact_scale_matmul(
    context: StrategyContext,
    *,
    scale_exp: int | None = None,
) -> IntegerizedMatrix:
    chosen_scale = context.default_scale_exp if scale_exp is None else scale_exp
    int_a = integerize_matrix(context.a, chosen_scale)
    int_b = integerize_matrix(context.b, chosen_scale)
    return integerized_matmul(int_a, int_b)
