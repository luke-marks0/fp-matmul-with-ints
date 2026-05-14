from __future__ import annotations

from .fp8 import Fp8Format
from .matrix import Fp8Matrix, IntegerizedMatrix


def round_scaled_integer(sig: int, value_exp: int, scale_exp: int) -> int:
    shift = value_exp - scale_exp
    if shift >= 0:
        return sig << shift

    denom_shift = -shift
    quotient, remainder = divmod(sig, 1 << denom_shift)
    half = 1 << (denom_shift - 1)
    if remainder > half or (remainder == half and quotient % 2 != 0):
        quotient += 1
    return quotient


def code_to_scaled_integer(fmt: Fp8Format, code: int, scale_exp: int) -> int:
    value = fmt.decode(code)
    if value.kind != "finite":
        raise ValueError(
            f"cannot integerize non-finite {fmt.name} code {fmt.format_code(code)}"
        )
    magnitude = round_scaled_integer(value.sig, value.exp, scale_exp)
    return -magnitude if value.sign else magnitude


def integerize_matrix(matrix: Fp8Matrix, scale_exp: int) -> IntegerizedMatrix:
    values = [
        code_to_scaled_integer(matrix.fmt, matrix.get_flat(idx), scale_exp)
        for idx in range(matrix.rows * matrix.cols)
    ]
    return IntegerizedMatrix(matrix.rows, matrix.cols, scale_exp, values)


def integerized_matmul(
    a: IntegerizedMatrix,
    b: IntegerizedMatrix,
) -> IntegerizedMatrix:
    if a.cols != b.rows:
        raise ValueError(f"shape mismatch: {a.rows}x{a.cols} times {b.rows}x{b.cols}")

    values: list[int] = []
    for row in range(a.rows):
        for col in range(b.cols):
            acc = 0
            for inner in range(a.cols):
                acc += a.get(row, inner) * b.get(inner, col)
            values.append(acc)
    return IntegerizedMatrix(a.rows, b.cols, a.scale_exp + b.scale_exp, values)
