from __future__ import annotations

import math
from dataclasses import dataclass

from .fp8 import safe_ldexp
from .matrix import IntegerizedMatrix


@dataclass(frozen=True)
class CellError:
    row: int
    col: int
    gpu_value: float
    int_value: int
    int_as_float: float
    diff: float
    abs_error: float
    rel_error: float


@dataclass(frozen=True)
class ErrorStats:
    elements: int
    finite: int
    nonfinite: int
    exact: int
    max_abs_error: float
    mean_abs_error: float
    rms_error: float
    max_rel_error: float
    mean_rel_error: float
    max_abs_at: tuple[int, int] | None
    max_rel_at: tuple[int, int] | None


def compare_integer_result(
    gpu_result: list[float],
    int_result: IntegerizedMatrix,
) -> list[CellError]:
    if len(gpu_result) != int_result.rows * int_result.cols:
        raise ValueError("result shapes do not match")

    errors: list[CellError] = []
    for row in range(int_result.rows):
        for col in range(int_result.cols):
            idx = row * int_result.cols + col
            gpu_value = gpu_result[idx]
            int_value = int_result.get(row, col)
            int_as_float = safe_ldexp(int_value, int_result.scale_exp)
            diff = int_as_float - gpu_value
            abs_error = abs(diff)
            denom = max(1.0, abs(gpu_value))
            rel_error = abs_error / denom
            errors.append(
                CellError(
                    row=row,
                    col=col,
                    gpu_value=gpu_value,
                    int_value=int_value,
                    int_as_float=int_as_float,
                    diff=diff,
                    abs_error=abs_error,
                    rel_error=rel_error,
                )
            )
    return errors


def summarize_errors(errors: list[CellError]) -> ErrorStats:
    finite = [
        item
        for item in errors
        if math.isfinite(item.gpu_value) and math.isfinite(item.int_as_float)
    ]
    nonfinite = len(errors) - len(finite)
    exact = sum(1 for item in finite if item.diff == 0.0)
    if not finite:
        return ErrorStats(
            elements=len(errors),
            finite=0,
            nonfinite=nonfinite,
            exact=0,
            max_abs_error=math.nan,
            mean_abs_error=math.nan,
            rms_error=math.nan,
            max_rel_error=math.nan,
            mean_rel_error=math.nan,
            max_abs_at=None,
            max_rel_at=None,
        )

    abs_errors = [item.abs_error for item in finite]
    rel_errors = [item.rel_error for item in finite]
    max_abs_item = max(finite, key=lambda item: item.abs_error)
    max_rel_item = max(finite, key=lambda item: item.rel_error)
    return ErrorStats(
        elements=len(errors),
        finite=len(finite),
        nonfinite=nonfinite,
        exact=exact,
        max_abs_error=max_abs_item.abs_error,
        mean_abs_error=sum(abs_errors) / len(abs_errors),
        rms_error=math.sqrt(sum(err * err for err in abs_errors) / len(abs_errors)),
        max_rel_error=max_rel_item.rel_error,
        mean_rel_error=sum(rel_errors) / len(rel_errors),
        max_abs_at=(max_abs_item.row, max_abs_item.col),
        max_rel_at=(max_rel_item.row, max_rel_item.col),
    )


def format_error(value: float) -> str:
    if math.isinf(value):
        return "inf"
    if math.isnan(value):
        return "nan"
    return f"{value:.8g}"


def format_stats(stats: ErrorStats) -> str:
    lines = [
        f"elements={stats.elements} finite_comparisons={stats.finite} nonfinite_comparisons={stats.nonfinite}",
        f"exact_numeric_matches={stats.exact}/{stats.finite}",
    ]
    if stats.finite:
        lines.extend(
            [
                f"max_abs_error={format_error(stats.max_abs_error)} at {stats.max_abs_at}",
                f"mean_abs_error={format_error(stats.mean_abs_error)}",
                f"rms_error={format_error(stats.rms_error)}",
                f"max_rel_error={format_error(stats.max_rel_error)} at {stats.max_rel_at}",
                f"mean_rel_error={format_error(stats.mean_rel_error)}",
            ]
        )
    return "\n".join(lines)
