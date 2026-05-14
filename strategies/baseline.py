"""Exact shared-scale integerized FP8 matmul."""

from fp8_int.strategy_api import StrategyContext, exact_scale_matmul
from fp8_int.matrix import IntegerizedMatrix


NAME = "baseline"
DESCRIPTION = "Exact shared power-of-two input scale for all finite FP8 values."


def apply(context: StrategyContext) -> IntegerizedMatrix:
    return exact_scale_matmul(context)
