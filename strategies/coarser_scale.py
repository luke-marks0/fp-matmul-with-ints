"""Integerize with one fewer fractional bit than the exact baseline."""

from fp8_int.matrix import IntegerizedMatrix
from fp8_int.strategy_api import StrategyContext, exact_scale_matmul


NAME = "coarser_scale"
DESCRIPTION = "Use default_scale_exp + 1 before the integer dot product."


def apply(context: StrategyContext) -> IntegerizedMatrix:
    return exact_scale_matmul(context, scale_exp=context.default_scale_exp + 1)
