from __future__ import annotations

import random
from dataclasses import dataclass

from .fp8 import Fp8Format


@dataclass(frozen=True)
class Fp8Matrix:
    fmt: Fp8Format
    rows: int
    cols: int
    values: list[int]

    @classmethod
    def random(
        cls,
        fmt: Fp8Format,
        rows: int,
        cols: int,
        rng: random.Random,
        *,
        nonzero: bool = False,
    ) -> Fp8Matrix:
        codes = fmt.finite_codes(nonzero=nonzero)
        values = [rng.choice(codes) for _ in range(rows * cols)]
        return cls(fmt, rows, cols, values)

    def get(self, row: int, col: int) -> int:
        return self.values[row * self.cols + col]

    def get_flat(self, index: int) -> int:
        return self.values[index]

    def to_bytes(self) -> bytes:
        return bytes(self.values)


@dataclass(frozen=True)
class IntegerizedMatrix:
    rows: int
    cols: int
    scale_exp: int
    values: list[int]

    def get(self, row: int, col: int) -> int:
        return self.values[row * self.cols + col]
