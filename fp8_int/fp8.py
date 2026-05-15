from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache


def safe_ldexp(value: int | float, exp: int) -> float:
    try:
        return math.ldexp(value, exp)
    except OverflowError:
        return math.copysign(math.inf, value)


@dataclass(frozen=True)
class ExactFp8:
    kind: str
    sign: int
    sig: int
    exp: int

    @property
    def is_zero(self) -> bool:
        return self.kind == "finite" and self.sig == 0

    def to_float(self) -> float:
        if self.kind == "nan":
            return math.nan
        if self.kind == "inf":
            return -math.inf if self.sign else math.inf
        value = safe_ldexp(self.sig, self.exp)
        return -value if self.sign and value != 0.0 else value


@dataclass(frozen=True)
class Fp8Format:
    name: str
    exp_bits: int
    mant_bits: int
    bias: int
    finite_only_max_exp: bool

    def decode(self, code: int) -> ExactFp8:
        code &= 0xFF
        sign = code >> 7
        exp_mask = (1 << self.exp_bits) - 1
        mant_mask = (1 << self.mant_bits) - 1
        exp_field = (code >> self.mant_bits) & exp_mask
        mant = code & mant_mask

        if exp_field == exp_mask:
            if self.finite_only_max_exp:
                if mant == mant_mask:
                    return ExactFp8("nan", sign, 0, 0)
            else:
                if mant == 0:
                    return ExactFp8("inf", sign, 0, 0)
                return ExactFp8("nan", sign, 0, 0)

        if exp_field == 0:
            if mant == 0:
                return ExactFp8("finite", sign, 0, 0)
            return ExactFp8(
                "finite", sign, mant, 1 - self.bias - self.mant_bits
            )

        return ExactFp8(
            "finite",
            sign,
            (1 << self.mant_bits) + mant,
            exp_field - self.bias - self.mant_bits,
        )

    def finite_codes(self, *, nonzero: bool = False) -> list[int]:
        codes: list[int] = []
        for code in range(256):
            value = self.decode(code)
            if value.kind != "finite":
                continue
            if nonzero and value.is_zero:
                continue
            codes.append(code)
        return codes

    def finite_codebook(self) -> tuple[tuple[int, float], ...]:
        return _finite_codebook(self)

    def quantize(self, value: float) -> int:
        if math.isnan(value):
            sign = 1 if math.copysign(1.0, value) < 0 else 0
            exp_mask = (1 << self.exp_bits) - 1
            mant_mask = (1 << self.mant_bits) - 1
            return (sign << 7) | (exp_mask << self.mant_bits) | mant_mask

        if value == 0.0:
            return 0x80 if math.copysign(1.0, value) < 0 else 0x00

        if math.isinf(value):
            if value < 0:
                return min(
                    (
                        (code, decoded)
                        for code, decoded in self.finite_codebook()
                        if decoded < 0.0
                    ),
                    key=lambda item: item[1],
                )[0]
            return max(
                (
                    (code, decoded)
                    for code, decoded in self.finite_codebook()
                    if decoded > 0.0
                ),
                key=lambda item: item[1],
            )[0]

        best_code = 0
        best_distance = math.inf
        best_even = 1
        for code, decoded in self.finite_codebook():
            distance = abs(decoded - value)
            even = code & 1
            if distance < best_distance or (
                distance == best_distance and even < best_even
            ):
                best_code = code
                best_distance = distance
                best_even = even
        return best_code

    def exact_scale_exp(self) -> int:
        exps = [self.decode(code).exp for code in self.finite_codes(nonzero=True)]
        if not exps:
            raise ValueError(f"{self.name} has no nonzero finite values")
        return min(exps)

    def format_code(self, code: int) -> str:
        return f"0x{code & 0xFF:02x}"

    def format_value(self, code: int) -> str:
        value = self.decode(code)
        if value.kind == "nan":
            return "nan"
        if value.kind == "inf":
            return "-inf" if value.sign else "inf"
        if value.is_zero:
            return "-0" if value.sign else "0"
        return f"{value.to_float():.8g}"


@cache
def _finite_codebook(fmt: Fp8Format) -> tuple[tuple[int, float], ...]:
    return tuple((code, fmt.decode(code).to_float()) for code in fmt.finite_codes())


FORMATS: dict[str, Fp8Format] = {
    "fp8_e4m3": Fp8Format(
        "fp8_e4m3",
        exp_bits=4,
        mant_bits=3,
        bias=7,
        finite_only_max_exp=True,
    )
}


def default_input_scale_exp(*formats: Fp8Format) -> int:
    return min(fmt.exact_scale_exp() for fmt in formats)
