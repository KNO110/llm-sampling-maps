"""Coordinates and distances on finite binary32 domains."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from fractions import Fraction
from functools import lru_cache

from . import _core

NAMES = ("temperature", "top_p", "min_p")
Box = tuple[int, int, int, int, int, int]
Point = tuple[int, int, int]
AxisSpec = float | tuple[float, float] | list[float]


def bits(x: float) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
        raise ValueError("expected a finite nonnegative coordinate")
    return struct.unpack("<I", struct.pack("<f", x or 0.0))[0]


def value(i: int) -> float:
    return struct.unpack("<f", struct.pack("<I", i))[0]


def units(i: int) -> int:
    """Number of 2**-149 units. Differences remain exact even for subnormals."""
    exponent, mantissa = divmod(i, 1 << 23)
    return ((mantissa | (1 << 23)) << (exponent - 1)) if exponent else mantissa


def volume(box: Sequence[int]) -> int:
    return (box[1] - box[0]) * (box[3] - box[2]) * (box[5] - box[4])


def merge_boxes(boxes):
    # The original calibration binary predates the optional geometry merger.
    # Keep its exact disjoint decomposition when replaying with that binary.
    if not hasattr(_core, "merge_boxes"):
        return boxes
    return _core.merge_boxes(boxes)


def contains(box: Sequence[int], q: Point) -> bool:
    return all(box[2 * i] <= x < box[2 * i + 1] for i, x in enumerate(q))


def project(box: Sequence[int], q: Point) -> Point:
    return tuple(max(box[2 * i], min(x, box[2 * i + 1] - 1)) for i, x in enumerate(q))


class Axis:
    def __init__(self, spec: AxisSpec):
        self.grid = None
        if isinstance(spec, list):
            self.grid = tuple(bits(x) for x in spec)
            self.native = _core.Axis([value(i) for i in self.grid])
        else:
            if not isinstance(spec, tuple):
                spec = (spec, spec)
            a, b = spec
            self.native = _core.Axis(value(bits(a)), value(bits(b)))
        self.size = self.native.size
        self.start = bits(self.native.at(0))
        self.end = bits(self.native.at(self.size - 1))
        self.span = units(self.end) - units(self.start)

    def raw(self, i: int) -> int:
        if not 0 <= i < self.size:
            raise IndexError("coordinate index outside axis")
        return self.grid[i] if self.grid else self.start + i

    def spec(self):
        if self.grid:
            return {"grid": list(self.grid)}
        return {"range": [self.start, self.end]}

    @staticmethod
    def parse(data: dict) -> AxisSpec:
        if not isinstance(data, dict) or list(data) not in (["grid"], ["range"]):
            raise ValueError("invalid axis description")
        seq = next(iter(data.values()))
        if not isinstance(seq, list) or any(
            type(i) is not int or not 0 <= i <= 0x3FC00000 for i in seq
        ):
            raise ValueError("invalid binary32 coordinates")
        if "range" in data:
            if len(seq) != 2:
                raise ValueError("expected two endpoints")
            return tuple(map(value, seq))
        return list(map(value, seq))

    def measure(self, a: int, b: int) -> Fraction:
        if not self.span or self.grid:
            return Fraction(b - a, self.size)

        # Doubled exact midpoint coordinates, clipped to the numeric range.
        def edge(i):
            if i == 0:
                return 2 * units(self.start)
            if i == self.size:
                return 2 * units(self.end)
            return units(self.start + i - 1) + units(self.start + i)

        return Fraction(edge(b) - edge(a), 2 * self.span)


class Domain:
    """Use a tuple for an inclusive range, a list for a grid or a scalar for a fixed axis."""

    def __init__(
        self,
        temperature: AxisSpec = (0.5, 1.5),
        top_p: AxisSpec = (0.9, 1.0),
        min_p: AxisSpec = (0.0, 0.1),
        *,
        precision: str = "float32",
    ):
        if precision != "float32":
            raise ValueError("only float32 is supported")
        self.axes = tuple(Axis(s) for s in (temperature, top_p, min_p))
        self.native = _core.ParameterDomain(*(a.native for a in self.axes))
        self.full: Box = tuple(self.native.full())
        self.count = int(self.native.count())

    def spec(self):
        return {k: a.spec() for k, a in zip(NAMES, self.axes)}

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or set(data) != set(NAMES):
            raise ValueError("expected three axes")
        return cls(**{k: Axis.parse(data[k]) for k in NAMES})

    def index(self, temperature: float, top_p: float, min_p: float) -> Point:
        return tuple(self.native.index([value(bits(x)) for x in (temperature, top_p, min_p)]))

    def values(self, q: Point) -> tuple[float, float, float]:
        return tuple(self.native.values(q))

    def measure(self, box: Sequence[int]) -> Fraction:
        return math.prod(a.measure(box[2 * i], box[2 * i + 1]) for i, a in enumerate(self.axes))

    def anchor(self, q=None) -> Point:
        if q is not None:
            return self.index(*q)
        out = []
        for axis, x in zip(self.axes, (1.0, 0.95, 0.05)):
            try:
                out.append(axis.native.index(x))
            except ValueError:
                out.append((axis.size - 1) // 2)
        return tuple(out)


class Metric:
    """Use exact integer comparison with a common denominator for all three axes."""

    def __init__(self, domain: Domain, anchor: Point):
        self.domain = domain
        self.anchor = anchor
        self.denominator = math.lcm(*(a.span or 1 for a in domain.axes))
        self.scale = [self.denominator // (a.span or 1) for a in domain.axes]
        self.origin = [units(a.raw(i)) for a, i in zip(domain.axes, anchor)]
        self.delta = lru_cache(32768)(self._delta)

    def _delta(self, i, x):
        return abs(units(self.domain.axes[i].raw(x)) - self.origin[i]) * self.scale[i]

    def distance(self, q: Point) -> int:
        return max(self.delta(i, x) for i, x in enumerate(q))

    def lower(self, box: Sequence[int]) -> int:
        return self.distance(project(box, self.anchor))

    def interior(self, radius: int) -> Box:
        """Exact ordinal box d < radius, where radius is in metric numerator units."""
        if radius <= 0:
            raise ValueError("the anchor is unresolved")
        center = []
        for i, a in enumerate(self.anchor):
            lo, hi = 0, a
            while lo < hi:
                mid = (lo + hi) // 2
                if self.delta(i, mid) < radius:
                    hi = mid
                else:
                    lo = mid + 1
            center.append(lo)
            lo, hi = a + 1, self.domain.axes[i].size
            while lo < hi:
                mid = (lo + hi) // 2
                if self.delta(i, mid) >= radius:
                    hi = mid
                else:
                    lo = mid + 1
            center.append(lo)
        return tuple(center)

    def radius(self, n: int | None):
        if n is None:
            return None
        return float(Fraction(n, self.denominator))

    def exact(self, n: int | None):
        return str(Fraction(n, self.denominator)) if n is not None else None
