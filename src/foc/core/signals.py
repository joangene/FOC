"""Four signal containers, with explicit units and sampling conventions.

All signals are discrete. A BitSignal or SymbolSignal is a sequence of events;
only ElectricalSignal and OpticalSignal use the common SimulationGrid.
The optical carrier's RELATIVE frequency is already included in the complex
samples of OpticalSignal by the Laser; the optional absolute optical reference
frequency is a property of the shared SimulationGrid.
"""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Literal

import numpy as np

from .grid import SimulationGrid


def _validated_array(values, *, field: str, kind: str, length: int | None = None) -> np.ndarray:
    """Validate and take an independent, read-only copy of a 1-D array."""
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError(f"{field} must be a non-empty one-dimensional array.")
    if length is not None and raw.size != length:
        raise ValueError(f"{field} must contain exactly grid.N={length} samples.")
    if kind == "bits":
        if raw.dtype.kind not in "iu" or not np.all((raw == 0) | (raw == 1)):
            raise ValueError("bits must be integer 0/1 values.")
        arr = np.array(raw, dtype=np.uint8, copy=True)
    elif kind == "real":
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"{field} must contain real numeric values.")
        arr = np.array(raw, dtype=np.float64, copy=True)
    elif kind == "complex":
        if raw.dtype.kind not in "iufc":
            raise ValueError(f"{field} must contain numeric values.")
        arr = np.array(raw, dtype=np.complex128, copy=True)
    else:
        raise RuntimeError("Unknown array type.")
    if kind != "bits" and not np.all(np.isfinite(arr)):
        raise ValueError(f"{field} must contain only finite values.")
    arr.flags.writeable = False
    return arr


def _positive_rate(name: str, rate: float | None, *, optional: bool = False) -> float | None:
    if rate is None:
        if optional:
            return None
        raise ValueError(f"{name} must be provided and strictly positive.")
    if isinstance(rate, (bool, np.bool_)) or not isinstance(rate, Real):
        raise TypeError(f"{name} must be a real number in Hz.")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return float(rate)


@dataclass(frozen=True, eq=False)
class BitSignal:
    """A binary sequence; the optional bit rate is channel-specific [bit/s]."""

    bits: np.ndarray
    bit_rate: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bits", _validated_array(self.bits, field="bits", kind="bits"))
        object.__setattr__(self, "bit_rate", _positive_rate("bit_rate", self.bit_rate, optional=True))


@dataclass(frozen=True, eq=False)
class SymbolSignal:
    """A complex symbol sequence, not yet sampled onto the global time grid."""

    symbols: np.ndarray
    symbol_rate: float  # [baud]

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbols", _validated_array(self.symbols, field="symbols", kind="complex"))
        object.__setattr__(self, "symbol_rate", _positive_rate("symbol_rate", self.symbol_rate))


@dataclass(frozen=True, eq=False)
class SampledSymbols:
    """A measured symbol-spaced complex waveform (not a QAM symbol alphabet).

    `samples` retain physical units from electrical I/Q branches (V or A),
    or remain normalized for dimensionless branches. `times_s` records the
    actual ideal-reference sampling instants. Unlike transmitted SymbolSignal,
    these values are measurements and may be noisy or distorted.
    """

    samples: np.ndarray
    symbol_rate: float
    times_s: np.ndarray
    unit: Literal["normalized", "V", "A"] = "V"

    def __post_init__(self) -> None:
        samples = _validated_array(self.samples, field="samples", kind="complex")
        rate = _positive_rate("symbol_rate", self.symbol_rate)
        times = _validated_array(self.times_s, field="times_s", kind="real")
        if times.shape != samples.shape:
            raise ValueError("times_s must match the sampled symbols in length.")
        if np.any(times < 0) or np.any(np.diff(times) <= 0):
            raise ValueError("times_s must be nonnegative and strictly increasing.")
        if self.unit not in ("normalized", "V", "A"):
            raise ValueError("unit must be 'normalized', 'V', or 'A'.")
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "symbol_rate", rate)


@dataclass(frozen=True, eq=False)
class ElectricalSignal:
    """One real sampled electrical branch (normalized, voltage or current).

    An IQ transmitter uses TWO ElectricalSignal objects, one for each branch.
    """

    samples: np.ndarray
    grid: SimulationGrid
    unit: Literal["normalized", "V", "A"] = "normalized"

    def __post_init__(self) -> None:
        if not isinstance(self.grid, SimulationGrid):
            raise TypeError("grid must be a SimulationGrid.")
        if self.unit not in ("normalized", "V", "A"):
            raise ValueError("ElectricalSignal.unit must be 'normalized', 'V' or 'A'.")
        object.__setattr__(self, "samples", _validated_array(
            self.samples, field="samples", kind="real", length=self.grid.N
        ))


@dataclass(frozen=True, eq=False)
class OpticalSignal:
    """Sampled complex optical envelope A[n] [sqrt(W)].

    All optical signals use a common frequency reference. A relative carrier
    offset is encoded in samples as exp(+1j*2*pi*f_offset*grid.t), usually
    by the Laser. It is NOT applied again in a WDM multiplexer.
    """

    samples: np.ndarray
    grid: SimulationGrid

    def __post_init__(self) -> None:
        if not isinstance(self.grid, SimulationGrid):
            raise TypeError("grid must be a SimulationGrid.")
        object.__setattr__(self, "samples", _validated_array(
            self.samples, field="samples", kind="complex", length=self.grid.N
        ))

    @property
    def power(self) -> np.ndarray:
        """Instantaneous optical power [W]."""
        return np.abs(self.samples) ** 2

    @property
    def average_power(self) -> float:
        """Mean optical power [W] over the simulation window."""
        return float(np.mean(self.power))
