"""Discrete-time, finite-duration RRC matched filter for coherent I/Q signals.

The filter matches ``PulseShaper(pulse='rrc')`` using exactly the same
analytic pulse definition and zero-padded linear convolution. Its coefficients
are normalized for unit symbol gain after an otherwise ideal matched pair.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from ..core.grid import SimulationGrid
from ..core.signals import ElectricalSignal
from .pulse_shaper import _pulse_response


@dataclass(frozen=True)
class MatchedFilter:
    """Matched receive-side RRC FIR on the complex waveform I + jQ.

    Parameters
    ----------
    symbol_rate : float
        Symbol rate in baud, matched to the transmitter PulseShaper.
    roll_off : float, default 0.2
        Root-raised-cosine spectral roll-off, 0 <= beta <= 1.
    span_symbols : int, default 12
        Even positive pulse duration in symbol intervals, matching the
        transmitter's ``span_symbols``.

    Notes
    -----
    * This is a receiver matched filter, NOT a generic electrical low-pass
      filter. It is designed for a transmitter using ``pulse='rrc'`` with
      the same ``roll_off`` and ``span_symbols``.
    * The real, symmetric FIR is sampled from the same analytic RRC pulse
      used by PulseShaper. Fractional samples/symbol are supported.
    * The tap normalization is 1/sum(p**2): the cascade of the unnormalized
      transmitter RRC and this filter has unit gain at the nominal symbol
      center for an isolated symbol. The filter does not otherwise fit gain,
      compensate a channel, or insert physical noise.
    * Filtering is *linear*, not circular. The FIR's known group delay is
      subtracted by taking the centered convolution. The returned grid has
      unchanged timestamps; a causal hardware realization incurs a delay of
      (N_taps-1)/(2*fs). Discard edge symbols when computing BER/EVM.
    * It does not estimate sampling phase, frequency offset or carrier phase.
    """

    symbol_rate: float
    roll_off: float = 0.2
    span_symbols: int = 12

    def __post_init__(self) -> None:
        for name in ("symbol_rate", "roll_off"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number.")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, float(value))
        if self.symbol_rate <= 0:
            raise ValueError("symbol_rate must be strictly positive.")
        if not 0 <= self.roll_off <= 1:
            raise ValueError("roll_off must be in [0, 1].")
        if (isinstance(self.span_symbols, (bool, np.bool_))
                or not isinstance(self.span_symbols, Integral)):
            raise TypeError("span_symbols must be an even integer.")
        if self.span_symbols < 2 or self.span_symbols % 2 != 0:
            raise ValueError("span_symbols must be an even integer >= 2.")
        object.__setattr__(self, "span_symbols", int(self.span_symbols))

    def taps(self, grid: SimulationGrid) -> np.ndarray:
        """Return read-only, centered, real FIR coefficients for a grid.

        A finite support with an odd number of samples is chosen even for a
        noninteger sampling-rate/symbol-rate ratio. The physical support may
        therefore be up to one sample shorter than the configured span.
        """
        if not isinstance(grid, SimulationGrid):
            raise TypeError("grid must be a SimulationGrid.")
        if grid.fs <= (1.0 + self.roll_off) * self.symbol_rate:
            raise ValueError("Sampling rate must exceed (1+roll_off)*symbol_rate.")
        samples_half_span = int(math.floor(
            0.5 * self.span_symbols * grid.fs / self.symbol_rate + 1e-10
        ))
        count = 2 * samples_half_span + 1
        if count > grid.N:
            raise ValueError("Matched filter taps exceed grid.N: use a longer frame or shorter span.")
        positions = np.arange(-samples_half_span, samples_half_span + 1, dtype=float)
        response = _pulse_response(positions * self.symbol_rate / grid.fs,
                                   "rrc", self.roll_off)
        energy = float(np.dot(response, response))
        if not math.isfinite(energy) or energy <= 0.0:
            raise ValueError("Invalid RRC tap energy for this sampling grid.")
        coeffs = np.array(response / energy, dtype=float)
        coeffs.flags.writeable = False
        return coeffs

    def filter(
        self, i: ElectricalSignal, q: ElectricalSignal,
    ) -> tuple[ElectricalSignal, ElectricalSignal]:
        """Filter I+jQ and return two real branches with the same grid and unit."""
        if not isinstance(i, ElectricalSignal) or not isinstance(q, ElectricalSignal):
            raise TypeError("filter requires two ElectricalSignal objects (I and Q).")
        if i.grid != q.grid:
            raise ValueError("I and Q must share the same SimulationGrid.")
        if i.unit != q.unit:
            raise ValueError("I and Q must have identical units.")
        h = self.taps(i.grid)
        x = i.samples + 1j*q.samples
        length = x.size + h.size - 1
        fft_len = 1 << (length - 1).bit_length()
        full = np.fft.ifft(np.fft.fft(x, fft_len) * np.fft.fft(h, fft_len))
        center = h.size // 2
        y = full[center:center + x.size]
        return (ElectricalSignal(y.real, i.grid, unit=i.unit),
                ElectricalSignal(y.imag, i.grid, unit=i.unit))
