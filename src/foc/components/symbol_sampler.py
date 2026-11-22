"""Ideal-reference extraction of symbol-center samples from sampled I/Q waveforms.

The sampler takes two real ElectricalSignal branches on the *same* numerical
SimulationGrid and returns symbol-spaced complex SampledSymbols, with the
original physical unit and exact reference timestamps. It is a receiver DSP
block (not a visualization instrument or a symbol-decision device).

Symbol k is sampled at t_k = (k + phase_UI)/symbol_rate, with known phase
in [0,1) UI. No clock estimation, matched filtering, carrier recovery,
normalization, channel equalization, or noise model is implied.

At integer numerical sample positions the existing ADC voltage-equivalent
samples are selected exactly. For fractional positions, cubic Hermite
interpolation provides a *numerical* fractional-delay approximation on the
sampled ADC waveform; it is not an exact continuous-time reconstruction nor
an additional physical ADC sampler. Its validity depends on grid resolution
and waveform bandwidth. No extrapolation or periodic wrap is performed.
"""

import math
from numbers import Real

import numpy as np

from ..core.signals import ElectricalSignal, SampledSymbols
from ..core.sampling import _symbol_times, _cubic_sample


class SymbolSampler:
    """Sample two electrical I/Q branches at a known symbol timing reference.

    Parameters
    ----------
    symbol_rate : float
        Symbol rate Rs in baud, with 0 < Rs < grid.fs.
    sampling_phase : float, default 0.0
        Timing offset in unit intervals, in [0,1). Zero uses t_k=k/Rs.

    Methods
    -------
    sample(i, q, *, max_symbols=None) -> SampledSymbols
        Return complex measured samples I+jQ, their timestamps (s),
        symbol rate and source physical unit (V, A or normalized).
        max_symbols can restrict the output without changing timing.

    Notes
    -----
    The model deliberately does not estimate the correct sampling_phase.
    For RRC transmitter pulses, matched receive-side filtering is needed for
    theoretical zero-ISI Nyquist sampling. The sampler does not insert one.
    """

    def __init__(self, symbol_rate: float, sampling_phase: float = 0.0):
        for name, value in (("symbol_rate", symbol_rate), ("sampling_phase", sampling_phase)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number.")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if symbol_rate <= 0:
            raise ValueError("symbol_rate must be strictly positive.")
        if not (0 <= sampling_phase < 1):
            raise ValueError("sampling_phase must be in [0,1) UI.")
        self.symbol_rate = float(symbol_rate)
        self.sampling_phase = float(sampling_phase)

    def sample(self, i: ElectricalSignal, q: ElectricalSignal, *,
               max_symbols: int | None = None) -> SampledSymbols:
        """Return the measured symbol-spaced electrical I/Q samples."""
        if not isinstance(i, ElectricalSignal) or not isinstance(q, ElectricalSignal):
            raise TypeError("sample requires two ElectricalSignal objects.")
        if i.grid != q.grid:
            raise ValueError("I and Q must share the same SimulationGrid.")
        if i.unit != q.unit:
            raise ValueError("I and Q must use identical physical units.")
        _, times = _symbol_times(i.grid, self.symbol_rate,
                                 self.sampling_phase, max_symbols)
        waveform = i.samples + 1j*q.samples
        sampled = _cubic_sample(waveform, times*i.grid.fs)
        return SampledSymbols(sampled, self.symbol_rate, times, unit=i.unit)
