"""Shared ideal-timing sampling utilities for numerical waveforms.

These implement cubic Hermite interpolation on a simulation grid, not a
physical analog sampling clock or a receiver timing-recovery algorithm.
Used by both SymbolSampler and ConstellationAnalyzer to guarantee identical
measurement conventions. No interpolation is required at integer grid nodes.
"""

import math
from numbers import Integral

import numpy as np


def _real(name, value):
    from numbers import Real
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


def _symbol_times(grid, symbol_rate, sampling_phase, max_symbols):
    """Return symbol k sample times strictly within sampled record.

    phase is measured in unit intervals (UI); phase=0 samples centers
    at t=k/Rs. Never extrapolate beyond the final available sample.
    """
    if symbol_rate <= 0:
        raise ValueError("symbol_rate must be positive.")
    if symbol_rate >= grid.fs:
        raise ValueError("symbol_rate must be smaller than grid.fs.")
    phase = _real('sampling_phase', sampling_phase)
    if not 0 <= phase < 1:
        raise ValueError("sampling_phase must be in [0, 1) unit intervals.")
    if max_symbols is not None:
        if isinstance(max_symbols, (bool, np.bool_)) or not isinstance(max_symbols, Integral):
            raise TypeError("max_symbols must be a positive integer or None.")
        if max_symbols < 1:
            raise ValueError("max_symbols must be positive.")
    max_index = (grid.N - 1) * symbol_rate / grid.fs - phase
    count = int(math.floor(max_index + 1e-11)) + 1
    if max_symbols is not None:
        count = min(count, int(max_symbols))
    if count < 1:
        raise ValueError("No symbol-center samples fit within the waveform record.")
    k = np.arange(count)
    times = (k.astype(float) + phase) / symbol_rate
    # Roundoff at the very last grid point is corrected in the interpolation.
    return k, times


def _cubic_sample(values: np.ndarray, positions: np.ndarray):
    """Local cubic Hermite interpolation of real or complex sampled arrays.

    Uses centered sample-based slopes in the interior and one-sided slopes
    at the endpoints. Exact at each original sample. No periodic wrapping
    or implicit extrapolation beyond the grid's final sample.
    """
    if len(values) < 2:
        raise ValueError("At least two samples are required for interpolation.")
    if np.any(positions < -1e-10) or np.any(positions > len(values)-1+1e-10):
        raise ValueError("Sampling time lies outside the waveform record.")
    x = np.clip(positions, 0.0, len(values)-1.0)
    # Exact integer sample positions can acquire ~1e-12 grid rounding;
    # snap these to the original digital samples rather than interpolating.
    near_integer = np.abs(x - np.rint(x)) < 1e-9
    x = np.where(near_integer, np.rint(x), x)
    i = np.floor(x).astype(int)
    u = x - i
    j = np.minimum(i+1, len(values)-1)
    first = np.maximum(i-1, 0)
    after = np.minimum(j+1, len(values)-1)
    slope_i = np.where(i==0, values[j]-values[i], (values[j]-values[first])/2)
    slope_j = np.where(j==len(values)-1, values[j]-values[i], (values[after]-values[i])/2)
    u2 = u*u
    u3 = u2*u
    return ((2*u3-3*u2+1)*values[i]
            + (u3-2*u2+u)*slope_i
            + (-2*u3+3*u2)*values[j]
            + (u3-u2)*slope_j)


