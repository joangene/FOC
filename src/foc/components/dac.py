"""Sampled, memoryless digital-to-analog converter for one electrical branch.

This is a functional transmitter model, not a transistor-level DAC model.
The ideal mode converts normalized digital samples to volts with a linear
gain; the finite-resolution mode also includes clipping and uniform
quantization over the DAC's bipolar full-scale range.

All input and output waveforms retain the common SimulationGrid. A hardware
update clock, sample-and-hold reconstruction, jitter, analog bandwidth,
DNL/INL and clock-domain resampling are not modeled here.
"""

import math
from numbers import Integral, Real

import numpy as np

from ..core.signals import ElectricalSignal


class DAC:
    """Convert normalized sampled drive into electrical voltage samples.

    Parameters
    ----------
    resolution_bits : int or None, default None
        Digital resolution B. None selects the ideal linear DAC (no
        quantization and no full-scale clipping). When B is set, samples
        are clipped to [-1, +1] and mapped to 2**B equally spaced voltage
        levels, INCLUDING the two endpoints ±full_scale_voltage.
    full_scale_voltage : float, default 1.0
        Positive magnitude V_FS [V] of the maximum DAC output voltage:
        the bipolar output range is [-V_FS, +V_FS].

    Interface
    ---------
    convert(signal: ElectricalSignal) -> ElectricalSignal
        Input: unit='normalized' on any shared SimulationGrid.
        Output: unit='V' on the SAME grid, one real waveform per DAC.

    Quantization convention
    -----------------------
    For B bits, there are K=2**B output levels and step
    ΔV=2 V_FS/(K-1). The two endpoints are represented exactly.
    As K is even, a zero input maps to one of ±ΔV/2 (mid-rise rule).
    np.rint is used for ties (round-to-even); exact zero yields one
    of the two levels ±ΔV/2 when B is finite (the code-index parity
    determines the sign). This is an explicit idealized
    convention, not a universal hardware transfer characteristic.

    The full-scale constraint acts on ALL samples, not just the values at
    symbol centers. A Nyquist pulse shaper may generate overshoot even if
    each symbol component is in [-1,1].
    """

    def __init__(self, resolution_bits: int | None = None,
                 full_scale_voltage: float = 1.0) -> None:
        if resolution_bits is not None:
            if isinstance(resolution_bits, (bool, np.bool_)) or not isinstance(resolution_bits, Integral):
                raise TypeError("resolution_bits must be a positive integer or None.")
            if not 1 <= resolution_bits <= 52:
                raise ValueError("resolution_bits must be in [1,52] (float64 limit).")
        if isinstance(full_scale_voltage, (bool, np.bool_)) or not isinstance(full_scale_voltage, Real):
            raise TypeError("full_scale_voltage must be a real number.")
        if not math.isfinite(full_scale_voltage) or full_scale_voltage <= 0:
            raise ValueError("full_scale_voltage must be finite and positive.")
        self.resolution_bits = None if resolution_bits is None else int(resolution_bits)
        self.full_scale_voltage = float(full_scale_voltage)

    @property
    def quantization_step(self) -> float | None:
        """Uniform voltage step [V], or None for an ideal converter."""
        if self.resolution_bits is None:
            return None
        return 2*self.full_scale_voltage / (2**self.resolution_bits - 1)

    def convert(self, signal: ElectricalSignal) -> ElectricalSignal:
        """Convert a normalized real waveform into volts on the same grid."""
        if not isinstance(signal, ElectricalSignal):
            raise TypeError("signal must be an ElectricalSignal.")
        if signal.unit != 'normalized':
            raise ValueError("DAC input must have unit='normalized'.")
        x = signal.samples
        if self.resolution_bits is None:
            # An ideal, unsaturating reference, useful when comparing with
            # finite-resolution hardware models.
            volts = self.full_scale_voltage * x
        else:
            kmax = 2**self.resolution_bits - 1
            clipped = np.clip(x, -1.0, +1.0)
            code = np.rint((clipped + 1)*kmax/2)
            volts = self.full_scale_voltage*(2*code/kmax - 1)
        return ElectricalSignal(samples=volts, grid=signal.grid, unit='V')
