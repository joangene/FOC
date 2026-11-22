"""Ideal or uniformly quantizing analog-to-digital converter (one real branch).

This functional ADC acts on voltage samples already represented by the shared
SimulationGrid. Each numerical grid point is an ADC sampling instant: the ADC
sample rate equals grid.fs, and the output remains on that grid. There is NO
hidden decimation, interpolation, anti-alias filter, or timing selection.

A finite-resolution converter clamps voltages to [-V_FS,+V_FS], then maps them
to one of 2**B equally spaced reconstruction levels including both endpoints.
The output is an ElectricalSignal(unit='V'): numerical, voltage-equivalent
samples suitable for downstream processing and waveform instruments. The
optional encode() method exposes the unsigned integer conversion codes.

Ideal mode (B=None) passes the voltage samples unchanged, without clipping or
quantization. Finite mode makes clipping explicit. Neither mode models
aperture jitter, INL/DNL, bandwidth, analog input noise, or digital gain.
"""

import math
from numbers import Integral, Real

import numpy as np

from ..core.signals import ElectricalSignal


class ADC:
    """Uniform bipolar ADC for one real-valued voltage branch.

    Parameters
    ----------
    resolution_bits : int or None, default None
        Finite bit resolution B in [1,52], or None for ideal pass-through.
    full_scale_voltage : float, default 1.0
        Positive full-scale *magnitude* [V]. Finite converters accept a
        bipolar range [-full_scale_voltage, +full_scale_voltage].

    Methods
    -------
    convert(signal) -> ElectricalSignal
        Input and output: real ElectricalSignal(unit='V') on the same grid.
        Output represents the reconstructed voltage-equivalent digital values.
    encode(signal) -> np.ndarray
        Return unsigned integer codes [0, 2**B-1] for finite B, in a
        read-only int64 array; undefined for the ideal converter.

    The finite quantization step is 2*V_FS/(2**B-1). Ties use numpy's
    round-to-even policy, and a zero input is not exactly representable for
    finite B because an even number of endpoint-inclusive levels is used.
    This is the same level convention as FOC's DAC, though DAC accepts
    normalized drive and ADC accepts volts.
    """

    def __init__(self, resolution_bits: int | None = None,
                 full_scale_voltage: float = 1.0) -> None:
        if resolution_bits is not None:
            if (isinstance(resolution_bits, (bool, np.bool_))
                    or not isinstance(resolution_bits, Integral)):
                raise TypeError('resolution_bits must be a positive integer or None.')
            if not 1 <= resolution_bits <= 52:
                raise ValueError('resolution_bits must be in [1,52] (float64 limit).')
        if (isinstance(full_scale_voltage, (bool, np.bool_))
                or not isinstance(full_scale_voltage, Real)):
            raise TypeError('full_scale_voltage must be a real number in volts.')
        if not math.isfinite(full_scale_voltage) or full_scale_voltage <= 0:
            raise ValueError('full_scale_voltage must be finite and strictly positive.')

        self.resolution_bits = None if resolution_bits is None else int(resolution_bits)
        self.full_scale_voltage = float(full_scale_voltage)

    @property
    def quantization_step(self) -> float | None:
        """Finite-resolution voltage step [V], or None in ideal mode."""
        if self.resolution_bits is None:
            return None
        return 2 * self.full_scale_voltage / (2**self.resolution_bits - 1)

    @staticmethod
    def _validated_input(signal: ElectricalSignal) -> np.ndarray:
        if not isinstance(signal, ElectricalSignal):
            raise TypeError('signal must be an ElectricalSignal.')
        if signal.unit != 'V':
            raise ValueError("ADC input must have unit='V'.")
        return signal.samples

    def _codes(self, samples: np.ndarray) -> np.ndarray:
        kmax = 2**self.resolution_bits - 1
        scaled = np.clip(samples / self.full_scale_voltage, -1.0, 1.0)
        code = np.rint((scaled + 1.0) * (kmax / 2.0)).astype(np.int64)
        # Guard rare floating-point edge cases at high B.
        return np.clip(code, 0, kmax)

    def encode(self, signal: ElectricalSignal) -> np.ndarray:
        """Quantize voltages to immutable, unsigned ADC codes (finite mode)."""
        samples = self._validated_input(signal)
        if self.resolution_bits is None:
            raise ValueError('ADC codes are not defined for an ideal converter.')
        codes = self._codes(samples)
        codes.flags.writeable = False
        return codes

    def convert(self, signal: ElectricalSignal) -> ElectricalSignal:
        """Return quantized voltage-equivalent samples on the same grid."""
        samples = self._validated_input(signal)
        if self.resolution_bits is None:
            reconstructed = samples
        else:
            kmax = 2**self.resolution_bits - 1
            codes = self._codes(samples)
            reconstructed = self.full_scale_voltage * (2.0*codes/kmax - 1.0)
        return ElectricalSignal(reconstructed, signal.grid, unit='V')
