"""Blind, feed-forward fourth-power carrier frequency-offset recovery.

The input is a uniformly sampled, symbol-spaced QPSK or square-QAM waveform
*after* timing selection. For a received symbol z[k] ~ a[k] exp(j(2*pi*df*t[k]
+ phi0)), the data-averaged fourth power has a spectral line at 4*df.
The line is estimated with a windowed, zero-padded FFT; no transmitted bits,
pilots, or reference phase are required.

The method is a BLOCK frequency estimator, not a phase-recovery loop. Its
unambiguous frequency range is (-Rs/8, Rs/8); it does not estimate or remove
constant phase or time-varying phase noise. FFT resolution and accuracy depend
on block duration, symbol statistics, SNR and linewidth. Uniform square QAM
has a nonzero fourth-order moment, but 16-QAM estimates can be less robust
than QPSK. Frequency compensation preserves signal units and timestamps.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from ..core.signals import ElectricalSignal, SampledSymbols


def _frequency_value(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("frequency_offset_hz must be a finite real number in Hz.")
    if not math.isfinite(value):
        raise ValueError("frequency_offset_hz must be finite.")
    return float(value)


@dataclass(frozen=True)
class FrequencyOffsetResult:
    """Blind estimate [Hz] and corrected, symbol-spaced waveform."""

    frequency_offset_hz: float
    corrected: SampledSymbols


class FrequencyOffsetRecovery:
    """Fourth-power FFT frequency estimator for QPSK and square QAM.

    Parameters
    ----------
    fft_oversampling : int, default 16
        Integer factor for zero-padding the FFT to interpolate its peak.
        Zero-padding refines peak localization but cannot add information.

    Methods
    -------
    estimate(sampled) -> float
        Blind carrier-frequency estimate in Hz, using SampledSymbols.
    compensate(sampled, frequency_offset_hz) -> SampledSymbols
        Rotate symbol samples by exp(-j*2*pi*df*t) to remove a known offset.
    compensate_waveform(i, q, frequency_offset_hz) -> (ElectricalSignal, ElectricalSignal)
        Apply a known frequency correction to oversampled I/Q waveforms.
    recover(sampled) -> FrequencyOffsetResult
        Estimate and correct a symbol-spaced waveform.

    Notes
    -----
    * Requires >=128 uniformly spaced samples, with sampling interval 1/Rs.
      A timing-recovery algorithm is NOT included.
    * Fourth-power phase ambiguity makes |df| < Rs/8 the theoretical
      unambiguous range for symbol-spaced sampling. Larger offsets alias.
    * Positive estimated offset denotes a positive phase rotation of I+jQ
      (e.g. signal laser frequency greater than the LO frequency).
    * The output still carries unknown constant phase, which is the job of
      a subsequent carrier-phase recovery block.
    """

    def __init__(self, fft_oversampling: int = 16) -> None:
        if (isinstance(fft_oversampling, (bool, np.bool_))
                or not isinstance(fft_oversampling, Integral)):
            raise TypeError("fft_oversampling must be a positive integer.")
        if not 1 <= fft_oversampling <= 32:
            raise ValueError("fft_oversampling must be between 1 and 32.")
        self.fft_oversampling = int(fft_oversampling)

    @staticmethod
    def _uniform_times(sampled: SampledSymbols) -> float:
        if not isinstance(sampled, SampledSymbols):
            raise TypeError("sampled must be a SampledSymbols object.")
        if sampled.samples.size < 128:
            raise ValueError("At least 128 symbol-spaced samples are required.")
        dt = 1.0 / sampled.symbol_rate
        diffs = np.diff(sampled.times_s)
        # Compare to the known symbol period, rather than np.allclose's
        # default absolute tolerance (which is much larger than a symbol UI).
        if not np.all(np.abs(diffs / dt - 1.0) < 1e-5):
            raise ValueError("sampled times_s must be uniformly spaced at symbol_rate.")
        return dt

    def estimate(self, sampled: SampledSymbols) -> float:
        """Find the strongest fourth-power spectral line (Hz / 4).

        The returned value is aliased to (-Rs/8, Rs/8]. Very noisy inputs
        can produce spurious spectral peaks; no reliability threshold is
        inferred from signal power alone.
        """
        dt = self._uniform_times(sampled)
        x = sampled.samples
        largest = float(np.max(np.abs(x)))
        if largest == 0.0:
            raise ValueError("Cannot estimate frequency from an all-zero signal.")
        # Scaling avoids overflow in x**4 for very large yet finite samples.
        z4 = (x / largest)**4
        # Taper block edges to reduce leakage between FFT bins.
        n = x.size
        window = np.hanning(n)
        nfft = 1 << (n * self.fft_oversampling - 1).bit_length()
        spec = np.fft.fft(z4 * window, nfft)
        amplitudes = np.abs(spec)
        peak = int(np.argmax(amplitudes))
        # Log-parabolic peak interpolation accounts for fractional bins;
        # wrap FFT neighbours so a peak near DC/Nyquist is handled.
        left = math.log(max(float(amplitudes[(peak-1) % nfft]), 1e-300))
        center = math.log(max(float(amplitudes[peak]), 1e-300))
        right = math.log(max(float(amplitudes[(peak+1) % nfft]), 1e-300))
        denom = left - 2*center + right
        delta = 0.0 if abs(denom) < 1e-14 else 0.5*(left-right)/denom
        delta = float(np.clip(delta, -0.5, 0.5))
        # Signed bin index (FFT order), with the Nyquist endpoint ambiguous.
        signed_peak = peak if peak < (nfft+1)//2 else peak-nfft
        return (signed_peak + delta) / (nfft*dt*4.0)

    @staticmethod
    def compensate(sampled: SampledSymbols, frequency_offset_hz: float) -> SampledSymbols:
        """Remove frequency rotation from symbol-spaced samples only."""
        if not isinstance(sampled, SampledSymbols):
            raise TypeError("sampled must be a SampledSymbols object.")
        f = _frequency_value(frequency_offset_hz)
        phase = -2j*np.pi*f*sampled.times_s
        corrected = sampled.samples * np.exp(phase)
        return SampledSymbols(corrected, sampled.symbol_rate,
                              sampled.times_s, unit=sampled.unit)

    @staticmethod
    def compensate_waveform(i: ElectricalSignal, q: ElectricalSignal,
                            frequency_offset_hz: float) -> tuple[ElectricalSignal, ElectricalSignal]:
        """Correct an oversampled I/Q waveform with a previously estimated df.

        Use this method to derotate before matched filtering if desired.
        Estimation itself is performed on symbol-spaced samples.
        """
        if not isinstance(i, ElectricalSignal) or not isinstance(q, ElectricalSignal):
            raise TypeError("i and q must be ElectricalSignal objects.")
        if i.grid != q.grid:
            raise ValueError("I and Q must share the same SimulationGrid.")
        if i.unit != q.unit:
            raise ValueError("I and Q must use the same unit.")
        f = _frequency_value(frequency_offset_hz)
        waveform = (i.samples + 1j*q.samples) * np.exp(-2j*np.pi*f*i.grid.t)
        return ElectricalSignal(waveform.real, i.grid, unit=i.unit), ElectricalSignal(
            waveform.imag, i.grid, unit=i.unit)

    def recover(self, sampled: SampledSymbols) -> FrequencyOffsetResult:
        """Return a blind frequency estimate and compensated symbols."""
        estimate = self.estimate(sampled)
        return FrequencyOffsetResult(estimate, self.compensate(sampled, estimate))
