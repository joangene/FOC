"""Blind, feed-forward carrier-phase recovery for symbol-spaced QAM.

Viterbi–Viterbi (QPSK) estimates one quarter of the smoothed fourth-power
phase. Blind phase search (square QAM) minimizes a sliding-window nearest-
constellation squared-distance metric over trial rotations.

Both methods require prior frequency-offset correction and approximately
correct symbol timing. Both retain an unavoidable pi/2 rotational ambiguity:
known pilots, differential coding or another ambiguity resolver is needed to
recover the absolute constellation orientation and correctly demap bits.
These are noncausal centered-window *block* demonstrations, not streaming PLLs.
"""

from dataclasses import dataclass
from numbers import Integral
import math

import numpy as np

from ..core.signals import SampledSymbols
from .qam_mapper import QAMMapper


def _positive_odd(name: str, value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an odd positive integer.")
    if int(value) < 1 or int(value) % 2 != 1:
        raise ValueError(f"{name} must be an odd positive integer.")
    return int(value)


def _validate_samples(received: SampledSymbols, window_symbols: int) -> None:
    if not isinstance(received, SampledSymbols):
        raise TypeError("received must be a SampledSymbols object.")
    if received.samples.size < window_symbols:
        raise ValueError("The observation block must contain at least window_symbols samples.")
    if not np.any(received.samples):
        raise ValueError("Cannot recover phase from an all-zero signal.")
    # The DSP output is symbol spaced. Do not silently treat an oversampled
    # waveform or nonuniform timing as symbol-spaced measurements.
    if not np.all(np.abs(np.diff(received.times_s) * received.symbol_rate - 1.0) < 1e-5):
        raise ValueError("The received timestamps must be uniformly symbol-spaced.")


def _sliding_average(x: np.ndarray, window_symbols: int) -> np.ndarray:
    """Centered rectangular average with a correctly normalized edge window."""
    w = np.ones(window_symbols, dtype=float)
    numerator = np.convolve(x, w, mode="same")
    denominator = np.convolve(np.ones(x.size), w, mode="same")
    return numerator / denominator


@dataclass(frozen=True)
class CarrierPhaseResult:
    """Blind phase estimate and its derotated signal.

    phase_rad may be unwrapped to follow slow phase diffusion; absolute phase
    is only known modulo pi/2 (fourfold square-QAM ambiguity).
    """
    phase_rad: np.ndarray
    corrected: SampledSymbols
    method: str

    def __post_init__(self) -> None:
        phase = np.array(self.phase_rad, dtype=float, copy=True)
        if phase.ndim != 1 or phase.size != self.corrected.samples.size or not np.all(np.isfinite(phase)):
            raise ValueError("phase_rad must be one finite estimate per received symbol.")
        phase.flags.writeable = False
        object.__setattr__(self, "phase_rad", phase)


class CarrierPhaseRecovery:
    """Blind feed-forward QPSK/QAM carrier-phase recovery.

    Parameters
    ----------
    method : {'viterbi-viterbi', 'blind-phase-search'}
        Viterbi–Viterbi (VV) is only defined here for QPSK (M=4).
        Blind phase search (BPS) supports M=4, 16, 64, ... square QAM.
    M : int
        QAM order (4 for VV), using the FOC peak-axis constellation scaling.
    window_symbols : odd int
        Length of centered, noncausal smoothing/metric window in symbols.
        Shorter windows follow faster laser phase changes but average less
        additive noise. Edge windows use fewer samples and are less reliable.
    n_test_phases : int
        Number of BPS trial phases covering one pi/2 period (>=8); ignored
        for VV. Phase estimates are refined by quadratic metric interpolation.

    Notes
    -----
    * BPS input must have unit='normalized' and a gain close to the mapped
      QAM levels (peak axis +/-1). Apply amplitude normalization first.
    * Symbol rate must match M's QAMMapper convention; received times must
      be uniformly symbol spaced. A timing-recovery block is not included.
    * A residual frequency offset or rapid linewidth-induced variations may
      create cycle slips and bias; phase ambiguity is NOT resolved here.
    * No transmitted bits, pilots or ideal phase traces are used.
    """

    def __init__(self, method: str = "viterbi-viterbi", M: int = 4,
                 window_symbols: int = 41, n_test_phases: int = 64) -> None:
        if method not in ("viterbi-viterbi", "blind-phase-search"):
            raise ValueError("method must be 'viterbi-viterbi' or 'blind-phase-search'.")
        self.method = method
        self.M = QAMMapper(M, 1.0).M  # validates square-QAM order with common mapper
        if method == "viterbi-viterbi" and M != 4:
            raise ValueError("Viterbi–Viterbi is supported for QPSK (M=4) only.")
        self.window_symbols = _positive_odd("window_symbols", window_symbols)
        if isinstance(n_test_phases, (bool, np.bool_)) or not isinstance(n_test_phases, Integral):
            raise TypeError("n_test_phases must be an integer >= 8.")
        if not 8 <= n_test_phases <= 512:
            raise ValueError("n_test_phases must be between 8 and 512.")
        self.n_test_phases = int(n_test_phases)

    def estimate(self, received: SampledSymbols) -> np.ndarray:
        """Estimate continuous carrier phase from received symbols only.

        Phase is recovered modulo an unknown multiple of pi/2. The estimator
        does not estimate frequency and must follow coarse frequency recovery.
        """
        _validate_samples(received, self.window_symbols)
        z = received.samples
        if self.method == "viterbi-viterbi":
            # For QPSK mapping +/-1 +/-j, a**4 is negative real.
            # Normalize to avoid overflow at extreme but finite amplitudes.
            scale = float(np.max(np.abs(z)))
            z4 = (z / scale)**4
            mean4 = _sliding_average(z4, self.window_symbols)
            return np.unwrap(np.angle(-mean4)) / 4.0

        if received.unit != "normalized":
            raise ValueError("Blind phase search requires unit='normalized'; normalize the gain first.")
        # Constellation symmetry: searching [-pi/4, pi/4) covers one of four
        # equivalent orientations of a square QAM alphabet.
        levels = math.isqrt(self.M)
        norm = levels - 1
        trial_phases = np.linspace(-np.pi/4, np.pi/4, self.n_test_phases, endpoint=False)
        errors = np.empty((self.n_test_phases, z.size))
        for j, phase in enumerate(trial_phases):
            rotated = z * np.exp(-1j * phase)
            # Nearest QAM axis point, with FOC peak-axis normalization.
            i_idx = np.clip(np.rint((rotated.real + 1) * norm/2), 0, norm)
            q_idx = np.clip(np.rint((rotated.imag + 1) * norm/2), 0, norm)
            target = (2*i_idx - norm)/norm + 1j*(2*q_idx - norm)/norm
            errors[j] = _sliding_average(np.abs(rotated-target)**2, self.window_symbols)

        best = np.argmin(errors, axis=0)
        cols = np.arange(z.size)
        prev = (best - 1) % self.n_test_phases
        nxt = (best + 1) % self.n_test_phases
        a, b, c = errors[prev, cols], errors[best, cols], errors[nxt, cols]
        curvature = a - 2*b + c
        shift = np.zeros_like(curvature)
        safe = (curvature > 1e-14)
        shift[safe] = 0.5*(a[safe]-c[safe])/curvature[safe]
        shift = np.clip(shift, -0.5, 0.5)
        phase_wrapped = -np.pi/4 + (best + shift)*(np.pi/2/self.n_test_phases)
        # Unwrapping fourfold phase keeps diffusion continuous so long as
        # successive estimates don't jump by more than pi/4.
        return np.unwrap(4*phase_wrapped)/4.0

    def recover(self, received: SampledSymbols) -> CarrierPhaseResult:
        """Return estimated phase and symbol-rate derotated measurements."""
        phase = self.estimate(received)
        corrected = SampledSymbols(received.samples*np.exp(-1j*phase),
                                   received.symbol_rate, received.times_s,
                                   unit=received.unit)
        return CarrierPhaseResult(phase, corrected, self.method)
