"""Finite-tap, single-polarization electrical chromatic-dispersion compensator.

Savory's 2008 time-domain Fresnel FIR (second-order dispersion only),
adapted to the explicit FFT/field-sign convention used by FOC.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from ..core.grid import SimulationGrid
from ..core.signals import ElectricalSignal


@dataclass(frozen=True)
class CDCompensator:
    """Compensate accumulated beta2 dispersion with a finite complex FIR.

    Parameters
    ----------
    length_km : float
        Nonnegative length of the dispersive link [km].
    beta2_ps2_per_km : float
        Signed coefficient to *undo* [ps^2/km], using the same sign as
        the preceding ChromaticDispersion component (do NOT negate it).
    n_taps : int or None, default None
        Positive odd FIR length. If None, use the full-band upper-bound
        length from Savory (2008), rounded to the nearest lower odd integer:
        2 * floor(abs(rho) / 2) + 1, where
        rho = 2*pi*beta2*L / dt**2 (all units converted to seconds).
        This upper bound is often more than needed for bandlimited signals.
    kaiser_beta : float, default 0
        Optional Kaiser-window parameter; 0 means rectangular truncation.
        Windowing changes gain and ripple: it is not gain-normalized here.

    Notes
    -----
    With FOC's convention H_CD(omega) = exp(-j beta2 L omega**2/2),
    the inverse *continuous-time* impulse response is sampled as

      h[k] = exp(+j*sign(rho)*pi/4) / sqrt(abs(rho))
             * exp(-j*pi*k**2/rho),   k = -(N-1)/2, ..., +(N-1)/2.

    The constant Fresnel phase is needed to match the complex I/Q output.
    The expression is a *sampled* chirp. For dispersion so small that the
    full-band length is one tap, we deliberately use the identity filter;
    the finite-tap approximation cannot resolve that tiny dispersive phase.

    The filter uses linear (not circular) convolution and returns samples
    aligned to the original grid, subtracting the FIR's known (N-1)/2 sample
    latency. This is a buffered, zero-delay *simulation convention*: a causal
    implementation would retain that latency. Boundary samples are affected
    by zero padding and should be excluded from BER/EVM comparisons.

    The component operates on the complex electrical baseband I+jQ; it does
    not modify optical power or generate noise. It does NOT correct beta3,
    nonlinear propagation, sampling-clock or laser phase/frequency errors.
    """

    length_km: float
    beta2_ps2_per_km: float
    n_taps: int | None = None
    kaiser_beta: float = 0.0

    def __post_init__(self) -> None:
        for name in ("length_km", "beta2_ps2_per_km", "kaiser_beta"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real scalar.")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, float(value))
        if self.length_km < 0:
            raise ValueError("length_km must be nonnegative.")
        if self.kaiser_beta < 0:
            raise ValueError("kaiser_beta must be nonnegative.")
        if self.n_taps is not None:
            if isinstance(self.n_taps, (bool, np.bool_)) or not isinstance(self.n_taps, Integral):
                raise TypeError("n_taps must be a positive odd integer or None.")
            if self.n_taps < 1 or self.n_taps % 2 != 1:
                raise ValueError("n_taps must be a positive odd integer.")
            object.__setattr__(self, "n_taps", int(self.n_taps))

    def _rho(self, grid: SimulationGrid) -> float:
        if not isinstance(grid, SimulationGrid):
            raise TypeError("grid must be a SimulationGrid.")
        return 2.0 * math.pi * self.beta2_ps2_per_km * self.length_km * 1e-24 / (grid.dt**2)

    def recommended_n_taps(self, grid: SimulationGrid) -> int:
        """Odd, full-Nyquist-band Savory upper-bound tap count (>= 1)."""
        rho = self._rho(grid)
        if not math.isfinite(rho):
            raise ValueError("Accumulated dispersion is too large for this sampling grid.")
        return 2 * math.floor(abs(rho) / 2.0) + 1

    def taps(self, grid: SimulationGrid) -> np.ndarray:
        """Read-only, centered complex FIR coefficients for the given ADC grid."""
        rho = self._rho(grid)
        if not math.isfinite(rho):
            raise ValueError("Accumulated dispersion is too large for this sampling grid.")
        count = self.n_taps if self.n_taps is not None else self.recommended_n_taps(grid)
        if count > grid.N:
            raise ValueError("FIR taps exceed grid.N: use a longer sampled frame or fewer taps.")
        if count == 1 or rho == 0.0:
            coeffs = np.zeros(count, dtype=np.complex128)
            coeffs[count // 2] = 1.0
        else:
            indices = np.arange(count, dtype=float) - count // 2
            coeffs = (np.exp(1j * math.copysign(math.pi / 4, rho))
                      / math.sqrt(abs(rho))
                      * np.exp(-1j * math.pi * indices**2 / rho))
            if self.kaiser_beta:
                coeffs *= np.kaiser(count, self.kaiser_beta)
        coeffs.flags.writeable = False
        return coeffs

    def compensate(
        self, i: ElectricalSignal, q: ElectricalSignal,
    ) -> tuple[ElectricalSignal, ElectricalSignal]:
        """Return CD-compensated I and Q with unchanged units and grid.

        Linear convolution avoids circular boundary wrapping; FIR group delay
        is removed by centering the convolution result. The discarded edges
        must not be used for BER/EVM measurements.
        """
        if not isinstance(i, ElectricalSignal) or not isinstance(q, ElectricalSignal):
            raise TypeError("compensate requires two ElectricalSignal objects (I and Q).")
        if i.grid != q.grid:
            raise ValueError("I and Q must share the same SimulationGrid.")
        if i.unit != q.unit:
            raise ValueError("I and Q must have identical units.")
        h = self.taps(i.grid)
        x = i.samples + 1j * q.samples
        if h.size == 1 or self.length_km == 0.0 or self.beta2_ps2_per_km == 0.0:
            y = x.copy()
        else:
            # Linear convolution via FFT (NumPy-only dependency).
            length = x.size + h.size - 1
            fft_len = 1 << (length - 1).bit_length()
            full = np.fft.ifft(np.fft.fft(x, fft_len) * np.fft.fft(h, fft_len))
            center = h.size // 2
            y = full[center:center + x.size]
        return (ElectricalSignal(y.real, i.grid, unit=i.unit),
                ElectricalSignal(y.imag, i.grid, unit=i.unit))
