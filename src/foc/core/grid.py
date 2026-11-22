"""Common time/frequency grid for the optical communication simulator.

All sampled electrical and optical signals use one SimulationGrid.
Bit and symbol sequences do not use this grid: their lengths and rates belong
to the transmitter, and may differ among WDM channels.
"""

from dataclasses import dataclass
from functools import cached_property
import math
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class SimulationGrid:
    """Uniform sampling grid.

    Parameters
    ----------
    fs : float
        Sampling frequency [Hz].
    N : int
        Number of time samples, restricted here to a power of two >= 2.
    optical_reference_frequency_hz : float or None
        Absolute optical reference frequency [Hz] shared by optical channels.
        None preserves legacy simulations; components that need h*nu must
        require an explicit, positive value.

    Conventions
    -----------
    t[n] = n/fs, n = 0,...,N-1 (no duplicate endpoint)
    f[k] = np.fft.fftfreq(N, 1/fs), matching np.fft.fft ordering
    N samples represent the interval [0, T) with T = N/fs.
    """

    fs: float
    N: int
    optical_reference_frequency_hz: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.fs, (bool, np.bool_)) or not isinstance(self.fs, Real):
            raise TypeError("fs must be a real number in Hz.")
        if not math.isfinite(self.fs) or self.fs <= 0:
            raise ValueError("fs must be finite and strictly positive.")
        if isinstance(self.N, (bool, np.bool_)) or not isinstance(self.N, Integral):
            raise TypeError("N must be an integer power of two.")
        if self.N < 2 or (self.N & (self.N - 1)) != 0:
            raise ValueError("N must be a power of two (N >= 2).")
        object.__setattr__(self, "fs", float(self.fs))
        object.__setattr__(self, "N", int(self.N))
        reference = self.optical_reference_frequency_hz
        if reference is not None:
            if isinstance(reference, (bool, np.bool_)) or not isinstance(reference, Real):
                raise TypeError("optical_reference_frequency_hz must be a real number in Hz or None.")
            if not math.isfinite(reference) or reference <= 0:
                raise ValueError("optical_reference_frequency_hz must be finite and positive.")
            object.__setattr__(self, "optical_reference_frequency_hz", float(reference))

    @property
    def dt(self) -> float:
        """Sampling interval [s]."""
        return 1.0 / self.fs

    @property
    def T(self) -> float:
        """Total time window [s]."""
        return self.N / self.fs

    @property
    def df(self) -> float:
        """Frequency-bin spacing [Hz]."""
        return self.fs / self.N

    @cached_property
    def t(self) -> np.ndarray:
        """Unshifted time axis [s]."""
        values = np.arange(self.N, dtype=float) * self.dt
        values.flags.writeable = False
        return values

    @cached_property
    def f(self) -> np.ndarray:
        """FFT-order frequency axis [Hz]."""
        values = np.fft.fftfreq(self.N) * self.fs
        values.flags.writeable = False
        return values

    @cached_property
    def omega(self) -> np.ndarray:
        """FFT-order angular-frequency axis [rad/s], useful for the SSFM."""
        values = 2.0 * np.pi * self.f
        values.flags.writeable = False
        return values
