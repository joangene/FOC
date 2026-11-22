from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from ..core.signals import OpticalSignal


@dataclass(frozen=True, eq=False)
class OpticalSpectrum:
    """OSA measurements at swept relative optical frequencies.

    frequencies_hz: center frequencies in Hz relative to simulation reference.
    power_w: time-averaged power [W] after a unit-peak optical RBW filter.
    For broadband signals this is power per RBW, not a spectral density.
    """
    frequencies_hz: np.ndarray
    power_w: np.ndarray
    rbw_hz: float

    def __post_init__(self) -> None:
        f = np.array(self.frequencies_hz, dtype=float, copy=True)
        p = np.array(self.power_w, dtype=float, copy=True)
        if f.ndim != 1 or p.shape != f.shape or f.size < 2:
            raise ValueError("frequencies_hz and power_w must be 1-D arrays of equal length >= 2.")
        if not np.all(np.isfinite(f)) or not np.all(np.isfinite(p)) or np.any(p < 0):
            raise ValueError("Invalid frequencies or power values.")
        f.flags.writeable = False
        p.flags.writeable = False
        object.__setattr__(self, "frequencies_hz", f)
        object.__setattr__(self, "power_w", p)

    @property
    def power_dbm(self) -> np.ndarray:
        """Absolute measured optical power in dBm (minus infinity if zero)."""
        with np.errstate(divide="ignore"):
            return 10.0 * np.log10(self.power_w / 1e-3)

    @property
    def equivalent_noise_bandwidth_hz(self) -> float:
        """Integral of the unit-peak Gaussian filter (W/Hz -> W)."""
        return self.rbw_hz * math.sqrt(math.pi / (4 * math.log(2)))

    def plot(self, ax=None, *, label=None):
        """Plot OSA-measured absolute power versus relative optical frequency."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        ax.plot(self.frequencies_hz / 1e9, self.power_dbm, label=label)
        ax.set(xlabel="Relative optical frequency (GHz)", ylabel="Power (dBm)")
        if label is not None:
            ax.legend()
        return ax


@dataclass(frozen=True)
class OSA:
    """Ideal optical spectrum analyzer with Gaussian, -3 dB power RBW.

    The filter has unit transmission at its center. A swept measurement
    integrates the *power* spectrum against that filter, yielding watts.
    Spectral analysis uses the finite periodic FFT record without windowing.
    """
    rbw: float  # -3 dB full width (Hz)
    center: float = 0.0
    span: float = 200e9
    points: int = 1001

    def __post_init__(self) -> None:
        for name in ("rbw", "center", "span"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real frequency in Hz.")
            if name != "center" and value <= 0:
                raise ValueError(f"{name} must be strictly positive.")
            object.__setattr__(self, name, float(value))
        if isinstance(self.points, (bool, np.bool_)) or not isinstance(self.points, Integral) or self.points < 2:
            raise ValueError("points must be an integer >= 2.")
        object.__setattr__(self, "points", int(self.points))

    def measure(self, signal: OpticalSignal) -> OpticalSpectrum:
        """Measure optical power in W at a frequency sweep set by center/span.

        Uses P_k=|FFT(A)[k]|^2/N^2 [W] (Parseval), followed by
        P_OSA(f0) = sum_k P_k exp(-4 ln(2)*((f_k-f0)/rbw)^2).
        """
        if not isinstance(signal, OpticalSignal):
            raise TypeError("OSA accepts OpticalSignal only.")
        grid = signal.grid
        if abs(self.center) + self.span / 2 > grid.fs / 2 * (1 + 1e-12):
            raise ValueError("The OSA sweep must stay within the Nyquist frequency span of the grid.")
        centers = np.linspace(self.center - self.span / 2, self.center + self.span / 2, self.points)
        fft_power = np.abs(np.fft.fft(signal.samples) / grid.N) ** 2
        frequencies = grid.f
        power = np.empty(self.points, dtype=float)
        # Rows are sweeps, columns are the actual FFT bins; chunk to bound RAM.
        for i in range(0, self.points, 128):
            cs = centers[i : i + 128]
            response = np.exp(-4 * math.log(2) * ((frequencies[None, :] - cs[:, None]) / self.rbw) ** 2)
            power[i : i + len(cs)] = response @ fft_power
        return OpticalSpectrum(centers, power, self.rbw)
