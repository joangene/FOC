"""Gaussian shot and input-referred electronic noise for a coherent receiver.

The ideal 90-degree hybrid puts one quarter of the combined optical field
power into each of four photodiodes. For either balanced I or Q pair:

    I_plus + I_minus = responsivity * (P_signal + P_LO) / 2
    S_shot^(1) = 2*q*(I_plus + I_minus)  [A**2/Hz]

The two photodiodes' *noise variances add* when their currents are subtracted.
Thermal/electronic noise is specified as an equivalent differential input
current density in A/sqrt(Hz), not as a resistor derived from TIA gain.

Both sources are independent, Gaussian and white within the sampled Nyquist
band. With sampling rate fs, the variance of an unfiltered current sample is
S^(1)*fs/2. A subsequent LPF reduces this variance; the statistics method
can predict that reduction without drawing random samples.

This component is a deliberately simple *electrical* receiver model. ASE is
optical field noise generated upstream, not a third noise source here.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from ..core.grid import SimulationGrid
from ..core.signals import ElectricalSignal, OpticalSignal
from .electrical_low_pass_filter import ElectricalLowPassFilter


ELECTRON_CHARGE_C = 1.602176634e-19  # SI: exact elementary charge, coulombs


def _positive_responsivity(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("responsivity must be a real scalar in A/W.")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("responsivity must be finite and strictly positive.")
    return float(value)


@dataclass(frozen=True, eq=False)
class ReceiverNoiseStatistics:
    """One-sided *balanced-current* PSD and its sampled/filter-equivalent variance.

    shot_psd_a2_per_hz is a per-time-sample array. The ideal I and Q balanced
    detector pairs have the same shot PSD, even when their mean currents differ.
    thermal_psd_a2_per_hz is a constant per I/Q differential electrical branch.
    """

    grid: SimulationGrid
    shot_psd_a2_per_hz: np.ndarray
    thermal_psd_a2_per_hz: float

    def __post_init__(self) -> None:
        shot = np.array(self.shot_psd_a2_per_hz, dtype=float, copy=True)
        if shot.shape != (self.grid.N,) or np.any(~np.isfinite(shot)) or np.any(shot < 0):
            raise ValueError("shot PSD must be a nonnegative array of grid.N samples.")
        if not math.isfinite(self.thermal_psd_a2_per_hz) or self.thermal_psd_a2_per_hz < 0:
            raise ValueError("thermal PSD must be finite and nonnegative.")
        shot.flags.writeable = False
        object.__setattr__(self, "shot_psd_a2_per_hz", shot)

    @property
    def total_psd_a2_per_hz(self) -> np.ndarray:
        """Instantaneous one-sided white-noise PSD [A**2/Hz]."""
        total = self.shot_psd_a2_per_hz + self.thermal_psd_a2_per_hz
        total.flags.writeable = False
        return total

    @property
    def sample_variance_a2(self) -> np.ndarray:
        """Unfiltered variance of each sampled balanced current [A**2]."""
        variance = self.total_psd_a2_per_hz * (self.grid.fs / 2)
        variance.flags.writeable = False
        return variance

    def voltage_variance(
        self, *, transimpedance_ohm: float = 1.0,
        lpf: ElectricalLowPassFilter | None = None,
    ) -> np.ndarray:
        """Predict output variance [V**2] after a memoryless TIA and optional LPF.

        The LPF uses the same periodic FFT transfer function as the FOC filter.
        The convolution of the *input variance* with squared impulse response
        accounts even for signal-dependent (time-varying) shot noise.
        Only marginal per-sample variances are returned, not noise covariance
        between distinct output samples.
        """
        if isinstance(transimpedance_ohm, (bool, np.bool_)) or not isinstance(
            transimpedance_ohm, Real
        ):
            raise TypeError("transimpedance_ohm must be a real number.")
        if not math.isfinite(transimpedance_ohm) or transimpedance_ohm <= 0:
            raise ValueError("transimpedance_ohm must be finite and positive.")
        variance = self.sample_variance_a2
        if lpf is not None:
            if not isinstance(lpf, ElectricalLowPassFilter):
                raise TypeError("lpf must be an ElectricalLowPassFilter or None.")
            h = np.fft.irfft(lpf.frequency_response(self.grid), n=self.grid.N)
            variance = np.fft.irfft(
                np.fft.rfft(variance) * np.fft.rfft(h * h), n=self.grid.N
            )
            # Floating-point FFT error can create tiny negative roundoff.
            variance = np.maximum(variance, 0.0)
        result = (float(transimpedance_ohm) ** 2) * variance
        result.flags.writeable = False
        return result


class ReceiverNoise:
    """Shot and thermal receiver noise, with a shared physical statistics model.

    Parameters
    ----------
    shot_noise : bool, default True
        Include Gaussian shot noise of both balanced photodiode pairs.
    thermal_noise_density_a_per_sqrt_hz : float, default 0.0
        Equivalent *input-referred* white electronic noise current density
        for each differential I/Q branch [A/sqrt(Hz)]. Zero disables it.
        No Johnson resistance is inferred from the TIA transimpedance gain.
    seed : int or None
        Nonnegative seed for a reproducible sequence of noise realizations.

    Methods
    -------
    statistics(signal, lo, *, responsivity)
        Theoretical one-sided PSD and sample variances without random draws.
    generate(signal, lo, *, responsivity)
        Two independent real current-noise ElectricalSignal objects [A],
        to add to the *noiseless* balanced outputs before TIA and LPF.
    """

    def __init__(
        self, *, shot_noise: bool = True,
        thermal_noise_density_a_per_sqrt_hz: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if not isinstance(shot_noise, (bool, np.bool_)):
            raise TypeError("shot_noise must be a bool.")
        density = thermal_noise_density_a_per_sqrt_hz
        if isinstance(density, (bool, np.bool_)) or not isinstance(density, Real):
            raise TypeError("thermal_noise_density_a_per_sqrt_hz must be real.")
        if not math.isfinite(density) or density < 0:
            raise ValueError("thermal_noise_density_a_per_sqrt_hz must be finite and nonnegative.")
        if seed is not None and (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, Integral) or seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer or None.")
        self.shot_noise = bool(shot_noise)
        self.thermal_noise_density_a_per_sqrt_hz = float(density)
        self.seed = None if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)

    def statistics(
        self, signal: OpticalSignal, lo: OpticalSignal, *, responsivity: float,
    ) -> ReceiverNoiseStatistics:
        """Return independent shot/thermal PSD contributions at balanced outputs."""
        if not isinstance(signal, OpticalSignal):
            raise TypeError("signal must be an OpticalSignal.")
        if not isinstance(lo, OpticalSignal):
            raise TypeError("lo must be an OpticalSignal.")
        if signal.grid != lo.grid:
            raise ValueError("signal and LO must share the same SimulationGrid.")
        r = _positive_responsivity(responsivity)
        if self.shot_noise:
            # This is 2*q*(I_plus + I_minus), for *either* ideal hybrid pair.
            shot_psd = ELECTRON_CHARGE_C * r * (signal.power + lo.power)
        else:
            shot_psd = np.zeros(signal.grid.N, dtype=float)
        thermal_psd = self.thermal_noise_density_a_per_sqrt_hz ** 2
        return ReceiverNoiseStatistics(signal.grid, shot_psd, thermal_psd)

    def generate(
        self, signal: OpticalSignal, lo: OpticalSignal, *, responsivity: float,
    ) -> tuple[ElectricalSignal, ElectricalSignal]:
        """Draw independent I/Q zero-mean Gaussian current-noise waveforms [A]."""
        stats = self.statistics(signal, lo, responsivity=responsivity)
        grid = signal.grid
        noise_i = np.zeros(grid.N, dtype=float)
        noise_q = np.zeros(grid.N, dtype=float)
        if self.shot_noise:
            std_shot = np.sqrt(stats.shot_psd_a2_per_hz * (grid.fs / 2))
            noise_i += std_shot * self._rng.standard_normal(grid.N)
            noise_q += std_shot * self._rng.standard_normal(grid.N)
        if self.thermal_noise_density_a_per_sqrt_hz > 0:
            std_thermal = self.thermal_noise_density_a_per_sqrt_hz * math.sqrt(grid.fs / 2)
            noise_i += std_thermal * self._rng.standard_normal(grid.N)
            noise_q += std_thermal * self._rng.standard_normal(grid.N)
        return (ElectricalSignal(noise_i, grid, unit="A"),
                ElectricalSignal(noise_q, grid, unit="A"))
