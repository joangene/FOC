"""Input-referred I/Q noise budget for an ideal balanced coherent receiver.

The model deliberately separates (1) signal-only optical samples from
(2) *unmaterialized* broad-band ASE statistics. It uses the exact current
normalization of CoherentFrontend and the one-sided differential-current shot
noise PSD of ReceiverNoise. ASE from BOTH polarizations contributes to shot;
only the LO-aligned polarization contributes to LO-ASE beating.

All variances are for ONE balanced I or Q branch AFTER the optional electrical
LPF, BEFORE TIA. Shot noise due to stochastic ASE intensity is modeled by its
mean photocurrent (Gaussian/white shot approximation). A constant complex LO
at the grid's optical reference frequency is required when ASE is present.

This is a *waveform* SNR (average desired I+jQ power divided by I+Q noise
power), NOT decision-sample SNR, EVM, or a BER predictor in the presence of ISI.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from ..components.coherent_frontend import CoherentFrontend
from ..components.electrical_low_pass_filter import ElectricalLowPassFilter
from ..components.receiver_noise import (
    ELECTRON_CHARGE_C, ReceiverNoise, ReceiverNoiseStatistics,
)
from ..components.tia import TIA
from ..core.optical_noise import OpticalNoise
from ..core.spectral_noise import SpectralOpticalNoise, OpticalNoiseLike
from ..core.signals import ElectricalSignal, OpticalSignal


def _positive(name: str, value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar.")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return float(value)


@dataclass(frozen=True)
class NoiseBudget:
    """Time-averaged, per-I/Q-branch noise variances in A**2 after the LPF.

    ``signal_current_power_a2`` is the time-average of I**2+Q**2 of the
    *deterministic* signal AFTER the same electrical LPF. The two-branch noise
    power equals ``2 * total_variance_a2``. Variances assume equal filters in
    I and Q, no receiver imbalance, and a statistical (unrealized) ASE field.
    ``dominant_source`` identifies the largest *variance contribution*, not a
    signal distortion, and does not imply the receiver is quantum limited.
    """

    thermal_variance_a2: float
    shot_lo_variance_a2: float
    shot_signal_variance_a2: float
    shot_ase_variance_a2: float
    lo_ase_variance_a2: float
    signal_current_power_a2: float
    optical_signal_power_w: float
    optical_ase_power_w: float
    lo_power_w: float
    osnr_linear: float
    electrical_equivalent_bandwidth_hz: float

    @property
    def shot_variance_a2(self) -> float:
        return self.shot_lo_variance_a2 + self.shot_signal_variance_a2 + self.shot_ase_variance_a2

    @property
    def total_variance_a2(self) -> float:
        return self.thermal_variance_a2 + self.shot_variance_a2 + self.lo_ase_variance_a2

    @property
    def waveform_snr_linear(self) -> float:
        """Average desired complex-current power / (var I + var Q)."""
        noise = 2 * self.total_variance_a2
        return self.signal_current_power_a2 / noise if noise else math.inf

    @property
    def contributions(self) -> dict[str, float]:
        """Independent, per-quadrature variance contributions in A**2."""
        return {
            "thermal": self.thermal_variance_a2,
            "shot_lo": self.shot_lo_variance_a2,
            "shot_signal": self.shot_signal_variance_a2,
            "shot_ase": self.shot_ase_variance_a2,
            "lo_ase": self.lo_ase_variance_a2,
        }

    @property
    def regime_contributions(self) -> dict[str, float]:
        """Independent physical noise families, grouping all shot origins."""
        return {
            "thermal": self.thermal_variance_a2,
            "shot": self.shot_variance_a2,
            "lo_ase": self.lo_ase_variance_a2,
        }

    @property
    def dominant_source(self) -> str:
        parts = self.regime_contributions
        return max(parts, key=parts.get) if self.total_variance_a2 else "none"

    @property
    def regime_fractions(self) -> dict[str, float]:
        parts = self.regime_contributions
        return {k: v / self.total_variance_a2 for k, v in parts.items()} if self.total_variance_a2 else {k: 0.0 for k in parts}

    @property
    def source_fractions(self) -> dict[str, float]:
        return {k: v / self.total_variance_a2 for k, v in self.contributions.items()} if self.total_variance_a2 else {k: 0.0 for k in self.contributions}


class NoiseBudgetAnalyzer:
    """A diagnostic instrument built around the existing SP coherent frontend.

    Parameters
    ----------
    responsivity_a_per_w
        Identical responsivity of four ideal hybrid photodiodes [A/W].
    receiver_noise
        ReceiverNoise configuration. Default is shot ON and thermal OFF.
    lpf
        Optional common ElectricalLowPassFilter for both I/Q branches.
    transimpedance_ohm
        TIA gain, used by Monte Carlo ``sample_voltages``. It cancels from
        the SNR and per-current noise budget; no electronics noise is inferred
        from the TIA resistance.

    Methods
    -------
    analyze(signal, lo, *, optical_noise=None)
        ``signal`` must be the *noise-free*, already-gain-scaled field from
        ``EDFA.amplify(..., mode='statistical').signal``. ``optical_noise``
        must be the matching UNREALIZED ``EDFAOutput.noise``. Do not supply
        an ``EDFAOutput.materialize()`` field with statistical ASE again.
    sample_voltages(signal, lo, *, optical_noise=None, seed=None)
        One Monte Carlo realization with independent sampled in-band LO-ASE,
        broadband shot from the MEAN ASE power (both polarizations), and
        thermal noise, with the same TIA/LPF as ``analyze``.
    """

    def __init__(
        self, *, responsivity_a_per_w: float = 1.0,
        receiver_noise: ReceiverNoise | None = None,
        lpf: ElectricalLowPassFilter | None = None,
        transimpedance_ohm: float = 1.0,
    ) -> None:
        self.responsivity_a_per_w = _positive("responsivity_a_per_w", responsivity_a_per_w)
        if receiver_noise is not None and not isinstance(receiver_noise, ReceiverNoise):
            raise TypeError("receiver_noise must be a ReceiverNoise or None.")
        if lpf is not None and not isinstance(lpf, ElectricalLowPassFilter):
            raise TypeError("lpf must be an ElectricalLowPassFilter or None.")
        self.receiver_noise = ReceiverNoise() if receiver_noise is None else receiver_noise
        self.lpf = lpf
        self.transimpedance_ohm = _positive("transimpedance_ohm", transimpedance_ohm)
        self.frontend = CoherentFrontend(self.responsivity_a_per_w)
        self.tia = TIA(self.transimpedance_ohm)

    @staticmethod
    def _check_inputs(signal: OpticalSignal, lo: OpticalSignal, optical_noise: OpticalNoiseLike | None) -> None:
        if not isinstance(signal, OpticalSignal) or not isinstance(lo, OpticalSignal):
            raise TypeError("signal and lo must both be OpticalSignal objects.")
        if signal.grid != lo.grid:
            raise ValueError("signal and LO must share the same SimulationGrid.")
        if optical_noise is not None:
            if not isinstance(optical_noise, (OpticalNoise, SpectralOpticalNoise)):
                raise TypeError("optical_noise must be an OpticalNoise, SpectralOpticalNoise or None.")
            if optical_noise.total_power_w > 0:
                # The present LO-ASE variance integrates an ASE PSD against the
                # electrical filter about the grid optical reference frequency.
                # A rotating/noisy LO shifts the beat spectrum and needs a
                # generalized frequency-aware integration.
                lo_samples = lo.samples
                if np.max(np.abs(lo_samples - lo_samples[0])) > 1e-10 * max(abs(lo_samples[0]), 1e-30):
                    raise ValueError("With ASE, the analyzer requires a constant complex LO at the optical reference frequency.")
        if not np.isfinite(signal.average_power) or not np.isfinite(lo.average_power):
            raise ValueError("Signal and LO powers must be finite.")

    def _lpf_current(self, current: ElectricalSignal) -> np.ndarray:
        """Filter a current waveform using the same frequency response as LPF."""
        if self.lpf is None:
            return current.samples
        # LPF takes volts. Unit conversion with a 1-ohm gain changes numerical
        # values only; this retains exactly the LPF implementation and phase.
        as_voltage = ElectricalSignal(current.samples, current.grid, unit="V")
        return self.lpf.filter(as_voltage).samples

    def _branch_variance(self, signal: OpticalSignal, psd_shot: np.ndarray, thermal_psd: float = 0.0) -> float:
        stats = ReceiverNoiseStatistics(signal.grid, psd_shot, thermal_psd)
        return float(np.mean(stats.voltage_variance(lpf=self.lpf)))

    def _equivalent_bandwidth(self, signal: OpticalSignal) -> float:
        # One-sided white-noise equivalent bandwidth for a real current branch.
        grid = signal.grid
        if self.lpf is None:
            return grid.fs / 2
        positive = self.lpf.frequency_response(grid)
        # np.fft.irfft generates the exact real periodic impulse response.
        h = np.fft.irfft(positive, n=grid.N)
        return (grid.fs / 2) * float(np.sum(h * h))

    def analyze(
        self, signal: OpticalSignal, lo: OpticalSignal, *,
        optical_noise: OpticalNoiseLike | None = None,
        reference_bandwidth_hz: float = 12.5e9,
    ) -> NoiseBudget:
        """Calculate analytically separated I/Q variances and waveform SNR.

        The optical ASE power entering the shot term spans its ENTIRE modeled
        physical bandwidth, not merely the simulation grid's fs. The LO-ASE
        variance uses the part of the ASE PSD resolved by the electrical
        frequency response and includes only the LO-aligned polarization.
        """
        self._check_inputs(signal, lo, optical_noise)
        rbw = _positive("reference_bandwidth_hz", reference_bandwidth_hz)
        grid = signal.grid
        r = self.responsivity_a_per_w
        q = ELECTRON_CHARGE_C
        p_ase = 0.0 if optical_noise is None else optical_noise.total_power_w
        # Reuse ReceiverNoiseStatistics filter-variance path, including periodic
        # convolution of time-varying signal-dependent shot variance.
        zero = np.zeros(grid.N, dtype=float)
        if self.receiver_noise.shot_noise:
            shot_lo = self._branch_variance(signal, q * r * lo.power)
            shot_signal = self._branch_variance(signal, q * r * signal.power)
            shot_ase = self._branch_variance(signal, np.full(grid.N, q * r * p_ase))
        else:
            shot_lo = shot_signal = shot_ase = 0.0
        thermal = self._branch_variance(
            signal, zero, self.receiver_noise.thermal_noise_density_a_per_sqrt_hz ** 2
        )
        if optical_noise is None or optical_noise.total_power_w == 0:
            lo_ase = 0.0
            osnr = math.inf
        else:
            response = None if self.lpf is None else self.lpf.frequency_response(grid)
            lo_ase = optical_noise.coherent_current_variance(
                grid, lo_power_w=lo.average_power,
                responsivity_a_per_w=r, electrical_response=response,
            )
            osnr = (optical_noise.osnr(
                signal.average_power, reference_bandwidth_hz=rbw
            ) if signal.average_power > 0 else 0.0)
        i, q_current = self.frontend.detect(signal, lo)
        filtered_i = self._lpf_current(i)
        filtered_q = self._lpf_current(q_current)
        signal_p = float(np.mean(filtered_i**2 + filtered_q**2))
        return NoiseBudget(
            thermal_variance_a2=thermal,
            shot_lo_variance_a2=shot_lo,
            shot_signal_variance_a2=shot_signal,
            shot_ase_variance_a2=shot_ase,
            lo_ase_variance_a2=lo_ase,
            signal_current_power_a2=signal_p,
            optical_signal_power_w=signal.average_power,
            optical_ase_power_w=p_ase,
            lo_power_w=lo.average_power,
            osnr_linear=osnr,
            electrical_equivalent_bandwidth_hz=self._equivalent_bandwidth(signal),
        )

    def sample_voltages(
        self, signal: OpticalSignal, lo: OpticalSignal, *,
        optical_noise: OpticalNoiseLike | None = None,
        seed: int | None = None,
    ) -> tuple[ElectricalSignal, ElectricalSignal]:
        """Generate one Monte Carlo I/Q voltage realization, filtering both.

        Unlike EDFAOutput.materialize, this method retains the *statistical*
        ASE separately for broadband shot-power accounting. Materialized ASE
        occupies only resolvable optical FFT bins; no out-of-band ASE is
        aliased into LO-ASE. Receiver shot fluctuations are independent
        Gaussian samples with conditional mean ASE power (not instantaneous
        sampled ASE intensity), a standard high-LO approximation.
        """
        self._check_inputs(signal, lo, optical_noise)
        if seed is not None and (
            isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer or None.")
        rng = np.random.default_rng(None if seed is None else int(seed))
        grid = signal.grid
        if optical_noise is not None and optical_noise.total_power_w > 0:
            drawn = optical_noise.sample(grid, seed=int(rng.integers(0, 2**63 - 1)))
            assert isinstance(drawn, OpticalSignal)
            noisy_signal = OpticalSignal(signal.samples + drawn.samples, grid)
            p_ase = optical_noise.total_power_w
        else:
            noisy_signal = signal
            p_ase = 0.0
        i, q = self.frontend.detect(noisy_signal, lo)
        variance = np.full(grid.N, self.receiver_noise.thermal_noise_density_a_per_sqrt_hz ** 2 * grid.fs / 2)
        if self.receiver_noise.shot_noise:
            variance += ELECTRON_CHARGE_C * self.responsivity_a_per_w * (
                lo.power + signal.power + p_ase
            ) * grid.fs / 2
        std = np.sqrt(variance)
        current_i = ElectricalSignal(i.samples + std * rng.standard_normal(grid.N), grid, "A")
        current_q = ElectricalSignal(q.samples + std * rng.standard_normal(grid.N), grid, "A")
        voltage_i = self.tia.amplify(current_i)
        voltage_q = self.tia.amplify(current_q)
        if self.lpf is None:
            return voltage_i, voltage_q
        return self.lpf.filter(voltage_i), self.lpf.filter(voltage_q)
