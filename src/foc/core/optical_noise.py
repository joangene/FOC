"""Flat-band ASE statistics in a common optical reference frame.

A power spectral density is *per polarization*, in W/Hz, and is defined
on the complex optical envelope frequency axis relative to the shared
absolute optical reference. A flat physical bandwidth is distinct from the
sampled Nyquist bandwidth. No optical-noise realization is stored here.

The two orthogonal polarization noise processes are independent circular
complex Gaussian processes with identical PSD. The representation remains
statistical until :meth:`sample` is explicitly invoked.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Literal

import numpy as np

from .grid import SimulationGrid
from .signals import OpticalSignal
from .jones import JonesOpticalSignal


def _scalar(name: str, value: float, *, strictly_positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    if not math.isfinite(value) or (value <= 0 if strictly_positive else value < 0):
        qualifier = "positive" if strictly_positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {qualifier}.")
    return float(value)


@dataclass(frozen=True)
class OpticalNoise:
    """Unpolarized Gaussian ASE with a flat PSD over one optical frequency band.

    Parameters
    ----------
    psd_per_pol_w_per_hz : float
        Two-sided PSD of the *complex envelope in each polarization* [W/Hz].
        There is no factor of two in this per-polarization quantity.
    bandwidth_hz : float
        Total optical frequency support [Hz], not electrical bandwidth or RBW.
    center_offset_hz : float, default 0
        Center of the noise band relative to ``grid.optical_reference_frequency_hz``.

    Notes
    -----
    The full physical noise power across both polarizations is
    ``2 * psd_per_pol_w_per_hz * bandwidth_hz``.
    A single-polarization realization includes only one of the two components.
    """

    psd_per_pol_w_per_hz: float
    bandwidth_hz: float
    center_offset_hz: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "psd_per_pol_w_per_hz", _scalar(
            "psd_per_pol_w_per_hz", self.psd_per_pol_w_per_hz
        ))
        object.__setattr__(self, "bandwidth_hz", _scalar(
            "bandwidth_hz", self.bandwidth_hz, strictly_positive=True
        ))
        center = self.center_offset_hz
        if isinstance(center, (bool, np.bool_)) or not isinstance(center, Real):
            raise TypeError("center_offset_hz must be real.")
        if not math.isfinite(center):
            raise ValueError("center_offset_hz must be finite.")
        object.__setattr__(self, "center_offset_hz", float(center))

    @property
    def total_power_w(self) -> float:
        """ASE power integrated over the full physical band, both polarizations."""
        return 2.0 * self.psd_per_pol_w_per_hz * self.bandwidth_hz

    def _support_overlap(self, bandwidth_hz: float, center_offset_hz: float) -> float:
        a0 = self.center_offset_hz - self.bandwidth_hz / 2.0
        a1 = self.center_offset_hz + self.bandwidth_hz / 2.0
        b0 = center_offset_hz - bandwidth_hz / 2.0
        b1 = center_offset_hz + bandwidth_hz / 2.0
        return max(0.0, min(a1, b1) - max(a0, b0))

    def power_in_band(
        self, bandwidth_hz: float, *, center_offset_hz: float = 0.0,
        polarizations: Literal[1, 2] = 2,
    ) -> float:
        """Optical noise power [W] within a specified frequency interval."""
        width = _scalar("bandwidth_hz", bandwidth_hz, strictly_positive=True)
        center = self._finite_center(center_offset_hz)
        if isinstance(polarizations, (bool, np.bool_)) or polarizations not in (1, 2):
            raise ValueError("polarizations must be 1 or 2.")
        return polarizations * self.psd_per_pol_w_per_hz * self._support_overlap(width, center)

    @staticmethod
    def _finite_center(value: float) -> float:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError("center_offset_hz must be a real number.")
        if not math.isfinite(value):
            raise ValueError("center_offset_hz must be finite.")
        return float(value)

    def osnr(
        self, signal_power_w: float, *, reference_bandwidth_hz: float = 12.5e9,
        center_offset_hz: float = 0.0,
    ) -> float:
        """Conventional *linear* OSNR using ASE in both polarizations.

        The full reference band must be covered by this noise representation.
        The input is *signal power only*, excluding accumulated ASE.
        Returns +inf for zero ASE; caller may use 10*log10 for dB.
        """
        power = _scalar("signal_power_w", signal_power_w, strictly_positive=True)
        rbw = _scalar("reference_bandwidth_hz", reference_bandwidth_hz, strictly_positive=True)
        center = self._finite_center(center_offset_hz)
        overlap = self._support_overlap(rbw, center)
        if overlap < rbw * (1.0 - 1e-12):
            raise ValueError("ASE spectrum must cover the complete OSNR reference bandwidth.")
        noise_power = 2.0 * self.psd_per_pol_w_per_hz * rbw
        return power / noise_power if noise_power > 0 else math.inf

    def with_power_gain(self, gain: float) -> "OpticalNoise":
        """Apply a frequency-flat *power* gain, e.g. fiber loss or EDFA gain."""
        power_gain = _scalar("gain", gain)
        return OpticalNoise(self.psd_per_pol_w_per_hz * power_gain,
                            self.bandwidth_hz, self.center_offset_hz)

    def __add__(self, other: "OpticalNoise") -> "OpticalNoise":
        """Accumulate independent Gaussian ASE contributions on identical bands.

        Different bands need a later multi-band representation; silently
        merging them into one flat PSD would be physically incorrect.
        """
        if not isinstance(other, OpticalNoise):
            return NotImplemented
        if self.bandwidth_hz != other.bandwidth_hz or self.center_offset_hz != other.center_offset_hz:
            raise ValueError("ASE bands must match for flat-spectrum accumulation.")
        return OpticalNoise(self.psd_per_pol_w_per_hz + other.psd_per_pol_w_per_hz,
                            self.bandwidth_hz, self.center_offset_hz)

    def _frequency_mask(self, grid: SimulationGrid) -> np.ndarray:
        """FFT bins located inside the optical noise band (no out-of-band aliasing)."""
        if not isinstance(grid, SimulationGrid):
            raise TypeError("grid must be a SimulationGrid.")
        low = self.center_offset_hz - self.bandwidth_hz / 2.0
        high = self.center_offset_hz + self.bandwidth_hz / 2.0
        return (grid.f >= low) & (grid.f < high)

    def sampled_power_w(self, grid: SimulationGrid, *, polarizations: Literal[1, 2] = 1) -> float:
        """Exact expected power of the discrete FFT-bin sampled model [W].

        Equal to N_ASE * df * number_of_represented_bins, per polarization.
        Finite-frame binning can differ by <= ~df from a continuous integral.
        """
        if isinstance(polarizations, (bool, np.bool_)) or polarizations not in (1, 2):
            raise ValueError("polarizations must be 1 or 2.")
        return float(polarizations * self.psd_per_pol_w_per_hz * grid.df *
                     np.count_nonzero(self._frequency_mask(grid)))

    def sample(
        self, grid: SimulationGrid, *, polarization: Literal["single", "dual"] = "single",
        seed: int | None = None,
    ) -> OpticalSignal | JonesOpticalSignal:
        """Draw an independent complex ASE field on the sampled Nyquist band.

        Every included discrete FFT bin is circular Gaussian. A single bin
        contributes PSD * df to mean field power. Noise outside ±fs/2 is
        intentionally NOT aliased into the sampled field. The method has no
        persistent RNG state; the seed reproduces one realization.
        """
        if polarization not in ("single", "dual"):
            raise ValueError("polarization must be 'single' or 'dual'.")
        if seed is not None and (
            isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer or None.")
        mask = self._frequency_mask(grid)
        rng = np.random.default_rng(None if seed is None else int(seed))

        def one() -> OpticalSignal:
            # For full Nyquist occupancy the samples are i.i.d. CN(0, PSD*fs).
            # FFT masking exactly removes unsupported optical frequencies.
            std = math.sqrt(self.psd_per_pol_w_per_hz * grid.fs / 2.0)
            white = std * (rng.standard_normal(grid.N) + 1j * rng.standard_normal(grid.N))
            if not np.all(mask):
                white = np.fft.ifft(np.fft.fft(white) * mask)
            return OpticalSignal(white, grid)

        if polarization == "single":
            return one()
        return JonesOpticalSignal(one(), one())

    def coherent_current_variance(
        self, grid: SimulationGrid, *, lo_power_w: float,
        responsivity_a_per_w: float = 1.0,
        electrical_response: np.ndarray | None = None,
    ) -> float:
        """Expected LO-ASE current variance for either I or Q output [A**2].

        This uses the exact FOC CoherentFrontend convention:
        ``i_I + 1j*i_Q = R*(E_s+n)*conj(E_LO)`` with a constant LO at
        the reference frequency and power P_LO. For an arbitrary real-valued
        electrical filter H[k] in FFT ordering:

        var(I) = var(Q) = (R**2 * P_LO / 2) * PSD * df * sum(|H[k]|**2)

        where the sum extends over noise-occupied bins. This computes the
        variance *before* the TIA; multiply by TIA gain**2 for voltage.
        No shot/thermal noise is included; they remain ReceiverNoise's job.
        """
        p = _scalar("lo_power_w", lo_power_w, strictly_positive=True)
        r = _scalar("responsivity_a_per_w", responsivity_a_per_w, strictly_positive=True)
        if electrical_response is None:
            response2 = 1.0
        else:
            response = np.asarray(electrical_response)
            if response.dtype.kind not in "iufc":
                raise ValueError("electrical_response must be a numeric FFT response array.")
            if response.shape == (grid.N // 2 + 1,):
                # Real electrical filter: expand rFFT bins into negative-frequency
                # bins in the FOC's unshifted FFT ordering.
                response = np.concatenate((response, np.conj(response[-2:0:-1])))
            elif response.shape != (grid.N,):
                raise ValueError("electrical_response must have N FFT or N/2+1 rFFT bins.")
            if not np.all(np.isfinite(response)):
                raise ValueError("electrical_response must be finite.")
            response2 = np.abs(response) ** 2
        integrated_psd = self.psd_per_pol_w_per_hz * grid.df * float(
            np.sum(self._frequency_mask(grid) * response2)
        )
        return 0.5 * r * r * p * integrated_psd
