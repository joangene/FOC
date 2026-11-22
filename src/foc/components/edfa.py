"""Flat-gain erbium-doped fiber amplifier with physically normalized ASE.

Single-channel / flat-gain physical model, not an Er population solver.
Per-polarization ASE PSD [W/Hz]:
    N_ASE = n_sp*h*nu*(G-1) = h*nu*(F*G-1)/2
where F is *linear input-referred noise factor* including the finite-G
shot-noise term F = (1 + 2*n_sp*(G-1))/G.

ASE exists in *two* independent orthogonal polarizations. The statistical
representation retains this even for single-polarization input fields.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Literal

import numpy as np

from ..core.grid import SimulationGrid
from ..core.signals import OpticalSignal
from ..core.jones import JonesOpticalSignal
from ..core.optical_noise import OpticalNoise
from ..core.spectral_noise import SpectralOpticalNoise, OpticalNoiseLike

PLANCK_CONSTANT_J_S = 6.62607015e-34  # exact in SI
DEFAULT_ASE_BANDWIDTH_HZ = 5.0e12  # explicit broad, flat spectrum model, NOT ADC bandwidth


def _finite_real(name: str, value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


@dataclass(frozen=True, eq=False)
class EDFAOutput:
    """Amplified field and any *unrealized* ASE for downstream propagation.

    mode='statistical': signal contains gain-scaled input samples only, and
    noise is the independent accumulated ASE PSD (both polarizations).

    mode='sampled': signal contains gain-scaled input field plus complex ASE
    realizations **inside the numerical Nyquist band**; noise is None to avoid
    counting those contributions twice. Physical out-of-band ASE is NOT in
    signal and is NOT carried downstream in this simple sampled mode. Use
    statistical mode for broadband power/OSNR or saturation budgeting.
    """
    signal: OpticalSignal | JonesOpticalSignal
    noise: OpticalNoiseLike | None
    mode: Literal["statistical", "sampled"]

    def __post_init__(self) -> None:
        if not isinstance(self.signal, (OpticalSignal, JonesOpticalSignal)):
            raise TypeError("signal must be OpticalSignal or JonesOpticalSignal.")
        if self.noise is not None and not isinstance(self.noise, (OpticalNoise, SpectralOpticalNoise)):
            raise TypeError("noise must be OpticalNoise, SpectralOpticalNoise or None.")
        if self.mode not in ("statistical", "sampled"):
            raise ValueError("mode must be 'statistical' or 'sampled'.")
        if self.mode == "sampled" and self.noise is not None:
            raise ValueError("sampled mode cannot carry already-materialized ASE as statistical noise.")

    def materialize(self, *, seed: int | None = None) -> "EDFAOutput":
        """Convert accumulated statistical ASE into sampled optical field noise.

        Intended at the input to a Monte Carlo receiver, or *before* a fiber
        span when nonlinear signal-noise coupling must be simulated. Noise
        outside the numerical Nyquist interval is intentionally excluded.
        The returned object has ``noise=None`` so it cannot be counted twice.
        """
        if self.mode != "statistical" or self.noise is None:
            raise ValueError("There is no unrealized statistical ASE to materialize.")
        pol = "single" if isinstance(self.signal, OpticalSignal) else "dual"
        added_field = self.noise.sample(self.signal.grid, polarization=pol, seed=seed)
        noisy = EDFA._sum_field(self.signal, added_field)
        return EDFAOutput(noisy, None, "sampled")


class EDFA:
    """Ideal lumped, unsaturated, frequency-flat phase-insensitive EDFA.

    Parameters
    ----------
    gain_db : float
        Positive **power gain** in dB.
    noise_figure_db : float
        Physical noise figure in dB, using the finite-gain noise factor
        F=(1+2*n_sp*(G-1))/G, with n_sp>=1.
    ase_bandwidth_hz : float
        Modeled flat *physical* ASE bandwidth in Hz (default 5 THz).
        This is NOT grid.fs and does NOT require sampling the whole band.
    seed : int or None
        Persistent local RNG for sampled ASE; reproducible between new EDFA
        instances with equal seeds, and advanced on each sampled call.

    Notes
    -----
    The optical photon energy uses the grid's absolute *reference* frequency.
    Within this first flat-band model, gain and h*nu do not vary across WDM
    carrier offsets. No saturation, pump dynamics or spectral gain tilt.

    Use ``amplify(..., mode='statistical')`` to carry independent ASE statistics
    or ``mode='sampled'`` to inject ASE field samples for Monte Carlo.
    """

    def __init__(
        self, *, gain_db: float, noise_figure_db: float,
        ase_bandwidth_hz: float = DEFAULT_ASE_BANDWIDTH_HZ,
        seed: int | None = None,
    ) -> None:
        gain_db = _finite_real("gain_db", gain_db)
        noise_figure_db = _finite_real("noise_figure_db", noise_figure_db)
        ase_bandwidth_hz = _finite_real("ase_bandwidth_hz", ase_bandwidth_hz)
        if gain_db <= 0:
            raise ValueError("gain_db must be positive (G > 1).")
        if ase_bandwidth_hz <= 0:
            raise ValueError("ase_bandwidth_hz must be positive.")
        gain = 10 ** (gain_db / 10.0)
        factor = 10 ** (noise_figure_db / 10.0)
        if not math.isfinite(gain) or not math.isfinite(factor):
            raise ValueError("gain_db and noise_figure_db exceed numeric range.")
        min_factor = 2.0 - 1.0 / gain
        if factor < min_factor * (1 - 1e-13):
            raise ValueError("noise_figure_db is below the ideal n_sp=1 limit for this gain.")
        if seed is not None and (
            isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer or None.")
        self.gain_db = gain_db
        self.noise_figure_db = noise_figure_db
        self.ase_bandwidth_hz = ase_bandwidth_hz
        self.seed = None if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)

    @property
    def gain(self) -> float:
        """Linear power gain G."""
        return 10 ** (self.gain_db / 10.0)

    @property
    def noise_factor(self) -> float:
        """Finite-gain linear noise factor F."""
        return 10 ** (self.noise_figure_db / 10.0)

    @property
    def spontaneous_emission_factor(self) -> float:
        """n_sp from exact finite-gain noise-factor conversion."""
        return (self.noise_factor * self.gain - 1.0) / (2.0 * (self.gain - 1.0))

    def ase_spectrum(self, grid: SimulationGrid) -> OpticalNoise:
        """New ASE generated by this EDFA, independent of previously present ASE."""
        if not isinstance(grid, SimulationGrid):
            raise TypeError("grid must be a SimulationGrid.")
        nu = grid.optical_reference_frequency_hz
        if nu is None:
            raise ValueError("EDFA requires grid.optical_reference_frequency_hz for h*nu.")
        psd = PLANCK_CONSTANT_J_S * nu * (self.noise_factor * self.gain - 1.0) / 2.0
        return OpticalNoise(psd_per_pol_w_per_hz=psd, bandwidth_hz=self.ase_bandwidth_hz)

    @staticmethod
    def _scale_field(
        field: OpticalSignal | JonesOpticalSignal, power_gain: float,
    ) -> OpticalSignal | JonesOpticalSignal:
        factor = math.sqrt(power_gain)
        if isinstance(field, OpticalSignal):
            return OpticalSignal(field.samples * factor, field.grid)
        return JonesOpticalSignal(
            OpticalSignal(field.x.samples * factor, field.grid),
            OpticalSignal(field.y.samples * factor, field.grid),
        )

    @staticmethod
    def _sum_field(
        field: OpticalSignal | JonesOpticalSignal,
        noise: OpticalSignal | JonesOpticalSignal,
    ) -> OpticalSignal | JonesOpticalSignal:
        if isinstance(field, OpticalSignal):
            assert isinstance(noise, OpticalSignal)
            return OpticalSignal(field.samples + noise.samples, field.grid)
        assert isinstance(noise, JonesOpticalSignal)
        return JonesOpticalSignal(
            OpticalSignal(field.x.samples + noise.x.samples, field.grid),
            OpticalSignal(field.y.samples + noise.y.samples, field.grid),
        )

    def amplify(
        self, signal: OpticalSignal | JonesOpticalSignal, *,
        noise: OpticalNoiseLike | None = None,
        mode: Literal["statistical", "sampled"] = "statistical",
    ) -> EDFAOutput:
        """Amplify an SP or DP field and generate ASE statistically or as samples.

        ``noise`` is any **unrealized** input ASE from upstream components.
        For statistical propagation: N_out = G*N_in + N_new.
        For sampled propagation: independently materialize the input noise
        *before* amplification, then add fresh output ASE realizations. The
        returned noise is None because all representable contributions are
        already in the field. This does NOT model out-of-band ASE in sampled
        mode and does NOT support nonlinear signal-ASE coupling in upstream
        spans unless noise was materialized before those spans.
        """
        if not isinstance(signal, (OpticalSignal, JonesOpticalSignal)):
            raise TypeError("signal must be OpticalSignal or JonesOpticalSignal.")
        if noise is not None and not isinstance(noise, (OpticalNoise, SpectralOpticalNoise)):
            raise TypeError("noise must be OpticalNoise, SpectralOpticalNoise or None.")
        if mode not in ("statistical", "sampled"):
            raise ValueError("mode must be 'statistical' or 'sampled'.")
        grid = signal.grid
        new_noise = self.ase_spectrum(grid)
        if noise is not None:
            sources = (noise.terms if isinstance(noise, SpectralOpticalNoise) else (noise,))
            for entry in sources:
                source = entry.source if isinstance(noise, SpectralOpticalNoise) else entry
                if (source.bandwidth_hz != new_noise.bandwidth_hz or
                        source.center_offset_hz != new_noise.center_offset_hz):
                    raise ValueError("Input ASE sources have different bands (physical ASE support).")
        out_field = self._scale_field(signal, self.gain)
        if mode == "statistical":
            accumulated = new_noise if noise is None else noise.with_power_gain(self.gain) + new_noise
            return EDFAOutput(out_field, accumulated, mode)

        pol = "single" if isinstance(signal, OpticalSignal) else "dual"
        if noise is not None and noise.total_power_w > 0:
            # Independent input ASE is amplified by power gain G.
            # Use persistent local RNG; draw a fresh seed for each field.
            incoming_seed = int(self._rng.integers(0, 2**63 - 1))
            input_realization = noise.sample(grid, polarization=pol, seed=incoming_seed)
            out_field = self._sum_field(out_field, self._scale_field(input_realization, self.gain))
        if new_noise.psd_per_pol_w_per_hz:
            output_seed = int(self._rng.integers(0, 2**63 - 1))
            out_field = self._sum_field(
                out_field, new_noise.sample(grid, polarization=pol, seed=output_seed)
            )
        return EDFAOutput(out_field, None, mode)
