"""Analytical ASE + incoherent GN link budget for homogeneous WDM systems.

Combines GNModel's center-channel, dual-polarization NLI with the existing
EDFA noise conventions. This is a physical-layer *analytical instrument*;
it does not generate samples or model nonlinear signal/ASE interactions.

Assumptions: identical, transparent fiber spans with one EDFA after every
span; constant per-channel launch power; flat ASE; total dual-polarization
power per WDM channel; receive noise bandwidth equal to symbol rate.

References: Poggiolini et al., JLT 32(4), 694-721 (2014), Eqs. (22),
(27)-(29), (50)-(56). EDFA's physical finite-gain noise PSD is used,
not the large-gain approximation F*(G-1).
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from ..components.edfa import EDFA, PLANCK_CONSTANT_J_S
from .gn_model import GNModel


@dataclass(frozen=True)
class GNLinkResult:
    """Scalar link budget at a specific total per-channel launch power."""

    launch_power_w: float
    ase_power_w: float
    nli_power_w: float
    snr_linear: float
    snr_db: float

    @property
    def total_noise_power_w(self) -> float:
        return self.ase_power_w + self.nli_power_w


@dataclass(frozen=True)
class GNLinkAnalyzer:
    """ASE + IGN link budget for a homogeneous, span-loss-compensated WDM link.

    Parameters
    ----------
    gn_model : GNModel
        Fiber + homogeneous WDM configuration; central-channel NLI model.
    edfa : EDFA
        One representative span-end EDFA. Its gain (in dB) MUST equal the
        GNModel fiber span loss. Its NF uses the exact finite-gain definition.
    n_spans : int
        Positive number of identical fiber + EDFA spans.
    optical_reference_frequency_hz : float
        Positive optical carrier frequency [Hz], used for photon energy h*nu.
        Keep consistent with SimulationGrid.optical_reference_frequency_hz.

    Notes
    -----
    P_ch is the total launch power of the two polarizations of ONE channel.
    P_ASE is integrated over R_s and over BOTH orthogonal polarizations.
    In the incoherent homogeneous approximation, both ASE and NLI accumulate
    linearly with n_spans, hence optimum launch power is span-count independent.
    """

    gn_model: GNModel
    edfa: EDFA
    n_spans: int
    optical_reference_frequency_hz: float

    def __post_init__(self) -> None:
        if not isinstance(self.gn_model, GNModel):
            raise TypeError("gn_model must be a GNModel instance.")
        if not isinstance(self.edfa, EDFA):
            raise TypeError("edfa must be an EDFA instance.")
        if isinstance(self.n_spans, (bool, np.bool_)) or not isinstance(self.n_spans, Integral):
            raise TypeError("n_spans must be a positive integer.")
        if self.n_spans < 1:
            raise ValueError("n_spans must be a positive integer.")
        object.__setattr__(self, "n_spans", int(self.n_spans))
        nu = self.optical_reference_frequency_hz
        if isinstance(nu, (bool, np.bool_)) or not isinstance(nu, Real):
            raise TypeError("optical_reference_frequency_hz must be a real number.")
        if not math.isfinite(nu) or nu <= 0:
            raise ValueError("optical_reference_frequency_hz must be finite and positive.")
        object.__setattr__(self, "optical_reference_frequency_hz", float(nu))
        expected_gain_db = self.gn_model.length_km * self.gn_model.attenuation_db_per_km
        if not math.isclose(self.edfa.gain_db, expected_gain_db,
                            rel_tol=1e-10, abs_tol=1e-9):
            raise ValueError("EDFA gain_db must equal GNModel span fiber loss in dB "
                             "(homogeneous transparent spans).")
        if self.edfa.ase_bandwidth_hz < self.gn_model.symbol_rate_hz:
            raise ValueError("EDFA's ASE bandwidth must cover the symbol-rate noise band.")

    @property
    def ase_power_per_span_w(self) -> float:
        """Fresh ASE noise in R_s, both polarizations, produced by one EDFA.

        EDFA.ase_spectrum uses per-polarization PSD h*nu*(F*G-1)/2.
        Multiplication by two polarizations and bandwidth R_s gives
        h*nu*(F*G-1)*R_s. No additional factor of two is required.
        """
        return (PLANCK_CONSTANT_J_S * self.optical_reference_frequency_hz
                * (self.edfa.noise_factor * self.edfa.gain - 1.0)
                * self.gn_model.symbol_rate_hz)

    @property
    def ase_power_w(self) -> float:
        """Accumulated ASE noise over R_s and two polarizations [W]."""
        return self.n_spans * self.ase_power_per_span_w

    @property
    def eta_link_w_inv2(self) -> float:
        """Accumulated incoherent NLI coefficient [W^-2]."""
        return self.n_spans * self.gn_model.eta_per_span_w_inv2

    def nli_power_w(self, launch_power_w: float | np.ndarray) -> float | np.ndarray:
        """Accumulated NLI within the central-channel bandwidth R_s [W]."""
        return self.gn_model.nli_power_w(launch_power_w, n_spans=self.n_spans)

    def snr_linear(self, launch_power_w: float | np.ndarray) -> float | np.ndarray:
        """P_ch / (P_ASE + P_NLI); accepts nonnegative scalar or array [W]."""
        nli = self.nli_power_w(launch_power_w)  # GNModel validates power inputs
        power = np.asarray(launch_power_w, dtype=float)
        result = power / (self.ase_power_w + nli)
        return float(result) if result.ndim == 0 else result

    def snr_db(self, launch_power_w: float | np.ndarray) -> float | np.ndarray:
        """SNR in dB; zero launch power yields -inf dB."""
        with np.errstate(divide="ignore"):
            result = 10.0 * np.log10(self.snr_linear(launch_power_w))
        return float(result) if np.ndim(result) == 0 else result

    @property
    def optimum_launch_power_w(self) -> float:
        """Analytical SNR-maximizing per-channel launch power [W].

        At this power P_ASE = 2*P_NLI. If gamma=0 (no NLI),
        the idealized model has no finite optimum: returns math.inf.
        """
        eta = self.gn_model.eta_per_span_w_inv2
        if eta == 0.0:
            return math.inf
        return (self.ase_power_per_span_w / (2.0 * eta)) ** (1.0 / 3.0)

    @property
    def optimum_snr_linear(self) -> float:
        """Peak SNR (linear); infinite if Kerr nonlinearity is disabled."""
        if math.isinf(self.optimum_launch_power_w):
            return math.inf
        return self.snr_linear(self.optimum_launch_power_w)

    @property
    def optimum_snr_db(self) -> float:
        """Peak SNR [dB]; infinite if Kerr nonlinearity is disabled."""
        if math.isinf(self.optimum_snr_linear):
            return math.inf
        return 10.0 * math.log10(self.optimum_snr_linear)

    def analyze(self, launch_power_w: float) -> GNLinkResult:
        """Return a scalar ASE/NLI/SNR budget; use snr_db for power sweeps."""
        nli = self.nli_power_w(launch_power_w)
        if not isinstance(nli, float):
            raise TypeError("analyze expects a scalar launch power; use snr_db for arrays.")
        snr = self.snr_linear(launch_power_w)
        return GNLinkResult(
            launch_power_w=float(launch_power_w),
            ase_power_w=self.ase_power_w,
            nli_power_w=nli,
            snr_linear=snr,
            snr_db=self.snr_db(launch_power_w),
        )
