"""Incoherent GN (IGN) model for the center channel of a homogeneous WDM link.

Poggiolini et al., JLT 32(4), 694-721 (2014), Eqs. (39), (51), (56).

This is a closed-form analytical estimate of *nonlinear noise power*, not a
sampled nonlinear propagation block. In particular, it does not propagate
complex fields or model individual Kerr distortions.

Assumptions
-----------
- Dual-polarization WDM; launch_power_w is the TOTAL power of both
  polarizations in ONE channel, not the total WDM comb power.
- Odd number of equally spaced, equally powered channels; computes the
  central channel only.
- Approximately rectangular channel spectra, bandwidth = symbol rate;
  no overlapping channel spectra.
- Identical lossy fiber spans with span-end amplification exactly restoring
  signal power, and incoherent span-to-span NLI accumulation.
- Locally-white NLI over the bandwidth of the channel under test.
- The closed-form approximation is most reliable for >10 dB span loss and
  symbol rates >25 GBaud. It is not intended for low-dispersion fiber.

Units
-----
    attenuation_db_per_km : dB/km (POWER attenuation)
    beta2_ps2_per_km       : ps^2/km (signed)
    gamma_per_w_km         : 1/(W km)
    length_km              : km
    symbol_rate_hz         : symbols/s (baud)
    channel_spacing_hz     : Hz
    eta_per_span_w_inv2    : W^-2
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


def _finite_real(name: str, value: float, *, positive: bool = False,
                 nonnegative: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be positive.")
    if nonnegative and value < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    return value


@dataclass(frozen=True)
class GNModel:
    """Closed-form incoherent Gaussian-noise model (central WDM channel).

    eta_per_span_w_inv2 implements Poggiolini (2014), Eq. (56),
    equivalent to Eq. (39) with channel PSD = P_ch / R_s.
    Nyquist-WDM (channel_spacing_hz == symbol_rate_hz) gives Eq. (36).

    The only power variable used by this model is the launch power PER CHANNEL,
    summed over both polarizations, in watts.
    """

    length_km: float
    attenuation_db_per_km: float
    beta2_ps2_per_km: float
    gamma_per_w_km: float
    symbol_rate_hz: float
    channel_spacing_hz: float
    n_channels: int

    def __post_init__(self) -> None:
        for name in ("length_km", "attenuation_db_per_km", "symbol_rate_hz",
                     "channel_spacing_hz"):
            object.__setattr__(self, name, _finite_real(
                name, getattr(self, name), positive=True))
        object.__setattr__(self, "beta2_ps2_per_km", _finite_real(
            "beta2_ps2_per_km", self.beta2_ps2_per_km))
        if self.beta2_ps2_per_km == 0.0:
            raise ValueError("beta2_ps2_per_km must be nonzero for the GN approximation.")
        object.__setattr__(self, "gamma_per_w_km", _finite_real(
            "gamma_per_w_km", self.gamma_per_w_km, nonnegative=True))
        if (isinstance(self.n_channels, (bool, np.bool_)) or
                not isinstance(self.n_channels, Integral)):
            raise TypeError("n_channels must be an odd positive integer.")
        if self.n_channels < 1 or self.n_channels % 2 != 1:
            raise ValueError("n_channels must be an odd positive integer (center channel).")
        object.__setattr__(self, "n_channels", int(self.n_channels))
        if self.channel_spacing_hz < self.symbol_rate_hz:
            raise ValueError("channel_spacing_hz must be >= symbol_rate_hz "
                             "for non-overlapping rectangular channels.")

    @property
    def power_attenuation_per_km(self) -> float:
        """Power attenuation coefficient [km^-1]: P(z) = P(0) exp(-a_p z)."""
        return math.log(10.0) / 10.0 * self.attenuation_db_per_km

    @property
    def effective_length_km(self) -> float:
        """Finite-span effective length [km]."""
        alpha_p = self.power_attenuation_per_km
        return -math.expm1(-alpha_p * self.length_km) / alpha_p

    @property
    def asymptotic_effective_length_km(self) -> float:
        """Asymptotic effective length 1/alpha_power [km]."""
        return 1.0 / self.power_attenuation_per_km

    @property
    def eta_per_span_w_inv2(self) -> float:
        """NLI coefficient for one span and the central channel [W^-2].

        Eq. (56) of Poggiolini et al. (2014). The GN spectrum and ASE
        conventions are for total dual-polarization per-channel power.
        """
        beta2 = abs(self.beta2_ps2_per_km) * 1e-24  # ps^2/km -> s^2/km
        leff = self.effective_length_km
        lea = self.asymptotic_effective_length_km
        rs = self.symbol_rate_hz
        exponent = 2.0 * rs / self.channel_spacing_hz
        asinh_argument = (math.pi**2 / 2.0) * beta2 * lea * rs**2 * (
            self.n_channels ** exponent)
        return (8.0 / 27.0) * (self.gamma_per_w_km * leff)**2 / (
            math.pi * beta2 * rs**2 * lea) * math.asinh(asinh_argument)

    def nli_power_w(self, launch_power_w: float | np.ndarray, *,
                    n_spans: int = 1) -> float | np.ndarray:
        """Total central-channel NLI power [W] in bandwidth R_s.

        P_NLI = n_spans * eta_per_span * P_ch**3. launch_power_w
        may be a scalar or an array for a power sweep. It excludes ASE.
        """
        if (isinstance(n_spans, (bool, np.bool_)) or
                not isinstance(n_spans, Integral)):
            raise TypeError("n_spans must be a positive integer.")
        if n_spans < 1:
            raise ValueError("n_spans must be a positive integer.")
        if isinstance(launch_power_w, (bool, np.bool_)):
            raise TypeError("launch_power_w must be a nonnegative real number or array.")
        try:
            power = np.asarray(launch_power_w, dtype=float)
        except (ValueError, TypeError) as exc:
            raise TypeError("launch_power_w must contain real numbers.") from exc
        if not np.all(np.isfinite(power)) or np.any(power < 0.0):
            raise ValueError("launch_power_w must contain finite nonnegative powers.")
        result = int(n_spans) * self.eta_per_span_w_inv2 * power**3
        return float(result) if result.ndim == 0 else result

    def nli_psd_per_span_w_per_hz(self, launch_power_w: float | np.ndarray
                                 ) -> float | np.ndarray:
        """Locally-white NLI PSD [W/Hz], for one span, at channel center."""
        return self.nli_power_w(launch_power_w) / self.symbol_rate_hz
