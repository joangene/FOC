"""Attenuation-only fiber span, with separate propagation of optical ASE PSD.

This is the *linear-loss* milestone, not a chromatic-dispersion or SSFM
propagation model. The absence of sampled noise in a statistical field is
intentional. Later fiber models can share the same input/output conventions.
"""

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from ..core.jones import JonesOpticalSignal
from ..core.optical_noise import OpticalNoise
from ..core.spectral_noise import SpectralOpticalNoise, OpticalNoiseLike
from ..core.signals import OpticalSignal


@dataclass(frozen=True, eq=False)
class FiberSpanOutput:
    """Field after a fiber span and its still-unmaterialized ASE, if present."""

    signal: OpticalSignal | JonesOpticalSignal
    noise: OpticalNoiseLike | None


@dataclass(frozen=True)
class FiberSpan:
    """A passive fiber span with wavelength-independent power attenuation.

    Parameters
    ----------
    length_km : float
        Physical span length [km], strictly positive.
    attenuation_db_per_km : float
        Power attenuation [dB/km], nonnegative (e.g. 0.2).

    Notes
    -----
    - Optical field units are sqrt(W), so field attenuation is sqrt(A),
      with power transmission A = 10**(-alpha_dB * L / 10).
    - Existing sampled ASE is attenuated along with the field; *unrealized*
      Gaussian ASE is attenuated as a separate per-polarization PSD.
    - This component does NOT add ASE or chromatic dispersion or Kerr effects.
    """

    length_km: float
    attenuation_db_per_km: float = 0.2

    def __post_init__(self) -> None:
        for name in ("length_km", "attenuation_db_per_km"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real scalar.")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, float(value))
        if self.length_km <= 0:
            raise ValueError("length_km must be positive.")
        if self.attenuation_db_per_km < 0:
            raise ValueError("attenuation_db_per_km must be nonnegative.")

    @property
    def loss_db(self) -> float:
        """Total power loss [dB]."""
        return self.length_km * self.attenuation_db_per_km

    @property
    def power_transmission(self) -> float:
        """Power transmission of the fiber (dimensionless)."""
        return 10.0 ** (-self.loss_db / 10.0)

    def propagate(
        self, signal: OpticalSignal | JonesOpticalSignal, *,
        noise: OpticalNoiseLike | None = None,
    ) -> FiberSpanOutput:
        """Apply field loss and, separately, the same *power loss* to ASE PSD.

        Statistical noise must not already be included in the sampled field.
        No frequency-dependent dispersion/filtering is modeled here.
        """
        if not isinstance(signal, (OpticalSignal, JonesOpticalSignal)):
            raise TypeError("signal must be OpticalSignal or JonesOpticalSignal.")
        if noise is not None and not isinstance(noise, (OpticalNoise, SpectralOpticalNoise)):
            raise TypeError("noise must be OpticalNoise, SpectralOpticalNoise or None.")
        amplitude = math.sqrt(self.power_transmission)
        if isinstance(signal, OpticalSignal):
            out = OpticalSignal(amplitude * signal.samples, signal.grid)
        else:
            out = JonesOpticalSignal(
                OpticalSignal(amplitude * signal.x.samples, signal.grid),
                OpticalSignal(amplitude * signal.y.samples, signal.grid),
            )
        out_noise = noise.with_power_gain(self.power_transmission) if noise is not None else None
        return FiberSpanOutput(out, out_noise)
