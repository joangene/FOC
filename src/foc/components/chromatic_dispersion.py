"""Ideal chromatic-dispersion propagation on the periodic sampled FFT grid.

No fiber loss or noise is applied. This component is deliberately separate
from the attenuation-only FiberSpan and the statistical-ASE link model.
"""

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from ..core.jones import JonesOpticalSignal
from ..core.signals import OpticalSignal


@dataclass(frozen=True)
class ChromaticDispersion:
    """Propagate a complex optical envelope through an ideal CD-only element.

    Parameters
    ----------
    length_km : float
        Propagation length [km], nonnegative.
    beta2_ps2_per_km : float
        Group-velocity dispersion coefficient [ps^2/km], signed.
    beta3_ps3_per_km : float, optional
        Third-order dispersion coefficient [ps^3/km], signed; default 0.

    Notes
    -----
    FFT convention follows SimulationGrid and the existing OFT SSFM notebook::

        H(omega) = exp(-1j * L * (beta2 * omega**2 / 2
                                + beta3 * omega**3 / 6))

    Coefficients use [ps^2/km] and [ps^3/km]; multiply by 1e-24 and
    1e-36 respectively to obtain [s^2/km] and [s^3/km]. Length is in km,
    and omega is in rad/s. The relative-frequency reference is that of
    the input SimulationGrid; omega=0 is the grid's optical reference.

    As in the Week-2 linear propagation notebook, beta3 is the third
    derivative of the propagation constant; it must not be confused with
    the dispersion slope S=dD/dlambda.

    The FFT acts on the periodic extension of the sampled frame, so sufficient
    guard time (or a deliberately periodic frame) is required to avoid wraparound.
    This is a lossless, linear propagation model and does not materialize ASE.
    """

    length_km: float
    beta2_ps2_per_km: float
    beta3_ps3_per_km: float = 0.0

    def __post_init__(self) -> None:
        for name in ("length_km", "beta2_ps2_per_km", "beta3_ps3_per_km"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real scalar.")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, float(value))
        if self.length_km < 0:
            raise ValueError("length_km must be nonnegative.")

    def _propagate_single(self, signal: OpticalSignal) -> OpticalSignal:
        omega = signal.grid.omega
        beta2_l_s2 = self.beta2_ps2_per_km * self.length_km * 1e-24
        beta3_l_s3 = self.beta3_ps3_per_km * self.length_km * 1e-36
        transfer = np.exp(-1j * (
            0.5 * beta2_l_s2 * omega**2
            + (beta3_l_s3 / 6.0) * omega**3
        ))
        field = np.fft.ifft(np.fft.fft(signal.samples) * transfer)
        return OpticalSignal(field, signal.grid)

    def propagate(
        self, signal: OpticalSignal | JonesOpticalSignal,
    ) -> OpticalSignal | JonesOpticalSignal:
        """Apply CD to one or two orthogonal polarization envelopes."""
        if isinstance(signal, OpticalSignal):
            return self._propagate_single(signal)
        if isinstance(signal, JonesOpticalSignal):
            return JonesOpticalSignal(
                self._propagate_single(signal.x),
                self._propagate_single(signal.y),
            )
        raise TypeError("signal must be OpticalSignal or JonesOpticalSignal.")
