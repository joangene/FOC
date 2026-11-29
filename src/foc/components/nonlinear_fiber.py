"""Scalar lossy nonlinear fiber using fixed-step symmetric split-step Fourier propagation.

Implements the *same scalar NLSE sign and Fourier convention* as the OFT Week-3
nonlinear-fiber notebook (October 2026), and as FOC.ChromaticDispersion.
No noise sampling, WDM demultiplexing, or dual-polarization Manakov dynamics.
"""

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from ..core.signals import OpticalSignal


def _finite_real(name: str, value: float, *, minimum: float = 0.0,
                 allow_zero: bool = True) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    if value < minimum or (not allow_zero and value == minimum):
        qualifier = "positive" if minimum == 0 and not allow_zero else f">= {minimum}"
        raise ValueError(f"{name} must be {qualifier}.")
    return value


@dataclass(frozen=True)
class NonlinearFiber:
    """Propagate ONE sampled complex envelope with the scalar NLSE.

    Parameters
    ----------
    length_km : float
        Fiber propagation length [km], > 0.
    attenuation_db_per_km : float
        POWER attenuation [dB/km], >= 0.
    beta2_ps2_per_km : float
        Signed second-order dispersion [ps^2/km]; zero allowed.
    beta3_ps3_per_km : float
        Signed third-order dispersion [ps^3/km]; zero by default.
    gamma_per_w_km : float
        Kerr nonlinearity [1/(W km)], >= 0. Set to zero for the exact linear limit.
    step_km : float
        Maximum fixed longitudinal step [km], > 0; last steps are adjusted so
        n_steps * actual_step_km = length_km.

    The propagated equation, with t in the retarded frame, is

        dA/dz = -alpha_p*A/2 + 1j*beta2*d²A/dt²/2
                + beta3*d³A/dt³/6 - 1j*gamma*|A|²*A.

    Here alpha_p = ln(10)/10 * attenuation_db_per_km is the *power* loss
    coefficient [km^-1]. FFT multiplier for a linear distance h is

        exp[h*(-alpha_p/2 - 1j*beta2*omega²/2 - 1j*beta3*omega³/6)]

    using beta2 in s²/km, beta3 in s³/km and omega in rad/s. Kerr's step is
    A * exp(-1j*gamma*|A|²*h). Uses D(h/2) K(h) D(h/2) Strang splitting.

    A single OpticalSignal contains the entire co-polarized WDM comb; do NOT
    propagate WDM channels independently if you want XPM or FWM. This is NOT
    the dual-polarization Manakov equation used for the GNModel: their NLI
    coefficients must not be compared directly.

    The FFT imposes periodic time boundaries. Convergence requires BOTH
    appropriate temporal sampling and refinement of the longitudinal step.
    """

    length_km: float
    attenuation_db_per_km: float = 0.2
    beta2_ps2_per_km: float = -21.7
    beta3_ps3_per_km: float = 0.0
    gamma_per_w_km: float = 1.3
    step_km: float = 0.05

    def __post_init__(self) -> None:
        for name in ("length_km", "attenuation_db_per_km", "gamma_per_w_km", "step_km"):
            object.__setattr__(self, name, _finite_real(
                name, getattr(self, name), allow_zero=(name not in ("length_km", "step_km"))))
        for name in ("beta2_ps2_per_km", "beta3_ps3_per_km"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real scalar.")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, float(value))
        if not math.isfinite(self.length_km / self.step_km):
            raise ValueError("length_km/step_km exceeds numeric range.")

    @property
    def power_attenuation_per_km(self) -> float:
        """Power attenuation coefficient [km^-1]."""
        return math.log(10.0) / 10.0 * self.attenuation_db_per_km

    @property
    def n_steps(self) -> int:
        """Number of equal Strang steps (ceiling of length / requested step)."""
        return max(1, math.ceil(self.length_km / self.step_km))

    @property
    def actual_step_km(self) -> float:
        """Exact uniform step used to end at length_km [km]."""
        return self.length_km / self.n_steps

    def propagate(self, signal: OpticalSignal) -> OpticalSignal:
        """Propagate a scalar optical envelope; return a new OpticalSignal.

        The input signal and its SimulationGrid are not mutated. This method
        does not generate or account for ASE. For gamma=0 the exact discrete
        linear transfer is applied in one step, independently of step_km.
        """
        if not isinstance(signal, OpticalSignal):
            raise TypeError("NonlinearFiber currently accepts only OpticalSignal ")
        grid = signal.grid
        omega = grid.omega
        alpha_p = self.power_attenuation_per_km
        beta2 = self.beta2_ps2_per_km * 1e-24
        beta3 = self.beta3_ps3_per_km * 1e-36
        generator = (-alpha_p / 2.0
                     - 0.5j * beta2 * omega**2
                     - (1.0j / 6.0) * beta3 * omega**3)

        if self.gamma_per_w_km == 0.0:
            transfer = np.exp(generator * self.length_km)
            field = np.fft.ifft(np.fft.fft(signal.samples) * transfer)
            return OpticalSignal(field, grid)

        h = self.actual_step_km
        half = np.exp(generator * (h / 2.0))
        full = half * half
        current = np.fft.ifft(np.fft.fft(signal.samples) * half)
        for index in range(self.n_steps):
            current *= np.exp(-1j * self.gamma_per_w_km * h * np.abs(current)**2)
            transfer = half if index == self.n_steps - 1 else full
            current = np.fft.ifft(np.fft.fft(current) * transfer)
        return OpticalSignal(current, grid)
