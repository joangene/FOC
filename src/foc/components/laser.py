"""Ideal continuous-wave laser with optional Lorentzian phase diffusion.

A laser is a sampled complex optical envelope A[n] in sqrt(W). Absolute
optical carrier frequencies (~193 THz) are not simulated; the frequency
offset is relative to the simulator's shared optical frequency reference.

The optional linewidth model is a discrete Wiener phase process:
    phi[n] = phi0 + sum_{m=1..n} dphi[m],
    dphi ~ Normal(0, 2*pi*linewidth_hz / fs).
It represents phase noise from a Lorentzian optical spectrum; it does not
include RIN, amplitude noise, relaxation oscillations or spatial polarization.
"""

import math
from numbers import Integral, Real
import numpy as np

from ..core.grid import SimulationGrid
from ..core.signals import OpticalSignal


def _real_parameter(name: str, value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


class Laser:
    """Generate a single-polarization optical CW field on a shared grid.

    Parameters
    ----------
    power_dbm : float
        Optical CW power in dBm at the modulator input; 0 dBm means 1 mW.
    frequency_offset_hz : float
        Carrier offset from the common *baseband reference* in Hz. Must be
        strictly within ±fs/2 when emitted on the chosen sampling grid.
    initial_phase_rad : float
        Deterministic carrier phase at the start of the frame [radians].
    linewidth_hz : float
        Lorentzian laser linewidth [Hz], nonnegative. Zero is noiseless.
    seed : int or None
        Initial seed for the phase noise generator; local and stateful. Two
        fresh Laser instances with the same seed reproduce the same noise.
        'emit' advances the RNG state if linewidth > 0.

    Notes
    -----
    No 193 THz carrier is sampled. 'frequency_offset_hz' lives directly
    in OpticalSignal.samples (not in a separate carrier metadata field).
    A separate coherent channel must be formed by summing optical fields.
    """

    def __init__(self, power_dbm=0.0, frequency_offset_hz=0.0,
                 initial_phase_rad=0.0, linewidth_hz=0.0, seed=None):
        self.power_dbm = _real_parameter('power_dbm', power_dbm)
        self.frequency_offset_hz = _real_parameter('frequency_offset_hz', frequency_offset_hz)
        self.initial_phase_rad = _real_parameter('initial_phase_rad', initial_phase_rad)
        self.linewidth_hz = _real_parameter('linewidth_hz', linewidth_hz)
        if self.linewidth_hz < 0:
            raise ValueError('linewidth_hz must be nonnegative.')
        if seed is not None:
            if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
                raise TypeError('seed must be a nonnegative integer or None.')
            if seed < 0:
                raise ValueError('seed must be nonnegative.')
            seed = int(seed)
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    @property
    def power_w(self):
        """CW output power in watts."""
        return 1e-3 * 10.0**(self.power_dbm/10.0)

    def emit(self, grid: SimulationGrid) -> OpticalSignal:
        """Return a full-frame optical field with exactly constant power."""
        if not isinstance(grid, SimulationGrid):
            raise TypeError('grid must be a SimulationGrid.')
        if abs(self.frequency_offset_hz) >= grid.fs/2:
            raise ValueError('frequency_offset_hz must be inside the grid Nyquist interval.')
        power = self.power_w
        if not math.isfinite(power) or power <= 0:
            raise ValueError('power_dbm leads to a nonrepresentable positive power in watts.')
        phase = self.initial_phase_rad + 2*np.pi*self.frequency_offset_hz*grid.t
        if self.linewidth_hz > 0:
            phase_steps = self._rng.normal(
                loc=0.0, scale=math.sqrt(2*np.pi*self.linewidth_hz*grid.dt),
                size=grid.N-1
            )
            # phi[0] is exactly the configured initial phase.
            phase = phase + np.r_[0., np.cumsum(phase_steps)]
        return OpticalSignal(np.sqrt(power)*np.exp(1j*phase), grid)
