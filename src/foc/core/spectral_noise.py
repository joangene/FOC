"""Frequency-shaped ASE statistics, independent of the numerical sampling grid.

Each independent ASE source starts as a physically flat OpticalNoise band.
A cascade of optical power-transfer profiles modifies its spectrum. Keeping
sources separately permits gain, additional EDFAs, cascaded filters and
Monte Carlo materialization without incorrectly flattening a filtered PSD.
"""
from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Literal

import numpy as np

from .grid import SimulationGrid
from .optical_noise import OpticalNoise, _scalar
from .signals import OpticalSignal
from .jones import JonesOpticalSignal


@dataclass(frozen=True)
class OpticalTransfer:
    """Power response of one zero-phase optical filter.

    ``bandwidth_hz`` is a **full** width: the brick-wall transmission
    window, or -3 dB/FWHM power bandwidth for Gaussian/super-Gaussian.
    ``insertion_loss_db`` applies even in the nominal flat passband.
    No optical group delay, ripple, or PDL is represented.
    """
    bandwidth_hz: float
    response: Literal['rectangular', 'gaussian', 'supergaussian'] = 'gaussian'
    center_offset_hz: float = 0.0
    order: int = 2
    insertion_loss_db: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, 'bandwidth_hz', _scalar('bandwidth_hz', self.bandwidth_hz, strictly_positive=True))
        if self.response not in ('rectangular', 'gaussian', 'supergaussian'):
            raise ValueError("response must be 'rectangular', 'gaussian' or 'supergaussian'.")
        if not isinstance(self.order, Integral) or isinstance(self.order, (bool, np.bool_)) or self.order < 1:
            raise ValueError('order must be a positive integer.')
        if self.response == 'supergaussian' and self.order < 2:
            raise ValueError('supergaussian order must be >= 2.')
        object.__setattr__(self, 'order', int(self.order))
        object.__setattr__(self, 'center_offset_hz', OpticalNoise._finite_center(self.center_offset_hz))
        object.__setattr__(self, 'insertion_loss_db', _scalar('insertion_loss_db', self.insertion_loss_db))

    @property
    def peak_power_transmission(self) -> float:
        return 10.0 ** (-self.insertion_loss_db / 10.0)

    def power_response(self, frequencies_hz: np.ndarray) -> np.ndarray:
        f = np.asarray(frequencies_hz, dtype=float)
        x = 2.0 * np.abs((f - self.center_offset_hz) / self.bandwidth_hz)
        if self.response == 'rectangular':
            t = (x <= 1.0).astype(float)
        else:
            order = 1 if self.response == 'gaussian' else self.order
            with np.errstate(over='ignore'):
                t = np.exp(-math.log(2.0) * np.power(x, 2 * order))
        return self.peak_power_transmission * t


@dataclass(frozen=True)
class _ASETerm:
    source: OpticalNoise
    filters: tuple[OpticalTransfer, ...] = ()
    gain: float = 1.0

    def __post_init__(self):
        if not isinstance(self.source, OpticalNoise):
            raise TypeError('source must be OpticalNoise.')
        if not all(isinstance(p, OpticalTransfer) for p in self.filters):
            raise TypeError('filters must contain OpticalTransfer objects.')
        object.__setattr__(self, 'gain', _scalar('gain', self.gain))

    def psd(self, frequencies_hz: np.ndarray) -> np.ndarray:
        lo = self.source.center_offset_hz - self.source.bandwidth_hz / 2
        hi = self.source.center_offset_hz + self.source.bandwidth_hz / 2
        f = np.asarray(frequencies_hz, dtype=float)
        p = self.gain * self.source.psd_per_pol_w_per_hz * ((f >= lo) & (f < hi))
        for filt in self.filters:
            p = p * filt.power_response(f)
        return p

    def integral(self, low: float, high: float) -> float:
        """Per-polarization ASE power within [low, high] (continuous Hz)."""
        low = max(low, self.source.center_offset_hz - self.source.bandwidth_hz / 2)
        high = min(high, self.source.center_offset_hz + self.source.bandwidth_hz / 2)
        multiplier = self.gain * self.source.psd_per_pol_w_per_hz
        if high <= low or multiplier == 0:
            return 0.0
        smooth = False
        for filt in self.filters:
            if filt.response == 'rectangular':
                low = max(low, filt.center_offset_hz - filt.bandwidth_hz/2)
                high = min(high, filt.center_offset_hz + filt.bandwidth_hz/2)
            else:
                smooth = True
                # At +/- 4 FWHM, Gaussian power is < 6e-20.
                low = max(low, filt.center_offset_hz - 4 * filt.bandwidth_hz)
                high = min(high, filt.center_offset_hz + 4 * filt.bandwidth_hz)
            multiplier *= filt.peak_power_transmission
        if high <= low:
            return 0.0
        if not smooth:
            return multiplier * (high - low)
        f = np.linspace(low, high, 2049)
        factor = np.ones_like(f)
        for filt in self.filters:
            # Don't multiply insertion loss again; already in multiplier.
            factor *= filt.power_response(f) / filt.peak_power_transmission
        return multiplier * float(np.sum((factor[1:] + factor[:-1]) * 0.5) * (f[1] - f[0]))


@dataclass(frozen=True)
class SpectralOpticalNoise:
    """Unrealized unpolarized ASE with arbitrary cascaded filter responses.

    Spectrum is per polarization (W/Hz); full optical power integrates both.
    The model retains separate sources so that a later EDFA may add fresh,
    unfiltered ASE. No optical noise is sampled until `sample` is called.
    """
    terms: tuple[_ASETerm, ...]

    def __post_init__(self):
        if not self.terms or not all(isinstance(t, _ASETerm) for t in self.terms):
            raise ValueError('terms must be a nonempty tuple of _ASETerm.')

    @classmethod
    def from_flat(cls, noise: OpticalNoise) -> 'SpectralOpticalNoise':
        if not isinstance(noise, OpticalNoise):
            raise TypeError('noise must be OpticalNoise.')
        return cls((_ASETerm(noise),))

    def filtered(self, profile: OpticalTransfer) -> 'SpectralOpticalNoise':
        if not isinstance(profile, OpticalTransfer):
            raise TypeError('profile must be OpticalTransfer.')
        return SpectralOpticalNoise(tuple(
            _ASETerm(t.source, t.filters + (profile,), t.gain) for t in self.terms
        ))

    def with_power_gain(self, gain: float) -> 'SpectralOpticalNoise':
        g = _scalar('gain', gain)
        return SpectralOpticalNoise(tuple(_ASETerm(t.source, t.filters, t.gain*g) for t in self.terms))

    def __add__(self, other):
        if isinstance(other, OpticalNoise):
            return SpectralOpticalNoise(self.terms + (_ASETerm(other),))
        if isinstance(other, SpectralOpticalNoise):
            return SpectralOpticalNoise(self.terms + other.terms)
        return NotImplemented

    __radd__ = __add__

    @property
    def total_power_w(self) -> float:
        return 2.0 * sum(t.integral(-math.inf, math.inf) for t in self.terms)

    def psd_per_pol(self, frequencies_hz: np.ndarray) -> np.ndarray:
        f = np.asarray(frequencies_hz, dtype=float)
        if not np.all(np.isfinite(f)):
            raise ValueError('frequencies_hz must be finite.')
        out = np.zeros_like(f)
        for term in self.terms:
            out += term.psd(f)
        return out

    def power_in_band(self, bandwidth_hz: float, *, center_offset_hz: float = 0.0,
                      polarizations: Literal[1,2] = 2) -> float:
        b = _scalar('bandwidth_hz', bandwidth_hz, strictly_positive=True)
        c = OpticalNoise._finite_center(center_offset_hz)
        if isinstance(polarizations, (bool, np.bool_)) or polarizations not in (1,2):
            raise ValueError('polarizations must be 1 or 2.')
        return polarizations * sum(t.integral(c-b/2, c+b/2) for t in self.terms)

    def osnr(self, signal_power_w: float, *, reference_bandwidth_hz: float = 12.5e9,
             center_offset_hz: float = 0.0) -> float:
        """Signal/ASE power in RBW after filtering (NOT flat-PSD OSNR if shaped)."""
        p = _scalar('signal_power_w', signal_power_w, strictly_positive=True)
        n = self.power_in_band(reference_bandwidth_hz, center_offset_hz=center_offset_hz)
        return p/n if n > 0 else math.inf

    def sampled_power_w(self, grid: SimulationGrid, *, polarizations: Literal[1,2] = 1) -> float:
        if isinstance(polarizations, (bool, np.bool_)) or polarizations not in (1,2):
            raise ValueError('polarizations must be 1 or 2.')
        return float(polarizations * np.sum(self.psd_per_pol(grid.f)) * grid.df)

    def sample(self, grid: SimulationGrid, *, polarization: Literal['single','dual']='single',
               seed: int | None = None) -> OpticalSignal | JonesOpticalSignal:
        if not isinstance(grid, SimulationGrid):
            raise TypeError('grid must be SimulationGrid.')
        if polarization not in ('single','dual'):
            raise ValueError("polarization must be 'single' or 'dual'.")
        if seed is not None and (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0):
            raise ValueError('seed must be a nonnegative integer or None.')
        rng = np.random.default_rng(seed)
        # A sum of independent proper Gaussian ASE sources is proper Gaussian;
        # only their summed PSD is needed when sampling a linear optical field.
        amp = np.sqrt(self.psd_per_pol(grid.f) * grid.fs / 2.0)
        def one():
            white = rng.standard_normal(grid.N) + 1j * rng.standard_normal(grid.N)
            field = np.fft.ifft(np.fft.fft(white) * amp)
            return OpticalSignal(field, grid)
        if polarization == 'single':
            return one()
        return JonesOpticalSignal(one(), one())

    def coherent_current_variance(self, grid: SimulationGrid, *, lo_power_w: float,
                                  responsivity_a_per_w: float = 1.0,
                                  electrical_response: np.ndarray | None = None) -> float:
        p = _scalar('lo_power_w', lo_power_w, strictly_positive=True)
        r = _scalar('responsivity_a_per_w', responsivity_a_per_w, strictly_positive=True)
        if electrical_response is None:
            response2 = 1.0
        else:
            h = np.asarray(electrical_response)
            if h.dtype.kind not in 'iufc':
                raise ValueError('electrical_response must be numeric.')
            if h.shape == (grid.N // 2+1,):
                h = np.concatenate((h, np.conj(h[-2:0:-1])))
            elif h.shape != (grid.N,):
                raise ValueError('electrical_response has invalid shape.')
            if not np.all(np.isfinite(h)):
                raise ValueError('electrical_response must be finite.')
            response2 = np.abs(h)**2
        return float(0.5*r*r*p*grid.df*np.sum(self.psd_per_pol(grid.f)*response2))


OpticalNoiseLike = OpticalNoise | SpectralOpticalNoise
