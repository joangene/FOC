"""Zero-phase optical filters acting on both field and *physical* ASE spectrum.

Unlike an electrical LPF, the optical filter transforms the optical envelope
before mixing with the local oscillator. The ASE PSD is propagated over its
entire physical THz band, not cropped to the numerical Nyquist interval.
"""
from dataclasses import dataclass
import math

import numpy as np

from ..core.optical_noise import OpticalNoise
from ..core.spectral_noise import OpticalTransfer, SpectralOpticalNoise, OpticalNoiseLike
from ..core.signals import OpticalSignal
from ..core.jones import JonesOpticalSignal


@dataclass(frozen=True, eq=False)
class OpticalFilterOutput:
    signal: OpticalSignal | JonesOpticalSignal
    noise: SpectralOpticalNoise | None

    def materialize(self, *, seed: int | None = None) -> OpticalSignal | JonesOpticalSignal:
        """Sample *in-grid* ASE and add to the filtered signal exactly once.

        Returns a field, not another object carrying the original statistical
        noise. Do NOT pass the original `noise` to the analyzer with this field.
        """
        if self.noise is None:
            raise ValueError('No statistical ASE to materialize.')
        from .edfa import EDFA
        pol = 'single' if isinstance(self.signal, OpticalSignal) else 'dual'
        return EDFA._sum_field(self.signal, self.noise.sample(self.signal.grid, polarization=pol, seed=seed))


class OpticalFilter:
    """Ideal zero-phase rectangular/Gaussian/super-Gaussian optical BPF.

    Bandwidth is *full* passband width: rectangular edge-to-edge, or
    Gaussian/super-Gaussian power FWHM (-3 dB points). ``order`` is used
    only for the super-Gaussian; with order=2, power is exp(-ln2*x**4).
    ``center_offset_hz`` is relative to SimulationGrid's optical reference.
    Passband amplitude is sqrt(10**(-insertion_loss_db/10)).

    FFT-based field processing assumes a periodic simulation window;
    frequencies outside the sample grid are never reconstructed or aliased.
    Phase dispersion, insertion-loss ripple and polarization dependence are
    deferred. Use a sufficiently high fs to resolve signal distortion.
    """
    def __init__(self, bandwidth_hz: float, *, response: str = 'gaussian',
                 center_offset_hz: float = 0.0, order: int = 2,
                 insertion_loss_db: float = 0.0):
        self.profile = OpticalTransfer(bandwidth_hz, response, center_offset_hz, order, insertion_loss_db)
        self.bandwidth_hz = self.profile.bandwidth_hz
        self.response = self.profile.response
        self.center_offset_hz = self.profile.center_offset_hz
        self.order = self.profile.order
        self.insertion_loss_db = self.profile.insertion_loss_db

    def power_response(self, frequencies_hz: np.ndarray) -> np.ndarray:
        return self.profile.power_response(frequencies_hz)

    def frequency_response(self, frequencies_hz: np.ndarray) -> np.ndarray:
        """Complex-field amplitude response (here real, nonnegative, zero phase)."""
        return np.sqrt(self.power_response(frequencies_hz))

    def filter_signal(self, signal: OpticalSignal | JonesOpticalSignal) -> OpticalSignal | JonesOpticalSignal:
        if not isinstance(signal, (OpticalSignal, JonesOpticalSignal)):
            raise TypeError('signal must be OpticalSignal or JonesOpticalSignal.')
        h = self.frequency_response(signal.grid.f)
        def one(field):
            return OpticalSignal(np.fft.ifft(np.fft.fft(field.samples)*h), field.grid)
        if isinstance(signal, OpticalSignal):
            return one(signal)
        return JonesOpticalSignal(one(signal.x), one(signal.y))

    def filter_noise(self, noise: OpticalNoiseLike) -> SpectralOpticalNoise:
        if isinstance(noise, OpticalNoise):
            return SpectralOpticalNoise.from_flat(noise).filtered(self.profile)
        if isinstance(noise, SpectralOpticalNoise):
            return noise.filtered(self.profile)
        raise TypeError('noise must be OpticalNoise or SpectralOpticalNoise.')

    def filter(self, signal: OpticalSignal | JonesOpticalSignal, *,
               noise: OpticalNoiseLike | None = None) -> OpticalFilterOutput:
        """Filter a deterministic field and optional *unrealized* ASE PSD."""
        s = self.filter_signal(signal)
        return OpticalFilterOutput(s, None if noise is None else self.filter_noise(noise))
