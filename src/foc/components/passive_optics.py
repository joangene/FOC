"""Lossless passive optics with aligned X/Y axes and zero relative port phase."""

import math

from ..core.jones import JonesOpticalSignal
from ..core.signals import OpticalSignal


class OpticalSplitter:
    """Ideal 1x2 50:50 power splitter for a single optical envelope.

    Both output reference planes use the same phase convention. This models
    a single excited input, without a second input or a reflected wave.
    """

    @staticmethod
    def split(signal: OpticalSignal) -> tuple[OpticalSignal, OpticalSignal]:
        """Return two fields with identical phase and half the input power."""
        if not isinstance(signal, OpticalSignal):
            raise TypeError("signal must be an OpticalSignal.")
        samples = signal.samples / math.sqrt(2.0)
        return OpticalSignal(samples, signal.grid), OpticalSignal(samples, signal.grid)


class PolarizationBeamCombiner:
    """Map two scalar input ports to orthogonal X and Y components."""

    @staticmethod
    def combine(x: OpticalSignal, y: OpticalSignal) -> JonesOpticalSignal:
        """Preserve both complex envelopes, including their relative phase."""
        return JonesOpticalSignal.combine(x, y)


class PolarizationBeamSplitter:
    """Resolve a Jones field into two scalar outputs in its X/Y basis."""

    @staticmethod
    def split(signal: JonesOpticalSignal) -> tuple[OpticalSignal, OpticalSignal]:
        """Return the X and Y components without rescaling either field."""
        if not isinstance(signal, JonesOpticalSignal):
            raise TypeError("signal must be a JonesOpticalSignal.")
        return signal.split()
