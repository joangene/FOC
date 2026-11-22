"""Known-amplitude normalization of symbol-spaced receiver measurements.

This deterministic operation divides both I and Q by the same strictly
positive, real reference gain.  It never rotates the constellation, infers
gain from received symbols, or performs automatic gain control.
"""

import math
from numbers import Real

import numpy as np

from ..core.signals import SampledSymbols


class AmplitudeNormalizer:
    """Convert measured symbol amplitudes to the QAM mapper's normalized axes.

    ``reference_gain`` is the known amplitude in measured units per unit
    normalized coordinate (e.g., volts for unit-amplitude symbols). The same
    positive real scalar applies to I and Q; no phase correction is possible.

    Input metadata (baud rate and sample times) is preserved; the output
    ``SampledSymbols.unit`` is explicitly ``'normalized'``.
    """

    @staticmethod
    def _gain(value: float) -> float:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError("reference_gain must be a positive real scalar.")
        if not math.isfinite(value) or value <= 0:
            raise ValueError("reference_gain must be finite and strictly positive.")
        return float(value)

    def normalize(self, received: SampledSymbols, *, reference_gain: float) -> SampledSymbols:
        """Divide both axes by a supplied known gain, with no estimation."""
        if not isinstance(received, SampledSymbols):
            raise TypeError("received must be a SampledSymbols object.")
        gain = self._gain(reference_gain)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            normalized = received.samples / gain
        if not np.all(np.isfinite(normalized)):
            raise ValueError("reference_gain makes normalized samples nonfinite.")
        return SampledSymbols(normalized, received.symbol_rate, received.times_s,
                              unit="normalized")
