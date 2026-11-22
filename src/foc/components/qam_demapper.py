"""Hard-decision Gray-labelled square-QAM demapping of normalized symbols.

The input must already be a normalized, symbol-spaced complex measurement.
This block never changes gain, phase, carrier frequency, or symbol timing.

The inverse labels match QAMMapper exactly: I bits precede Q bits, and
each real axis is MSB-first binary-reflected Gray labelled in increasing
amplitude order.  Nearest-neighbour ties use round-to-even indices.
"""

import math

import numpy as np

from ..core.signals import BitSignal, SampledSymbols, SymbolSignal
from .qam_mapper import QAMMapper


class QAMDemapper:
    """Nearest-neighbour square-QAM decision and Gray-bit recovery.

    Parameters
    ----------
    M : int
        Square constellation order (4, 16, 64, ...), identical to QAMMapper.
    symbol_rate : float
        Expected baud rate. The input metadata must agree.

    Methods
    -------
    decide(received) -> SymbolSignal
        Return decided constellation points, with each axis in [-1, 1].
    demap(received) -> BitSignal
        Return Gray-labelled bits in the transmitter's original order.

    Input ``SampledSymbols.unit`` must be ``'normalized'``. Use an
    AmplitudeNormalizer first for measured voltage/current symbols. Carrier
    phase and frequency recovery belong to separate DSP components.
    """

    def __init__(self, M: int, symbol_rate: float) -> None:
        mapper = QAMMapper(M, symbol_rate)
        self.M = mapper.M
        self.symbol_rate = mapper.symbol_rate
        self.bits_per_symbol = mapper.bits_per_symbol
        self.bits_per_axis = mapper.bits_per_axis
        self.levels_per_axis = mapper.levels_per_axis
        self.normalization = mapper.normalization

    def _indices(self, received: SampledSymbols) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(received, SampledSymbols):
            raise TypeError("received must be a SampledSymbols object.")
        if not math.isclose(received.symbol_rate, self.symbol_rate, rel_tol=1e-10):
            raise ValueError("received symbol_rate does not match the QAMDemapper.")
        if received.unit != "normalized":
            raise ValueError("QAMDemapper requires unit='normalized' SampledSymbols.")

        # Clip *coordinates for decision only*, without modifying the input.
        # The nearest ideal level has index round((x+1)*(L-1)/2).
        scale = self.normalization / 2.0
        i_index = np.rint((np.clip(received.samples.real, -1, 1) + 1.0) * scale).astype(np.int64)
        q_index = np.rint((np.clip(received.samples.imag, -1, 1) + 1.0) * scale).astype(np.int64)
        return i_index, q_index

    def decide(self, received: SampledSymbols) -> SymbolSignal:
        """Hard decisions in the mapper's original normalized alphabet."""
        i_index, q_index = self._indices(received)
        factor = self.normalization
        decided = (2.0 * i_index - factor) / factor + 1j * (2.0 * q_index - factor) / factor
        return SymbolSignal(decided, self.symbol_rate)

    def demap(self, received: SampledSymbols) -> BitSignal:
        """Return Gray bits, in MSB-first I-label/Q-label order."""
        i_index, q_index = self._indices(received)
        i_gray = i_index ^ (i_index >> 1)
        q_gray = q_index ^ (q_index >> 1)
        shifts = np.arange(self.bits_per_axis - 1, -1, -1, dtype=np.int64)
        i_bits = ((i_gray[:, None] >> shifts) & 1).astype(np.uint8)
        q_bits = ((q_gray[:, None] >> shifts) & 1).astype(np.uint8)
        bits = np.concatenate((i_bits, q_bits), axis=1).reshape(-1)
        return BitSignal(bits, bit_rate=self.symbol_rate * self.bits_per_symbol)
