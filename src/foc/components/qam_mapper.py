"""Square M-QAM bit-to-symbol mapping with Gray-labelled I/Q axes.

The mapper operates in the *symbol domain*: it neither creates a sampled
waveform nor depends on a SimulationGrid. Consecutive log2(M) input bits are
split into two MSB-first Gray words, one for each axis (I bits first).

For L=sqrt(M), the L equally spaced real-valued levels are
    a[k] = -1 + 2*k/(L-1),  k=0,...,L-1.
Thus max(abs(I)) = max(abs(Q)) = 1 for the full square constellation.
There is NO unit-average-energy normalization. In general,
    Es = E[|s|**2] = 2*(L+1)/(3*(L-1))
for uniformly likely symbols. Optical power is assigned by downstream devices.

Each axis uses binary-reflected Gray labels in ascending amplitude order:
PAM4: 00 -> -1, 01 -> -1/3, 11 -> 1/3, 10 -> 1.
"""

import math
from numbers import Integral

import numpy as np

from ..core.signals import BitSignal, SymbolSignal, _positive_rate


def _gray_word_to_binary_index(bit_words: np.ndarray) -> np.ndarray:
    """Convert rows of MSB-first Gray labels to ascending PAM indices."""
    n_axis_bits = bit_words.shape[1]
    gray_index = bit_words.astype(np.int64) @ (1 << np.arange(n_axis_bits - 1, -1, -1))
    binary_index = gray_index.copy()
    shifted = gray_index.copy()
    while True:
        shifted >>= 1
        if not np.any(shifted):
            break
        binary_index ^= shifted
    return binary_index


class QAMMapper:
    """Gray-labelled, peak-axis-normalized square QAM mapper.

    Parameters
    ----------
    M : int
        Square modulation order, M=4**p for integer p>=1; includes QPSK,
        16-QAM, 64-QAM, 256-QAM, 1024-QAM and higher orders. The current
        vectorized integer mapping supports up to M=2**62.
    symbol_rate : float
        Symbol rate [baud], independent of the common waveform grid.

    Attributes
    ----------
    bits_per_symbol : int
        Number of bits mapped to each complex symbol, log2(M).
    bits_per_axis : int
        Number of Gray-label bits per real-valued PAM axis.
    levels_per_axis : int
        Number of real amplitude levels L=sqrt(M).
    normalization : int
        Maximum absolute unscaled PAM level (L-1). Included for inspection;
        the output is divided by this factor, NOT by an Es factor.

    Notes
    -----
    Input bits are ordered as [I Gray label | Q Gray label] with the most
    significant Gray bit first on each axis. Mapping is deterministic,
    memoryless, and independent of the optical modulation device.
    """

    def __init__(self, M: int, symbol_rate: float) -> None:
        if isinstance(M, (bool, np.bool_)) or not isinstance(M, Integral):
            raise TypeError("M must be an integer modulation order.")
        M = int(M)
        # A square QAM constellation with 2**integer bits per axis requires
        # M=4**p. Keep indices exact in the NumPy int64 mapping engine.
        if M < 4 or (M & (M - 1)) or (M.bit_length() - 1) % 2:
            raise ValueError("M must be a power of four: 4, 16, 64, 256, ...")
        if M > 2**62:
            raise ValueError("M exceeds the exact int64 mapping range (2**62).")
        self.M = M
        self.symbol_rate = _positive_rate("symbol_rate", symbol_rate)
        self.bits_per_symbol = M.bit_length() - 1
        self.bits_per_axis = self.bits_per_symbol // 2
        self.levels_per_axis = math.isqrt(M)
        self.normalization = self.levels_per_axis - 1

    @property
    def mean_symbol_energy(self) -> float:
        """Theoretical Es for equiprobable symbols with |I|, |Q| <= 1."""
        L = self.levels_per_axis
        return 2.0 * (L + 1) / (3.0 * (L - 1))

    def map(self, bits: BitSignal) -> SymbolSignal:
        """Convert whole bit words into peak-axis-normalized QAM symbols.

        Parameters
        ----------
        bits : BitSignal
            Input binary sequence. Length must be divisible by log2(M).
            If provided, bit_rate metadata must equal symbol_rate*log2(M)
            for the current uncoded transmitter architecture.

        Returns
        -------
        SymbolSignal
            Gray-mapped complex symbols with I,Q levels in [-1,1] and the
            mapper's configured symbol rate.
        """
        if not isinstance(bits, BitSignal):
            raise TypeError("bits must be a BitSignal.")
        if bits.bits.size % self.bits_per_symbol:
            raise ValueError(
                f"Number of bits must be divisible by {self.bits_per_symbol} "
                f"for {self.M}-QAM; got {bits.bits.size}."
            )
        expected_bit_rate = self.symbol_rate * self.bits_per_symbol
        if bits.bit_rate is not None and not math.isclose(
            bits.bit_rate, expected_bit_rate, rel_tol=1e-10
        ):
            raise ValueError(
                f"bit_rate={bits.bit_rate:g} bit/s does not match "
                f"symbol_rate*log2(M)={expected_bit_rate:g} bit/s."
            )

        words = bits.bits.reshape(-1, self.bits_per_symbol)
        i_index = _gray_word_to_binary_index(words[:, :self.bits_per_axis])
        q_index = _gray_word_to_binary_index(words[:, self.bits_per_axis:])
        max_level = self.normalization
        i_levels = (2 * i_index - max_level).astype(np.float64) / max_level
        q_levels = (2 * q_index - max_level).astype(np.float64) / max_level
        return SymbolSignal(symbols=i_levels + 1j*q_levels,
                            symbol_rate=self.symbol_rate)
