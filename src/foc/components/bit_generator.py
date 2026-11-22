"""Random, binary PRBS and binary / symbol-alphabet De Bruijn sources.

The BitGenerator creates BitSignal objects. It does not depend on the shared
SimulationGrid: bits are generated before mapping and pulse shaping. The
optional bit rate is metadata, not a sampling clock.
"""

from numbers import Integral

import numpy as np

from ..core.signals import BitSignal


# Primitive feedback masks for a right-shifting Galois LFSR (orders 1-30).
_MASKS = {
    1: 0x1, 2: 0x3, 3: 0x6, 4: 0xC, 5: 0x14, 6: 0x30,
    7: 0x60, 8: 0xB8, 9: 0x110, 10: 0x240, 11: 0x500,
    12: 0x829, 13: 0x100D, 14: 0x2015, 15: 0x6000,
    16: 0xB400, 17: 0x12000, 18: 0x20400, 19: 0x40023,
    20: 0x90000, 21: 0x140000, 22: 0x300000,
    23: 0x420000, 24: 0xE10000, 25: 0x1200000,
    26: 0x2000023, 27: 0x4000013, 28: 0x9000000,
    29: 0x14000000, 30: 0x20000029,
}

_MAX_KARY_PERIOD_SYMBOLS = 1 << 20


def _debruijn_symbols(alphabet_size: int, order: int) -> np.ndarray:
    """Construct a cyclic k-ary De Bruijn word using the FKM algorithm.

    Every length-order window occurs once, including cyclic wraparound.
    The result consists of integer symbol labels, not constellation points.
    """
    a = [0] * (alphabet_size * order + 1)
    sequence: list[int] = []

    def visit(t: int, p: int) -> None:
        if t > order:
            if order % p == 0:
                sequence.extend(a[1:p + 1])
            return
        a[t] = a[t - p]
        visit(t + 1, p)
        for label in range(a[t - p] + 1, alphabet_size):
            a[t] = label
            visit(t + 1, t)

    visit(1, 1)
    return np.asarray(sequence, dtype=np.uint32)


class BitGenerator:
    """Generate random bits, binary PRBS, or De Bruijn test patterns.

    Parameters
    ----------
    seed : int or None, optional
        For ``random``, NumPy RNG seed (None is nondeterministic).
        For binary periodic modes, nonzero LFSR state (None selects state 1).
        For nonbinary De Bruijn, initial cyclic symbol offset
        (None selects offset zero).
    mode : {'random', 'prbs', 'debruijn'}
        Random Bernoulli bits, maximal-length PRBS (2**order - 1), or
        binary De Bruijn (2**order, including the all-zero word).
    order : int
        LFSR order in bits, or De Bruijn context length in alphabet symbols,
        1 to 30. Validated but unused for ``random`` mode.
    bits_per_symbol : int
        Alphabet width, 1 to 16 bits. The default 1 preserves the original
        binary generators. For nonbinary De Bruijn, the alphabet has
        M=2**bits_per_symbol distinct symbol labels. Nonbinary PRBS is not
        supported; random always generates independent bits.

    Notes
    -----
    All modes are *stateful*: consecutive calls continue the same stream.
    In a complete De Bruijn cycle, each length-order *symbol* word occurs
    exactly once with cyclic wraparound. Nonbinary labels are serialized
    MSB-first into a BitSignal; a matching QAMMapper can map these labels
    to complex constellation points.

    The period property is expressed in bits; period_symbols is the cycle
    length in alphabet symbols. Nonbinary cycles are precomputed with a
    limit of 2**20 symbols. The seed selects a phase. No mode is secure.
    """

    def __init__(
        self, seed: int | None = None, *, mode: str = "random",
        order: int = 7, bits_per_symbol: int = 1,
    ) -> None:
        if seed is not None:
            if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
                raise TypeError("seed must be a nonnegative integer or None.")
            if seed < 0:
                raise ValueError("seed must be nonnegative.")
            seed = int(seed)
        if not isinstance(mode, str) or mode not in ("random", "prbs", "debruijn"):
            raise ValueError("mode must be 'random', 'prbs', or 'debruijn'.")
        if isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral):
            raise TypeError("order must be an integer from 1 to 30.")
        order = int(order)
        if order not in _MASKS:
            raise ValueError("order must be between 1 and 30.")
        if isinstance(bits_per_symbol, (bool, np.bool_)) or not isinstance(bits_per_symbol, Integral):
            raise TypeError("bits_per_symbol must be an integer from 1 to 16.")
        bits_per_symbol = int(bits_per_symbol)
        if not 1 <= bits_per_symbol <= 16:
            raise ValueError("bits_per_symbol must be between 1 and 16.")
        if mode == "prbs" and bits_per_symbol != 1:
            raise ValueError("PRBS is binary only; use debruijn for symbol alphabets.")
        self.mode = mode
        self.order = order
        self.bits_per_symbol = bits_per_symbol
        self.alphabet_size = 1 << bits_per_symbol
        self._symbol_cycle_bits = None
        self._cycle_cursor = 0
        if mode == "debruijn" and bits_per_symbol > 1:
            self.seed = 0 if seed is None else seed
            symbol_period = 1 << (order * bits_per_symbol)
            if symbol_period > _MAX_KARY_PERIOD_SYMBOLS:
                raise ValueError(
                    "Nonbinary De Bruijn period exceeds the 2**20-symbol limit; "
                    "reduce order or bits_per_symbol."
                )
            symbols = _debruijn_symbols(self.alphabet_size, order)
            if symbols.size != symbol_period:
                raise RuntimeError("De Bruijn construction did not complete its period.")
            shifts = np.arange(bits_per_symbol - 1, -1, -1, dtype=np.uint64)
            self._symbol_cycle_bits = ((symbols[:, None] >> shifts) & 1).astype(np.uint8).ravel()
            self._cycle_cursor = (self.seed % symbol_period) * bits_per_symbol
            self.seed = int(self.seed)
            self._rng = None
            self._state = None
            self._mask = None
            self._zero_run = 0
            self._pending_zero = False
            return

        self.seed = seed if mode == "random" else (1 if seed is None else seed)
        self._rng = np.random.default_rng(seed) if mode == "random" else None
        self._state = None
        self._mask = None
        self._zero_run = 0
        self._pending_zero = False
        if mode != "random":
            if not 1 <= self.seed < (1 << order):
                raise ValueError("PRBS/DeBruijn seed must be in [1, 2**order - 1].")
            self._state = self.seed
            self._mask = _MASKS[order]
            if mode == "debruijn" and order > 1:
                self._zero_run = self._preceding_zeros(self._state)

    @property
    def period(self) -> int | None:
        """Sequence period in bits, or None for the random mode."""
        if self._symbol_cycle_bits is not None:
            return int(self._symbol_cycle_bits.size)
        return None if self.mode == "random" else (1 << self.order) - (self.mode == "prbs")

    @property
    def period_symbols(self) -> int | None:
        """Cycle length in alphabet symbols (one bit per symbol by default)."""
        period = self.period
        return None if period is None else period // self.bits_per_symbol

    def _preceding_zeros(self, state: int) -> int:
        """Initialize the zero-run counter at an arbitrary LFSR phase."""
        count = 0
        full_mask = (1 << self.order) - 1
        while count < self.order - 1:
            low = (state >> (self.order - 1)) & 1
            previous = (((state ^ (self._mask if low else 0)) << 1) | low) & full_mask
            if previous & 1:
                break
            count += 1
            state = previous
        # A run of N-1 zeros ended before the starting phase: the extra
        # zero belongs just before the first generated bit.
        return 0 if count == self.order - 1 else count

    def _next_lfsr_bit(self) -> int:
        bit = self._state & 1
        self._state = (self._state >> 1) ^ (self._mask if bit else 0)
        return bit

    def generate(self, n_bits: int, *, bit_rate: float | None = None) -> BitSignal:
        """Generate ``n_bits`` successive bits.

        Parameters
        ----------
        n_bits : int
            Positive number of bits to generate.
        bit_rate : float or None, optional
            Rate [bit/s] to attach to the output BitSignal. This is only
            metadata: it does not change the sampled bit sequence. The
            enclosing Transmitter can supply it when that rate is known.

        Returns
        -------
        BitSignal
            An immutable snapshot of the generated 0/1 array.
        """
        if isinstance(n_bits, (bool, np.bool_)) or not isinstance(n_bits, Integral):
            raise TypeError("n_bits must be a positive integer.")
        if n_bits <= 0:
            raise ValueError("n_bits must be a positive integer.")
        if self._symbol_cycle_bits is not None:
            period = self._symbol_cycle_bits.size
            indices = (np.arange(int(n_bits), dtype=np.int64) + self._cycle_cursor) % period
            bits = self._symbol_cycle_bits[indices]
            self._cycle_cursor = (self._cycle_cursor + int(n_bits)) % period
        elif self.mode == "random":
            # int32 draws maintain call-boundary invariance with NumPy.
            bits = self._rng.integers(0, 2, size=int(n_bits), dtype=np.int32)
        else:
            bits = np.empty(int(n_bits), dtype=np.uint8)
            for i in range(int(n_bits)):
                if self._pending_zero:
                    bits[i] = 0
                    self._pending_zero = False
                    continue
                bit = self._next_lfsr_bit()
                bits[i] = bit
                if self.mode == "debruijn":
                    if self.order == 1:
                        self._pending_zero = True
                    elif bit:
                        self._zero_run = 0
                    else:
                        self._zero_run += 1
                        if self._zero_run == self.order - 1:
                            self._pending_zero = True
                            self._zero_run = 0
        return BitSignal(bits=bits, bit_rate=bit_rate)
