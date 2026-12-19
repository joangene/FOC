"""One carrier, two IQ modulation paths and an aligned Jones output."""

from dataclasses import dataclass

from ..components.laser import Laser
from ..components.passive_optics import OpticalSplitter, PolarizationBeamCombiner
from ..core.jones import JonesOpticalSignal
from ..core.signals import BitSignal, OpticalSignal, SymbolSignal
from .transmitter import TransmissionTrace, Transmitter


@dataclass(frozen=True, eq=False)
class DPTransmissionTrace:
    """Full laser field, both SP traces and the combined output."""

    carrier: OpticalSignal
    x: TransmissionTrace
    y: TransmissionTrace
    optical: JonesOpticalSignal


class DPTransmitter:
    """Compose two equal-rate and equal-order transmitters on one grid.

    The shared laser power is specified before the ideal splitter. The laser
    objects inside the SP paths are bypassed. The output retains the effects
    of both modulators, without any implicit launch power normalization.
    Use separate random bit sources with different seeds for independent data.
    Explicit bit or symbol inputs may intentionally carry identical patterns.
    """

    def __init__(self, x: Transmitter, y: Transmitter, *, laser: Laser | None = None):
        if not isinstance(x, Transmitter) or not isinstance(y, Transmitter):
            raise TypeError("x and y must be Transmitter instances.")
        if x.grid != y.grid:
            raise ValueError("X and Y must share the same grid.")
        if x.mapper.M != y.mapper.M or x.symbol_rate != y.symbol_rate:
            raise ValueError("X and Y must have the same M and symbol_rate.")
        if laser is not None and not isinstance(laser, Laser):
            raise TypeError("laser must be a Laser or None.")
        self.x, self.y = x, y
        self.laser = Laser() if laser is None else laser
        self.grid = x.grid
        self.splitter = OpticalSplitter()
        self.combiner = PolarizationBeamCombiner()

    @property
    def symbol_rate(self) -> float:
        """Baud rate on each axis."""
        return self.x.symbol_rate

    @property
    def bit_rate(self) -> float:
        """Aggregate uncoded rate of both axes [bit/s]."""
        return self.x.bit_rate + self.y.bit_rate

    def transmit(self, bits_x: BitSignal | None = None, bits_y: BitSignal | None = None,
                 *, n_symbols: int | None = None,
                 return_trace: bool = False) -> JonesOpticalSignal | DPTransmissionTrace:
        """Generate two frames or supply two equal-length bit sequences."""
        if bits_x is None and bits_y is None:
            a, b = self.x.bit_generator, self.y.bit_generator
            if a is b or (a.mode == b.mode == "random" and a.seed is not None and a.seed == b.seed):
                raise ValueError("Use separate bit generators and distinct random seeds.")
        else:
            if not isinstance(bits_x, BitSignal) or not isinstance(bits_y, BitSignal):
                raise TypeError("Supply both BitSignal inputs or neither.")
            if len(bits_x.bits) != len(bits_y.bits):
                raise ValueError("X and Y bit counts must match.")
        return self._emit(self.x.transmit, self.y.transmit, bits_x, bits_y,
                          return_trace, n_symbols=n_symbols)

    def transmit_symbols(self, symbols_x: SymbolSignal, symbols_y: SymbolSignal, *,
                         return_trace: bool = False) -> JonesOpticalSignal | DPTransmissionTrace:
        """Modulate two mapped sequences using a single laser emission."""
        if not isinstance(symbols_x, SymbolSignal) or not isinstance(symbols_y, SymbolSignal):
            raise TypeError("Supply two SymbolSignal inputs.")
        if len(symbols_x.symbols) != len(symbols_y.symbols):
            raise ValueError("X and Y symbol counts must match.")
        return self._emit(self.x.transmit_symbols, self.y.transmit_symbols,
                          symbols_x, symbols_y, return_trace)

    def _emit(self, send_x, send_y, data_x, data_y, return_trace, **kwargs):
        if not isinstance(return_trace, bool):
            raise TypeError("return_trace must be a bool.")
        carrier = self.laser.emit(self.grid)
        cx, cy = self.splitter.split(carrier)
        x = send_x(data_x, carrier=cx, return_trace=return_trace, **kwargs)
        y = send_y(data_y, carrier=cy, return_trace=return_trace, **kwargs)
        if return_trace:
            return DPTransmissionTrace(carrier, x, y, self.combiner.combine(x.optical, y.optical))
        return self.combiner.combine(x, y)
