"""Configurable single-polarization IQ transmitter assembled from public blocks.

Transmitter is a *functional composition*, not a new optical/electrical
model. Its stages are identical to the corresponding standalone calls:

 bits -> mapper -> pulse shaper -> scaler -> optional predistorter
      -> DAC(I,Q) -> RF drivers(I,Q) -> IQ modulator <- CW laser

For periodic pulse shaping, the number of generated symbols must match an
integer number of complete symbol periods on the shared SimulationGrid.
A zero-boundary frame may have any symbol count; auto-generated frames use
ceil(symbol_rate*grid.T) to cover every sampled time instant.

A channel's Laser adds its optical frequency offset directly to the samples;
optical WDM superposition can be done by summing OpticalSignal.samples from
several transmitters that share an equivalent SimulationGrid.
"""

from dataclasses import dataclass
import math
from numbers import Integral

from ..core.grid import SimulationGrid
from ..core.signals import BitSignal, SymbolSignal, ElectricalSignal, OpticalSignal
from ..components.bit_generator import BitGenerator
from ..components.qam_mapper import QAMMapper
from ..components.pulse_shaper import PulseShaper
from ..components.digital_scaler import DigitalScaler
from ..components.predistorter import Predistorter
from ..components.dac import DAC
from ..components.rf_driver import RFDriver
from ..components.laser import Laser
from ..components.iq_modulator import IQModulator


@dataclass(frozen=True, eq=False)
class TransmissionTrace:
    """Read-only references to immutable signal snapshots at each stage.

    ``bits`` is None when the caller supplies already mapped symbols.
    ``predistorted_i/q`` are exactly the scaled signals when predistortion
    is disabled (no extra transform or copy is inserted).
    """

    bits: BitSignal | None
    symbols: SymbolSignal
    shaped_i: ElectricalSignal
    shaped_q: ElectricalSignal
    scaled_i: ElectricalSignal
    scaled_q: ElectricalSignal
    predistorted_i: ElectricalSignal
    predistorted_q: ElectricalSignal
    dac_i: ElectricalSignal
    dac_q: ElectricalSignal
    drive_i: ElectricalSignal
    drive_q: ElectricalSignal
    carrier: OpticalSignal
    optical: OpticalSignal


class Transmitter:
    """Single-polarization coherent transmitter using the existing blocks.

    Parameters
    ----------
    grid : SimulationGrid
        Shared sampling grid for all electrical and optical waveforms.
    M : int
        Square QAM order, 4**p, as understood by QAMMapper.
    symbol_rate : float
        Baud rate for this transmitter, independent of other WDM channels.
    bit_generator : BitGenerator, optional
        Random bit source; default is BitGenerator() (nondeterministic seed).
    pulse_shaper : PulseShaper, optional
        Default is time_rc, roll_off=0.5, periodic boundary, on ``grid``.
    digital_scaler : DigitalScaler, optional
        Default fixed gain 0.98 (small deterministic headroom). For RC/RRC peaks that exceed ±1, use
        DigitalScaler(mode='auto', backoff_db=...) or a calibrated fixed gain.
    predistortion : bool, default True
        Apply Predistorter between scaler and DAC when enabled. Disabling it
        leaves the physical MZM sine nonlinearity uncompensated.
    dac : DAC, optional
        Stateless converter reused on both I and Q, ideal by default.
    driver_i, driver_q : RFDriver, optional
        One per electrical branch. The default gains are set to
        IQModulator.vpi / DAC.full_scale_voltage, with zero bias and no
        voltage limits, so the ideal chain realizes V=Vpi*u.
    laser : Laser, optional
        Default: 0 dBm, zero relative frequency, zero phase linewidth.
    iq_modulator : IQModulator, optional
        Default: vpi=4 V, infinite extinction ratio, zero additional loss.

    Methods
    -------
    transmit(bits=None, *, n_symbols=None, carrier=None, return_trace=False)
        Generate/map bits and transmit the frame. With no input, generate a
        complete frame using this object's stateful BitGenerator.
    transmit_symbols(symbols, *, carrier=None, return_trace=False)
        Transmit already mapped QAM symbols of this transmitter's baud rate.

    Notes
    -----
    - The component instances remain public for inspection, experiment or
      substitution; the wrapper does not hide or reimplement their physics.
    - Either method accepts an external carrier on the same grid. Its field
      is used unchanged and the internal laser state is left untouched.
    - This class neither multiplexes WDM channels nor checks the full
      occupied optical spectrum against the Nyquist interval. Provide a
      sufficiently high grid.fs when configuring multiple offset carriers.
    """

    def __init__(
        self, grid: SimulationGrid, M: int, symbol_rate: float, *,
        bit_generator: BitGenerator | None = None,
        pulse_shaper: PulseShaper | None = None,
        digital_scaler: DigitalScaler | None = None,
        predistortion: bool = True,
        dac: DAC | None = None,
        driver_i: RFDriver | None = None,
        driver_q: RFDriver | None = None,
        laser: Laser | None = None,
        iq_modulator: IQModulator | None = None,
    ) -> None:
        if not isinstance(grid, SimulationGrid):
            raise TypeError('grid must be a SimulationGrid.')
        if not isinstance(predistortion, bool):
            raise TypeError('predistortion must be a bool.')
        self.grid = grid
        self.mapper = QAMMapper(M, symbol_rate)
        self.bit_generator = self._component(bit_generator, BitGenerator, 'bit_generator', BitGenerator())
        self.pulse_shaper = self._component(
            pulse_shaper, PulseShaper, 'pulse_shaper',
            PulseShaper(grid, pulse='time_rc', roll_off=0.5, boundary='periodic'),
        )
        if self.pulse_shaper.grid != grid:
            raise ValueError('pulse_shaper must use the transmitter SimulationGrid.')
        self.digital_scaler = self._component(digital_scaler, DigitalScaler, 'digital_scaler', DigitalScaler(mode='fixed', gain=0.98))
        self.predistortion = predistortion
        self.predistorter = Predistorter()
        self.dac = self._component(dac, DAC, 'dac', DAC())
        self.laser = self._component(laser, Laser, 'laser', Laser())
        self.iq_modulator = self._component(
            iq_modulator, IQModulator, 'iq_modulator', IQModulator(vpi=4.0)
        )
        default_gain = self.iq_modulator.vpi / self.dac.full_scale_voltage
        self.driver_i = self._component(driver_i, RFDriver, 'driver_i', RFDriver(gain=default_gain))
        self.driver_q = self._component(driver_q, RFDriver, 'driver_q', RFDriver(gain=default_gain))

    @staticmethod
    def _component(value, type_, name, default):
        if value is None:
            return default
        if not isinstance(value, type_):
            raise TypeError(f'{name} must be a {type_.__name__} or None.')
        return value

    @property
    def symbol_rate(self) -> float:
        return self.mapper.symbol_rate

    @property
    def bit_rate(self) -> float:
        """Uncoded bit rate [bit/s]; no FEC overhead modeled."""
        return self.symbol_rate * self.mapper.bits_per_symbol

    @property
    def frame_symbols(self) -> int:
        """Number of symbols for an automatically generated complete frame.

        Periodic shaping requires an integer frame_count=Rs*T. For zero
        boundaries, ceil(Rs*T) provides symbols covering the full frame.
        """
        exact = self.symbol_rate * self.grid.T
        nearest = round(exact)
        if self.pulse_shaper.boundary == 'periodic':
            if not math.isclose(exact, nearest, rel_tol=1e-12, abs_tol=1e-8):
                raise ValueError(
                    'Periodic framing requires symbol_rate * grid.T to be an '
                    'integer. Change grid, symbol_rate or set boundary="zero".'
                )
            n_symbols = int(nearest)
        else:
            # Resist numerical noise when the quotient is effectively an integer.
            n_symbols = int(nearest) if math.isclose(exact, nearest, rel_tol=1e-12, abs_tol=1e-8) else math.ceil(exact)
        if n_symbols < 1:
            raise ValueError('The simulation window contains fewer than one symbol.')
        return n_symbols

    def _check_carrier(self, carrier: OpticalSignal | None) -> None:
        if carrier is not None:
            if not isinstance(carrier, OpticalSignal):
                raise TypeError("carrier must be an OpticalSignal or None.")
            if carrier.grid != self.grid:
                raise ValueError("carrier must use the transmitter grid.")

    def transmit(self, bits: BitSignal | None = None, *, n_symbols: int | None = None,
                 carrier: OpticalSignal | None = None,
                 return_trace: bool = False) -> OpticalSignal | TransmissionTrace:
        """Generate or accept bits and return the output complex optical field.

        If ``bits`` is given, its length fixes the transmitted symbol count;
        the optional ``n_symbols`` must then agree with that length.
        If ``bits`` is None, ``n_symbols`` defaults to ``frame_symbols``.
        Input bits must be whole QAM words; ``bit_rate`` metadata, when
        present, is validated by QAMMapper.
        """
        self._check_carrier(carrier)
        if not isinstance(return_trace, bool):
            raise TypeError('return_trace must be a bool.')
        if n_symbols is not None:
            if isinstance(n_symbols, bool) or not isinstance(n_symbols, Integral):
                raise TypeError('n_symbols must be a positive integer or None.')
            if n_symbols < 1:
                raise ValueError('n_symbols must be positive.')
            n_symbols = int(n_symbols)
        if bits is None:
            if n_symbols is None:
                n_symbols = self.frame_symbols
            bits = self.bit_generator.generate(
                n_symbols * self.mapper.bits_per_symbol, bit_rate=self.bit_rate
            )
        elif not isinstance(bits, BitSignal):
            raise TypeError('bits must be a BitSignal or None.')
        if n_symbols is not None and len(bits.bits) != n_symbols * self.mapper.bits_per_symbol:
            raise ValueError('n_symbols does not match the supplied bit count and M.')
        symbols = self.mapper.map(bits)
        return self._transmit_symbols(symbols, bits=bits, carrier=carrier, return_trace=return_trace)

    def transmit_symbols(self, symbols: SymbolSignal, *,
                         carrier: OpticalSignal | None = None,
                         return_trace: bool = False) -> OpticalSignal | TransmissionTrace:
        """Transmit a caller-supplied symbol frame with matching symbol rate."""
        if not isinstance(symbols, SymbolSignal):
            raise TypeError('symbols must be a SymbolSignal.')
        self._check_carrier(carrier)
        if not isinstance(return_trace, bool):
            raise TypeError('return_trace must be a bool.')
        if not math.isclose(symbols.symbol_rate, self.symbol_rate, rel_tol=1e-12):
            raise ValueError('SymbolSignal.symbol_rate must match this transmitter.')
        return self._transmit_symbols(symbols, bits=None, carrier=carrier, return_trace=return_trace)

    def _transmit_symbols(self, symbols: SymbolSignal, *, bits: BitSignal | None,
                          carrier: OpticalSignal | None, return_trace: bool) -> OpticalSignal | TransmissionTrace:
        shaped_i, shaped_q = self.pulse_shaper.shape(symbols)
        scaled_i, scaled_q = self.digital_scaler.scale(shaped_i, shaped_q)
        if self.predistortion:
            pred_i, pred_q = self.predistorter.predistort(scaled_i, scaled_q)
        else:
            pred_i, pred_q = scaled_i, scaled_q
        dac_i = self.dac.convert(pred_i)
        dac_q = self.dac.convert(pred_q)
        drive_i = self.driver_i.drive(dac_i)
        drive_q = self.driver_q.drive(dac_q)
        if carrier is None:
            carrier = self.laser.emit(self.grid)
        optical = self.iq_modulator.modulate(carrier, drive_i, drive_q)
        if not return_trace:
            return optical
        return TransmissionTrace(
            bits, symbols, shaped_i, shaped_q, scaled_i, scaled_q,
            pred_i, pred_q, dac_i, dac_q, drive_i, drive_q, carrier, optical,
        )
