"""Polarization-diverse coherent acquisition and aligned-axis decisions."""

from dataclasses import dataclass

from ..components.passive_optics import OpticalSplitter, PolarizationBeamSplitter
from ..core.jones import JonesOpticalSignal
from ..core.signals import BitSignal, OpticalSignal
from .coherent_receiver import AcquisitionTrace, CoherentReceiver, ReceptionTrace


@dataclass(frozen=True, eq=False)
class DPReceptionTrace:
    """Input field, full LO before splitting and two complete receiver traces."""

    signal: JonesOpticalSignal
    lo: OpticalSignal
    x: ReceptionTrace
    y: ReceptionTrace


class DPCoherentReceiver:
    """Connect a PBS and a shared local oscillator to two SP receivers.

    Supply the full unsplit LO field. Each detected beat uses half of its
    power. The signal PBS only selects the two basis components. The caller
    controls both SP configurations, including optional receiver noise.
    Use separate noise seeds to obtain independent realizations.

    Use acquire() for external waveform DSP. Direct receive() assumes aligned
    axes, known gain, correct timing, phase and frequency, and a waveform
    ready for sampling. No automatic CD correction, matched filtering,
    polarization tracking or MIMO equalization is applied.
    """

    def __init__(self, x: CoherentReceiver, y: CoherentReceiver):
        if not isinstance(x, CoherentReceiver) or not isinstance(y, CoherentReceiver):
            raise TypeError("x and y must be CoherentReceiver instances.")
        if x.M != y.M or x.symbol_rate != y.symbol_rate:
            raise ValueError("X and Y must have the same M and symbol_rate.")
        nx, ny = x.receiver_noise, y.receiver_noise
        if (nx is not None and ny is not None and nx is not ny
                and nx.seed is not None and nx.seed == ny.seed):
            raise ValueError("Use distinct receiver noise seeds for X and Y.")
        self.x, self.y = x, y
        self.pbs = PolarizationBeamSplitter()
        self.splitter = OpticalSplitter()

    @property
    def symbol_rate(self) -> float:
        """Baud rate on each axis."""
        return self.x.symbol_rate

    @property
    def bit_rate(self) -> float:
        """Aggregate uncoded rate of both axes [bit/s]."""
        return self.x.bit_rate + self.y.bit_rate

    def _ports(self, signal: JonesOpticalSignal, lo: OpticalSignal):
        if not isinstance(signal, JonesOpticalSignal) or not isinstance(lo, OpticalSignal):
            raise TypeError("Expected a JonesOpticalSignal and a scalar OpticalSignal LO.")
        if signal.grid != lo.grid:
            raise ValueError("Signal and LO must share the same grid.")
        sx, sy = self.pbs.split(signal)
        lx, ly = self.splitter.split(lo)
        return (sx, lx), (sy, ly)

    def acquire(self, signal: JonesOpticalSignal, lo: OpticalSignal
                ) -> tuple[AcquisitionTrace, AcquisitionTrace]:
        """Return X and Y acquisitions up to the ADC, without making decisions."""
        x, y = self._ports(signal, lo)
        return self.x.acquire(*x), self.y.acquire(*y)

    def receive(self, signal: JonesOpticalSignal, lo: OpticalSignal, *,
                reference_gain: float | tuple[float, float],
                return_trace: bool = False, max_symbols: int | None = None
                ) -> tuple[BitSignal, BitSignal] | DPReceptionTrace:
        """Use a common gain or (gain_x, gain_y) in V per QAM coordinate.

        Output order is X, Y. Each BitSignal retains its per-axis bit rate.
        This call performs a fresh acquisition, including any optional noise.
        """
        if not isinstance(return_trace, bool):
            raise TypeError("return_trace must be a bool.")
        if isinstance(reference_gain, tuple):
            if len(reference_gain) != 2:
                raise ValueError("reference_gain must be a scalar or an (X, Y) pair.")
            gx, gy = reference_gain
        else:
            gx = gy = reference_gain
        # Check both gains before advancing either noise generator.
        self.x.amplitude_normalizer._gain(gx)
        self.y.amplitude_normalizer._gain(gy)
        x, y = self._ports(signal, lo)
        a = self.x.receive(*x, reference_gain=gx, return_trace=return_trace, max_symbols=max_symbols)
        b = self.y.receive(*y, reference_gain=gy, return_trace=return_trace, max_symbols=max_symbols)
        if return_trace:
            return DPReceptionTrace(signal, lo, a, b)
        return a, b
