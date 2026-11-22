"""Rectangular or causal-analog-response Bessel-4 electrical low-pass filter.

The rectangular reference is an ideal zero-phase brick-wall response. The
fourth-order Bessel-Thomson choice uses its *complex* analog frequency response
with a -3 dB magnitude cutoff. It preserves the near-constant passband group
delay instead of applying an artificial zero-phase magnitude-only response.

Both are applied by FFT circular convolution to the periodic simulation frame.
The Bessel response therefore represents the steady-state periodically extended
signal, not zero-initial-condition transients of a physical continuous-time
filter. Its propagation delay is *not* automatically removed from the output:
users must adjust known symbol timing and, if needed, whole-symbol alignment.

Filtering already-sampled voltages cannot undo aliasing. The SimulationGrid
must resolve wanted/unwanted electrical frequencies before the LPF.
"""

import math
from numbers import Real

import numpy as np

from ..core.grid import SimulationGrid
from ..core.signals import ElectricalSignal


# A reverse fourth-order Bessel polynomial has denominator
# z**4 + 10*z**3 + 45*z**2 + 105*z + 105 and DC group delay = 1
# in the normalized radian-frequency variable z. This scaling makes the
# response -3.0103 dB at f == cutoff_frequency_hz (amplitude 1/sqrt(2)).
_BESSEL4_3DB_SCALE = 2.1139176749042194


class ElectricalLowPassFilter:
    """Apply a rectangular or fourth-order Bessel LPF to one voltage branch.

    Parameters
    ----------
    cutoff_frequency_hz : float
        Strictly positive, finite cutoff [Hz]. For a given input grid the
        cutoff must be strictly below the Nyquist frequency ``fs / 2``.
        For ``response='bessel4'``, the cutoff is the -3 dB *power* point;
        for ``'rectangular'``, it is the ideal brick-wall edge.
    response : {'rectangular', 'bessel4'}
        Frequency-response model. The default preserves the original
        ideal-rectangular behavior and all existing call sites.

    Methods
    -------
    frequency_response(grid: SimulationGrid) -> np.ndarray
        Read-only positive-frequency *complex* transfer-function samples,
        ordered as ``np.fft.rfftfreq(grid.N) * grid.fs``. The rectangular
        reference returns a real-valued array for backward compatibility.
    filter(voltage: ElectricalSignal) -> ElectricalSignal
        Accept ``ElectricalSignal(unit='V')`` and return a fresh voltage signal
        on exactly the same grid, without resampling or changing the gain.
    dc_group_delay_s : float
        Low-frequency group delay of the response, in seconds. This is a
        useful timing reference, not an automatic timing correction.
    """

    def __init__(self, cutoff_frequency_hz: float, *, response: str = "rectangular"):
        if isinstance(cutoff_frequency_hz, (bool, np.bool_)) or not isinstance(cutoff_frequency_hz, Real):
            raise TypeError("cutoff_frequency_hz must be a real scalar in Hz.")
        if not math.isfinite(cutoff_frequency_hz) or cutoff_frequency_hz <= 0:
            raise ValueError("cutoff_frequency_hz must be finite and strictly positive.")
        if not isinstance(response, str):
            raise TypeError("response must be 'rectangular' or 'bessel4'.")
        if response not in ("rectangular", "bessel4"):
            raise ValueError("response must be 'rectangular' or 'bessel4'.")
        self.cutoff_frequency_hz = float(cutoff_frequency_hz)
        self.response = response

    @property
    def dc_group_delay_s(self) -> float:
        """Low-frequency group delay, before any symbol-timing adjustment."""
        if self.response == "rectangular":
            return 0.0
        return _BESSEL4_3DB_SCALE / (2 * math.pi * self.cutoff_frequency_hz)

    def frequency_response(self, grid: SimulationGrid) -> np.ndarray:
        """Return transfer-function samples at nonnegative FFT frequencies."""
        if not isinstance(grid, SimulationGrid):
            raise TypeError("grid must be a SimulationGrid.")
        if self.cutoff_frequency_hz >= grid.fs / 2:
            raise ValueError("cutoff_frequency_hz must be below the grid Nyquist frequency (fs/2).")
        # Scale the normalized FFT bins directly, consistently with grid.f.
        # This also avoids round-off at a cutoff that lies exactly on a bin.
        frequencies = np.fft.rfftfreq(grid.N) * grid.fs
        if self.response == "rectangular":
            response = (frequencies <= self.cutoff_frequency_hz).astype(float)
        else:
            z = (1j * _BESSEL4_3DB_SCALE / self.cutoff_frequency_hz) * frequencies
            response = 105.0 / np.polyval([1, 10, 45, 105, 105], z)
            # The real-valued Nyquist FFT bin has no distinct negative partner.
            # Its imaginary component cannot be represented in a real waveform.
            response[-1] = response[-1].real
        response.flags.writeable = False
        return response

    def filter(self, voltage: ElectricalSignal) -> ElectricalSignal:
        """Filter a real voltage waveform with unit DC gain and its model phase."""
        if not isinstance(voltage, ElectricalSignal):
            raise TypeError("voltage must be an ElectricalSignal.")
        if voltage.unit != "V":
            raise ValueError("ElectricalLowPassFilter input must have unit='V'.")
        h = self.frequency_response(voltage.grid)
        spectrum = np.fft.rfft(voltage.samples)
        filtered = np.fft.irfft(spectrum * h, n=voltage.grid.N)
        return ElectricalSignal(filtered, voltage.grid, unit="V")
