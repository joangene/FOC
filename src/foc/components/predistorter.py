"""Digital arcsine predistortion for an ideal push-pull Mach–Zehnder modulator.

Input/output are dimensionless, sampled, REAL I and Q branches. This
functional DSP block belongs after DigitalScaler and before the DAC.
It compensates sin(pi*V/(2*Vpi)) exactly only when the whole downstream
DAC + RF driver chain realizes V = Vpi*u without distortion or bias.
"""

import numpy as np
from ..core.signals import ElectricalSignal


class Predistorter:
    """Inverse memoryless ideal MZM law, separately on both I/Q branches.

    For target x in [-1,1], returns u = (2/pi) * arcsin(x), also in [-1,1].
    No automatic scaling, physical clipping, quantization, equalization or
    attempts to invert finite extinction ratio are performed. Floating-point
    deviations at the ideal ±1 domain endpoints (≤32 eps) are snapped to
    the endpoint to avoid rejecting a mathematically valid waveform.
    """

    def predistort(self, i: ElectricalSignal, q: ElectricalSignal):
        """Return predistorted (I,Q) normalized ElectricalSignal objects."""
        if not isinstance(i, ElectricalSignal) or not isinstance(q, ElectricalSignal):
            raise TypeError('I and Q must be ElectricalSignal objects.')
        if i.unit != 'normalized' or q.unit != 'normalized':
            raise ValueError("Predistorter requires inputs with unit='normalized'.")
        if i.grid != q.grid:
            raise ValueError('I and Q must share an equivalent SimulationGrid.')
        tolerance = 32*np.finfo(float).eps
        if (np.max(np.abs(i.samples)) > 1 + tolerance or
                np.max(np.abs(q.samples)) > 1 + tolerance):
            raise ValueError('Predistorter requires samples within [-1, 1]; use DigitalScaler first.')
        # IEEE round-off correction at exact mathematical ±1 only: a signal
        # truly outside the predistortable range remains a hard error.
        ui = (2/np.pi)*np.arcsin(np.clip(i.samples, -1, 1))
        uq = (2/np.pi)*np.arcsin(np.clip(q.samples, -1, 1))
        return (ElectricalSignal(ui, i.grid, 'normalized'),
                ElectricalSignal(uq, q.grid, 'normalized'))
