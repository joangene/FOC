"""Ideal single-polarization 90-degree coherent hybrid + balanced photodetection.

Inputs are two complex optical envelopes on the SAME simulation grid, both
in sqrt(W): the received signal and the local oscillator (LO). Their relative
optical carrier frequencies and phase processes are already in their samples.

For an ideal lossless 90-degree hybrid, let:
    E_I+ = (E_s + E_LO)/2,      E_I- = (E_s - E_LO)/2
    E_Q+ = (E_s + 1j*E_LO)/2, E_Q- = (E_s - 1j*E_LO)/2

The two pairs of matched photodiodes of responsivity R [A/W] generate
balanced currents:
    i_I = R * (|E_I+|**2 - |E_I-|**2) = R Re(E_s * conj(E_LO))
    i_Q = R * (|E_Q+|**2 - |E_Q-|**2) = R Im(E_s * conj(E_LO))

Thus i_I + j*i_Q = R * E_s * conj(E_LO), in amperes. The absence of a
factor of two in this formula is intentional: each arm of the 90-degree
hybrid includes its ideal power splitting.

No optical/electrical noise, photodiode bandwidth, RIN, shot noise, thermal
noise, hybrid imbalance, TIA, ADC, polarization mixing or carrier recovery
is included at this stage. The sign of Q defines the IQ phase convention.
"""

import math
from numbers import Real

import numpy as np

from ..core.signals import ElectricalSignal, OpticalSignal


class CoherentFrontend:
    """Ideal 90-degree optical hybrid and two balanced photoreceivers.

    Parameters
    ----------
    responsivity : float, default 1.0
        Matched photodiode responsivity [A/W]. Strictly positive and finite.

    Methods
    -------
    detect(signal, lo) -> (i, q)
        The signal and the local oscillator must be OpticalSignal objects
        with the same SimulationGrid. Each output is a real ElectricalSignal
        with unit='A'; there is no gain normalization or phase derotation.

    Notes
    -----
    This is the single-polarization, noiseless, perfectly balanced limit.
    The LO may have nonzero frequency offset, phase offset and phase noise:
    these are inherited from its *optical samples* rather than specified
    as additional frontend parameters. Two actual Laser objects can be used
    to construct the signal and LO fields on the common grid.
    """

    def __init__(self, responsivity: float = 1.0):
        if isinstance(responsivity, (bool, np.bool_)) or not isinstance(responsivity, Real):
            raise TypeError('responsivity must be a real number in A/W.')
        if not math.isfinite(responsivity) or responsivity <= 0:
            raise ValueError('responsivity must be finite and strictly positive.')
        self.responsivity = float(responsivity)

    def detect(self, signal: OpticalSignal, lo: OpticalSignal) -> tuple[ElectricalSignal, ElectricalSignal]:
        """Return measured balanced photocurrents (I, Q) in amperes."""
        if not isinstance(signal, OpticalSignal):
            raise TypeError('signal must be an OpticalSignal.')
        if not isinstance(lo, OpticalSignal):
            raise TypeError('lo must be an OpticalSignal.')
        if signal.grid != lo.grid:
            raise ValueError('signal and LO must share the same SimulationGrid.')
        beat = self.responsivity * signal.samples * np.conj(lo.samples)
        return (ElectricalSignal(beat.real, signal.grid, 'A'),
                ElectricalSignal(beat.imag, signal.grid, 'A'))
