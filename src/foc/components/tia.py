"""Ideal, memoryless transimpedance amplifier for a single photocurrent branch.

The receiver's balanced optical front end produces ElectricalSignal(unit='A').
The TIA converts current to voltage without changing the simulation grid:

    v[n] = Z_T * i[n]     [V],  where Z_T is the effective transimpedance [ohm].

This reference implementation uses a positive signed-gain convention, i.e.
a non-inverting effective gain for the IQ branch. Practical circuit
implementations may invert the polarity; that sign is not modelled here.

There is no electrical noise, optical shot noise, saturation, offset,
frequency response, group delay or additional sampler. These will be
explicitly modeled in future receiver studies, not silently emulated.
"""

import math
from numbers import Real
import numpy as np

from ..core.signals import ElectricalSignal


class TIA:
    """Convert one real balanced photocurrent into a real voltage waveform.

    Parameters
    ----------
    transimpedance_ohm : float
        Finite, strictly positive effective transimpedance in V/A = ohm.

    Methods
    -------
    amplify(current: ElectricalSignal) -> ElectricalSignal
        Only ElectricalSignal(unit='A') is accepted. Output is unit='V'
        with the same samples count and SimulationGrid. No clipping,
        normalizing or filtering occurs, even at high voltages.

    An identical TIA instance can be reused on each I/Q branch; separate
    instances allow explicit branch gain imbalance in an experiment.
    """

    def __init__(self, transimpedance_ohm: float = 500.0):
        if isinstance(transimpedance_ohm, (bool, np.bool_)) or not isinstance(transimpedance_ohm, Real):
            raise TypeError('transimpedance_ohm must be a real scalar in ohms.')
        if not math.isfinite(transimpedance_ohm) or transimpedance_ohm <= 0:
            raise ValueError('transimpedance_ohm must be finite and strictly positive.')
        self.transimpedance_ohm = float(transimpedance_ohm)

    def amplify(self, current: ElectricalSignal) -> ElectricalSignal:
        """Return v[n] = Z_T i[n], without a hidden change of units."""
        if not isinstance(current, ElectricalSignal):
            raise TypeError('current must be an ElectricalSignal.')
        if current.unit != 'A':
            raise ValueError("TIA input must have unit='A' (photocurrent).")
        return ElectricalSignal(self.transimpedance_ohm*current.samples, current.grid, unit='V')
