"""Digital gain control on a pair of normalized real I/Q waveforms.

A shared multiplicative factor preserves I/Q gain balance.  The scaler is a
functional DSP operation before the DAC, not a separate analog component.

The AUTO configuration is a data-dependent peak-normalization reference,
not a physical per-frame automatic gain-control implementation. For repeated
realistic transmissions prefer a fixed gain chosen from a known signal class.
"""
import math
from numbers import Real
import numpy as np
from ..core.signals import ElectricalSignal


class DigitalScaler:
    """Scale both real I/Q branches using a COMMON nonnegative amplitude gain.

    Parameters
    ----------
    mode : {'fixed', 'auto'}, default 'fixed'
        Fixed applies `gain` regardless of waveform peaks. Auto selects the
        gain so that max(abs(I),abs(Q)) = 10**(-backoff_db/20), measured over
        the supplied arrays. When both are identically zero, auto gain is 1.
    gain : float, default 1.0
        Finite nonnegative amplitude gain; used only in fixed mode.
    backoff_db : float, default 0.0
        Nonnegative peak *amplitude* back-off from unit DAC input full-scale;
        only used in auto mode: 20*log10(1/target_peak) dB.

    Inputs / outputs
    ----------------
    `scale(i, q)` accepts two normalized real ElectricalSignals on the same
    SimulationGrid and returns a pair of normalized ElectricalSignals.
    The optional `gain_for(i, q)` provides the gain for inspection.

    No clipping occurs. In fixed mode the DAC can clip samples beyond ±1.
    The scaler does NOT act independently on each branch, which would alter
    the relative gain of the I/Q axes.
    """

    def __init__(self, mode='fixed', gain=1.0, backoff_db=0.0):
        if mode not in ('fixed', 'auto'):
            raise ValueError("mode must be 'fixed' or 'auto'.")
        for name,value in [('gain',gain),('backoff_db',backoff_db)]:
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):
                raise TypeError(f'{name} must be a real number.')
            if not math.isfinite(value):
                raise ValueError(f'{name} must be finite.')
        if gain < 0 or backoff_db < 0:
            raise ValueError('gain and backoff_db must be nonnegative.')
        if mode=='fixed' and backoff_db!=0:
            raise ValueError('backoff_db is only meaningful in auto mode.')
        if mode=='auto' and gain!=1:
            raise ValueError('gain is only meaningful in fixed mode.')
        self.mode=mode
        self.gain=float(gain)
        self.backoff_db=float(backoff_db)

    @staticmethod
    def _check(i,q):
        if not isinstance(i, ElectricalSignal) or not isinstance(q,ElectricalSignal):
            raise TypeError('I and Q must be ElectricalSignal objects.')
        if i.unit!='normalized' or q.unit!='normalized':
            raise ValueError("Both inputs must have unit='normalized'.")
        if i.grid!=q.grid:
            raise ValueError('I and Q must share an equivalent SimulationGrid.')

    def gain_for(self,i,q):
        """Return the dimensionless common factor that scale() will apply."""
        self._check(i,q)
        if self.mode=='fixed': return self.gain
        peak=max(float(np.max(np.abs(i.samples))), float(np.max(np.abs(q.samples))))
        if peak==0.0: return 1.0
        return 10.0**(-self.backoff_db/20.0)/peak

    def scale(self,i,q):
        """Scale two normalized branches, returning (I_scaled, Q_scaled)."""
        gain=self.gain_for(i,q)
        vi=ElectricalSignal(samples=i.samples*gain,grid=i.grid,unit='normalized')
        vq=ElectricalSignal(samples=q.samples*gain,grid=q.grid,unit='normalized')
        return vi,vq
