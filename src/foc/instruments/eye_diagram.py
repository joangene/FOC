"""Eye-diagram instrument for electrical waveforms and optical power.

An EyeDiagram displays many consecutive symbol-centered waveform windows
on a common time axis. It is a *non-invasive visualization instrument*,
not a timing-recovery system, photodiode, electrical filter, or receiver.

Inputs: one real ElectricalSignal, two real ElectricalSignal I/Q branches,
or one OpticalSignal measured as instantaneous power |A[n]|**2 in W.
Symbol rate and timing reference are explicitly supplied. Integer and
fractional samples/symbol are supported by shape-preserving cubic
interpolation of sampled quantities; no gain normalization or extrapolation is performed.
"""

from dataclasses import dataclass
from numbers import Integral, Real
import math

import numpy as np

from ..core.signals import ElectricalSignal, OpticalSignal


def _positive_real(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f'{name} must be a real numeric scalar.')
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive.')
    return float(value)


def _integer(name, value, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f'{name} must be an integer.')
    if value < minimum:
        raise ValueError(f'{name} must be >= {minimum}.')
    return int(value)


def _readonly(values):
    out = np.array(values, dtype=float, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError('Eye data must be finite.')
    out.flags.writeable = False
    return out


def _monotone_sample(values, positions):
    """Shape-preserving cubic interpolation (uniform-grid PCHIP).

    For nonnegative optical-power samples, avoids the nonphysical negative
    power values / spurious peaks that a generic cubic Hermite can produce
    near a sharp rise or a flat zero-power region. No extrapolation.
    """
    n=len(values)
    if n<2:
        raise ValueError('At least two power samples are needed.')
    if np.any(positions < -1e-10) or np.any(positions > n-1+1e-10):
        raise ValueError('Eye window extends outside the sampled record.')
    slopes=np.zeros(n,dtype=float)
    d=np.diff(values)
    if n==2:
        slopes[:]=d[0]
    else:
        left,right=d[:-1],d[1:]
        mask=(left*right)>0
        np.divide(2*left*right,left+right,out=slopes[1:-1],where=mask)
        # One-sided PCHIP end slopes (Fritsch-Butland condition).
        def endpoint(d0,d1):
            m=(3*d0-d1)/2
            if m*d0<=0:
                return 0.0
            if d0*d1<0 and abs(m)>3*abs(d0):
                return 3*d0
            return m
        slopes[0]=endpoint(d[0],d[1])
        slopes[-1]=endpoint(d[-1],d[-2])
    x=np.clip(positions,0,n-1)
    # Snap floating-point positions extremely close to an integer.
    x=np.where(np.abs(x-np.rint(x))<1e-9,np.rint(x),x)
    i=np.floor(x).astype(int)
    j=np.minimum(i+1,n-1)
    u=x-i;u2=u*u;u3=u2*u
    return ((2*u3-3*u2+1)*values[i]+(u3-2*u2+u)*slopes[i]
            +(-2*u3+3*u2)*values[j]+(u3-u2)*slopes[j])


@dataclass(frozen=True, eq=False)
class EyeResult:
    """Measured overlays; each row of `traces` is one complete eye window.

    `time_ui` expresses time relative to the nominal symbol center in UI.
    `traces` preserve source quantities in `unit` ('normalized', 'V', 'A', 'W').
    `center_times_s` gives the centers of the overlaid windows.
    No normalization, equalization, timing recovery or optical detection
    bandwidth limitation is applied.
    """
    time_ui: np.ndarray
    traces: np.ndarray
    center_times_s: np.ndarray
    unit: str
    source: str

    def __post_init__(self):
        x = _readonly(self.time_ui)
        y = _readonly(self.traces)
        t = _readonly(self.center_times_s)
        if x.ndim != 1 or len(x) < 3 or not np.all(np.diff(x) > 0):
            raise ValueError('time_ui must contain increasing positions.')
        if y.ndim != 2 or y.shape[0] < 1 or y.shape[1] != len(x):
            raise ValueError('traces must contain one or more complete eye windows.')
        if t.ndim != 1 or len(t) != len(y) or (len(t)>1 and not np.all(np.diff(t)>0)):
            raise ValueError('center_times_s must match traces and be increasing.')
        if self.unit not in ('normalized', 'V', 'A', 'W'):
            raise ValueError('Invalid eye unit.')
        if self.source not in ('electrical', 'optical_power'):
            raise ValueError('Invalid eye signal source.')
        object.__setattr__(self, 'time_ui', x)
        object.__setattr__(self, 'traces', y)
        object.__setattr__(self, 'center_times_s', t)

    @property
    def n_traces(self):
        return len(self.traces)

    def plot(self, ax=None, *, title=None, alpha=0.12, linewidth=0.75,
             optical_unit='mW', color='C0'):
        """Overlay windows on a single axes; never modify measured arrays.

        Optical traces are stored in W; 'mW' is an explicitly labeled plot
        display conversion, NOT normalization. For an optical eye the default
        mW scale is convenient for typical 0-dBm power levels.
        """
        import matplotlib.pyplot as plt
        a = _positive_real('alpha', alpha)
        if a > 1:
            raise ValueError('alpha must be <= 1.')
        lw = _positive_real('linewidth', linewidth)
        if optical_unit not in ('W', 'mW'):
            raise ValueError("optical_unit must be 'W' or 'mW'.")
        if ax is None:
            _, ax = plt.subplots(figsize=(7.0, 4.3))
        if self.unit == 'W':
            factor = 1000 if optical_unit == 'mW' else 1.0
            label = f'Optical power ({optical_unit})'
        else:
            factor = 1.0
            label = {'V': 'Electrical voltage (V)',
                     'A': 'Photocurrent (A)',
                     'normalized': 'Electrical amplitude (normalized)'}[self.unit]
        # Matrix plotting is much faster than a Python loop over each trace.
        ax.plot(self.time_ui, (self.traces*factor).T, linewidth=lw, alpha=a, color=color)
        ax.axvline(0, color='0.35', linewidth=.8, linestyle='--', alpha=.7)
        ax.set(xlabel='Time relative to symbol center (UI)',
               ylabel=label,
               title=title if title is not None else ('Optical power eye' if self.source=='optical_power' else 'Electrical eye'))
        ax.grid(True, alpha=.2)
        return ax


@dataclass(frozen=True, eq=False)
class IQEyeResult:
    """Pair of measured I and Q electrical eyes on the same time reference."""
    i: EyeResult
    q: EyeResult

    def __post_init__(self):
        if not isinstance(self.i, EyeResult) or not isinstance(self.q, EyeResult):
            raise TypeError('i and q must be EyeResult objects.')
        if self.i.source != 'electrical' or self.q.source != 'electrical':
            raise ValueError('I/Q eye results must be electrical.')
        if self.i.unit != self.q.unit:
            raise ValueError('I/Q eye results must share electrical units.')
        if not np.array_equal(self.i.time_ui,self.q.time_ui):
            raise ValueError('I/Q eye results must share time axes.')
        if not np.array_equal(self.i.center_times_s,self.q.center_times_s):
            raise ValueError('I/Q eye results must share window centers.')

    def plot(self, axes=None, *, title='Electrical I/Q eyes', alpha=0.12, linewidth=0.75):
        import matplotlib.pyplot as plt
        if axes is None:
            _, axes = plt.subplots(1,2,figsize=(11.0,4),layout='constrained')
        if len(axes)!=2:
            raise ValueError('axes must contain exactly two matplotlib axes.')
        self.i.plot(ax=axes[0],title='In-phase (I)',alpha=alpha,linewidth=linewidth,color='C0')
        self.q.plot(ax=axes[1],title='Quadrature (Q)',alpha=alpha,linewidth=linewidth,color='C1')
        axes[0].figure.suptitle(title)
        return axes


class EyeDiagram:
    """Fold real-valued or optical-power waveforms into eye diagrams.

    Parameters
    ----------
    span_symbols : int
        Eye window width in symbol intervals (default 2). Center at t=k/Rs.
    points_per_symbol : int
        Display points per UI, with both window endpoints included. Dense
        plotting grids are interpolated from the *existing* waveform samples using a
        shape-preserving cubic interpolation (no artificial overshoot);
        they do not add physical sampling bandwidth.
    max_traces : int or None
        Maximum complete eye windows to display. A subset spread evenly
        through the record is selected when the limit is exceeded. None uses
        every complete window.

    A supplied sampling_phase [UI] shifts the center relative to the k/Rs
    reference, not a measured jitter estimate. Windows that extend beyond
    the available samples are never included or extrapolated.
    """
    def __init__(self, span_symbols=2, points_per_symbol=64, max_traces=200):
        self.span_symbols=_integer('span_symbols',span_symbols,1)
        self.points_per_symbol=_integer('points_per_symbol',points_per_symbol,2)
        self.max_traces=(None if max_traces is None else _integer('max_traces',max_traces,1))

    def _timing(self, grid, symbol_rate, sampling_phase):
        rate=_positive_real('symbol_rate',symbol_rate)
        if rate>=grid.fs:
            raise ValueError('symbol_rate must be below the sampling frequency.')
        if isinstance(sampling_phase,(bool,np.bool_)) or not isinstance(sampling_phase,Real):
            raise TypeError('sampling_phase must be a real number in UI.')
        phase=float(sampling_phase)
        if not math.isfinite(phase) or not (0<=phase<1):
            raise ValueError('sampling_phase must be in [0,1) UI.')
        half=self.span_symbols/2
        sps=grid.fs/rate
        # All sample indices must be inside [0,N-1], including endpoints.
        lowest=max(0,math.ceil(half-phase-1e-11))
        highest=math.floor((grid.N-1)/sps-half-phase+1e-11)
        if highest<lowest:
            raise ValueError('Not enough samples for a complete eye window.')
        k=np.arange(lowest,highest+1,dtype=float)
        if self.max_traces is not None and len(k)>self.max_traces:
            positions=np.rint(np.linspace(0,len(k)-1,self.max_traces)).astype(int)
            k=k[positions]
        x=np.linspace(-half,half,self.span_symbols*self.points_per_symbol+1)
        # Positions are fractional indices in the *original* sampled record.
        indices=(k[:,None]+phase+x[None,:])*sps
        return x,(k+phase)/rate,indices

    def _measure_array(self, data, grid, symbol_rate, sampling_phase, unit, source):
        x, centers, indices=self._timing(grid,symbol_rate,sampling_phase)
        return EyeResult(x, _monotone_sample(data,indices), centers,unit,source)

    def measure(self, signal: ElectricalSignal | OpticalSignal, *, symbol_rate,
                sampling_phase=0.0) -> EyeResult:
        if isinstance(signal, ElectricalSignal):
            return self._measure_array(signal.samples,signal.grid,symbol_rate,
                sampling_phase,signal.unit,'electrical')
        if isinstance(signal, OpticalSignal):
            # Power must be calculated BEFORE interpolation: otherwise an
            # arbitrarily large, known carrier offset could create spurious
            # envelope fluctuations from complex-field interpolation.
            return self._measure_array(signal.power,signal.grid,symbol_rate,
                sampling_phase,'W','optical_power')
        raise TypeError('measure requires an ElectricalSignal or OpticalSignal; use measure_iq for I/Q.')

    def measure_iq(self, i: ElectricalSignal, q: ElectricalSignal, *,
                   symbol_rate, sampling_phase=0.0) -> IQEyeResult:
        if not isinstance(i,ElectricalSignal) or not isinstance(q,ElectricalSignal):
            raise TypeError('measure_iq requires two ElectricalSignal objects.')
        if i.grid!=q.grid:
            raise ValueError('I and Q must share the same SimulationGrid.')
        if i.unit!=q.unit:
            raise ValueError('I and Q must have the same unit.')
        # Reuse *exactly* the same centers for both branches.
        x, centers, indices=self._timing(i.grid,symbol_rate,sampling_phase)
        result_i=EyeResult(x,_monotone_sample(i.samples,indices),centers,i.unit,'electrical')
        result_q=EyeResult(x,_monotone_sample(q.samples,indices),centers,q.unit,'electrical')
        return IQEyeResult(result_i,result_q)
