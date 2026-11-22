"""Symbol-spaced constellation visualization for three simulator signal types.

An analyzer is a numerical *instrument*, not a physical coherent receiver.
It can display already-recovered SampledSymbols without re-sampling.
It uses a user-supplied ideal timing reference and, for optical fields,
a user-supplied coherent carrier reference. It provides neither matched
filtering, channel equalization, carrier recovery, nor a WDM demultiplexer.

Input options: SymbolSignal, SampledSymbols (already symbol-spaced),
a pair of ElectricalSignal I/Q waveforms, or
one single-channel OpticalSignal. Physical amplitudes are preserved. For
sampled waveforms, fractional samples/symbol are supported by local cubic
Hermite interpolation; no resampling or implicit normalization is applied.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real, Complex

import numpy as np

from ..core.signals import SymbolSignal, SampledSymbols, ElectricalSignal, OpticalSignal
from ..core.sampling import _symbol_times, _cubic_sample


def _real(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


def _complex(name, value, *, nonzero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Complex):
        raise TypeError(f"{name} must be a complex or real numeric scalar.")
    value = complex(value)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError(f"{name} must be finite.")
    if nonzero and value == 0:
        raise ValueError(f"{name} must not be zero.")
    return value


def _complex_vector(values, name):
    if isinstance(values, SymbolSignal):
        values = values.symbols
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.size == 0 or raw.dtype.kind not in 'iufc':
        raise ValueError(f"{name} must be a nonempty one-dimensional numeric array.")
    out = np.array(raw, dtype=complex, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain finite numbers.")
    out.flags.writeable = False
    return out


@dataclass(frozen=True, eq=False)
class ConstellationResult:
    """Symbol-spaced complex samples and their physical units.

    ``samples`` and ``times_s`` are immutable. ``reference`` contains the
    optional *unscaled* intended constellation symbols if supplied.
    The plot has no default gain normalization. EVM/equalization and
    decision-directed metrics are intentionally deferred to a later module.
    """
    samples: np.ndarray
    times_s: np.ndarray
    unit: str
    source: str
    reference: np.ndarray | None = None

    def __post_init__(self):
        samples = _complex_vector(self.samples, 'samples')
        times = np.array(self.times_s, dtype=float, copy=True)
        if times.ndim != 1 or times.shape != samples.shape or not np.all(np.isfinite(times)):
            raise ValueError('times_s must be finite and match the samples shape.')
        if np.any(np.diff(times) <= 0):
            raise ValueError('Sampling times must be strictly increasing.')
        times.flags.writeable = False
        reference = self.reference
        if reference is not None:
            reference = _complex_vector(reference, 'reference')
            if reference.shape != samples.shape:
                raise ValueError('reference must have exactly one symbol per measured sample.')
        if self.unit not in ('normalized', 'V', 'A', 'sqrt(W)'):
            raise ValueError('Unknown constellation unit.')
        if self.source not in ('symbols', 'electrical', 'optical'):
            raise ValueError('Unknown constellation source.')
        object.__setattr__(self, 'samples', samples)
        object.__setattr__(self, 'times_s', times)
        object.__setattr__(self, 'reference', reference)

    def plot(self, ax=None, *, reference=None, reference_scale=1.0,
             display_gain=1.0, title=None, point_size=12):
        """Plot measured samples and optional reference symbols.

        ``reference_scale`` explicitly maps normalized symbols to *physical*
        data units (e.g. sqrt(P_laser)/2 for an ideal IQ modulator).
        ``display_gain`` is a purely visual user-requested transformation:
        both the samples and reference are scaled; raw result stays intact.
        Neither operation is implicit or estimated from the observed data.
        """
        import matplotlib.pyplot as plt
        scale = _complex('reference_scale', reference_scale)
        gain = _complex('display_gain', display_gain, nonzero=True)
        size = _real('point_size', point_size)
        if size <= 0:
            raise ValueError('point_size must be positive.')
        if ax is None:
            _, ax = plt.subplots(figsize=(5.3,5.0))
        samples = self.samples * gain
        ax.scatter(samples.real, samples.imag, s=size, alpha=.48,
                   label='Measured samples', zorder=3)
        ref = self.reference if reference is None else _complex_vector(reference, 'reference')
        if ref is not None:
            if len(ref) != len(self.samples):
                raise ValueError('reference length must match measured samples.')
            ref = ref * scale * gain
            distinct = np.unique(ref)
            ax.scatter(distinct.real, distinct.imag, marker='x', s=55,
                       color='black', linewidths=1.5,
                       label='Reference symbols', zorder=4)
            ax.legend()
        unit_label = self.unit if gain == 1 else f'{self.unit}, display gain applied'
        ax.set(xlabel=f'In-phase ({unit_label})',
               ylabel=f'Quadrature ({unit_label})',
               title=title if title is not None else f'Constellation — {self.source}')
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(True, alpha=.22)
        return ax


class ConstellationAnalyzer:
    """A non-invasive symbol-spaced constellation instrument.

    For sampled waveforms, ``symbol_rate`` [baud] and ``sampling_phase`` [UI]
    are an *ideal timing reference*, not recovered from the waveform.
    ``frequency_offset_hz`` and ``phase_offset_rad`` are an optional ideal
    optical carrier reference, NOT a receiver PLL. Frequency derotation
    is applied BEFORE interpolating to avoid interpolating the RF beat.

    An optical measurement of a summed WDM signal does not automatically
    isolate channels. Feed a single optical channel or a demultiplexed field.
    """

    def measure(self, signal: SymbolSignal | SampledSymbols | OpticalSignal, *, symbol_rate=None,
                sampling_phase=0.0, frequency_offset_hz=0.0,
                phase_offset_rad=0.0, max_symbols=None,
                reference=None) -> ConstellationResult:
        if isinstance(signal, SampledSymbols):
            if symbol_rate is not None and not np.isclose(
                _real('symbol_rate', symbol_rate), signal.symbol_rate, atol=0, rtol=1e-12):
                raise ValueError('symbol_rate conflicts with SampledSymbols metadata.')
            if sampling_phase != 0 or frequency_offset_hz != 0 or phase_offset_rad != 0:
                raise ValueError('Timing and carrier references are already applied to sampled symbols.')
            if max_symbols is not None:
                if isinstance(max_symbols, (bool, np.bool_)) or not isinstance(max_symbols, Integral):
                    raise TypeError('max_symbols must be a positive integer or None.')
                if max_symbols < 1:
                    raise ValueError('max_symbols must be positive.')
            count = len(signal.samples) if max_symbols is None else min(len(signal.samples), int(max_symbols))
            return ConstellationResult(signal.samples[:count], signal.times_s[:count],
                                       signal.unit, 'electrical',
                                       self._reference(reference, count, signal.symbol_rate))
        if isinstance(signal, SymbolSignal):
            if symbol_rate is not None and not np.isclose(
                _real('symbol_rate', symbol_rate), signal.symbol_rate, atol=0, rtol=1e-12):
                raise ValueError('symbol_rate conflicts with SymbolSignal metadata.')
            if sampling_phase != 0 or frequency_offset_hz != 0 or phase_offset_rad != 0:
                raise ValueError('Phase/timing reference options apply to waveforms, not discrete symbols.')
            if max_symbols is not None:
                if isinstance(max_symbols, (bool, np.bool_)) or not isinstance(max_symbols, Integral):
                    raise TypeError('max_symbols must be a positive integer or None.')
                if max_symbols < 1:
                    raise ValueError('max_symbols must be positive.')
            count = len(signal.symbols) if max_symbols is None else min(len(signal.symbols), max_symbols)
            samples = signal.symbols[:count]
            times = np.arange(count) / signal.symbol_rate
            return ConstellationResult(samples, times, 'normalized', 'symbols',
                                       self._reference(reference, count, signal.symbol_rate))
        if not isinstance(signal, OpticalSignal):
            raise TypeError('measure expects a SymbolSignal or an OpticalSignal; use measure_iq for electrical I/Q.')
        rate = self._rate(symbol_rate)
        freq = _real('frequency_offset_hz', frequency_offset_hz)
        phase = _real('phase_offset_rad', phase_offset_rad)
        if abs(freq) >= signal.grid.fs/2:
            raise ValueError('frequency_offset_hz must be within the grid Nyquist interval.')
        _, times = _symbol_times(signal.grid, rate, sampling_phase, max_symbols)
        # Field phase includes its laser carrier in samples; remove only the
        # explicitly supplied *coherent reference*, before interpolation.
        bb = signal.samples * np.exp(-1j*(2*np.pi*freq*signal.grid.t + phase))
        sampled = _cubic_sample(bb, times*signal.grid.fs)
        return ConstellationResult(sampled, times, 'sqrt(W)', 'optical',
                                   self._reference(reference, len(times), rate))

    def measure_iq(self, i: ElectricalSignal, q: ElectricalSignal, *,
                   symbol_rate, sampling_phase=0.0, max_symbols=None,
                   reference=None) -> ConstellationResult:
        if not isinstance(i, ElectricalSignal) or not isinstance(q, ElectricalSignal):
            raise TypeError('measure_iq requires two ElectricalSignal branches.')
        if i.grid != q.grid:
            raise ValueError('I and Q must share the same SimulationGrid.')
        if i.unit != q.unit:
            raise ValueError('I and Q must have identical physical units.')
        rate = self._rate(symbol_rate)
        _, times = _symbol_times(i.grid, rate, sampling_phase, max_symbols)
        waveform = i.samples + 1j*q.samples
        sampled = _cubic_sample(waveform, times*i.grid.fs)
        return ConstellationResult(sampled, times, i.unit, 'electrical',
                                   self._reference(reference, len(times), rate))

    @staticmethod
    def _rate(value):
        rate = _real('symbol_rate', value)
        if rate <= 0:
            raise ValueError('symbol_rate must be positive.')
        return rate

    @staticmethod
    def _reference(reference, count, symbol_rate):
        if reference is None:
            return None
        if isinstance(reference, SymbolSignal):
            if not np.isclose(reference.symbol_rate, symbol_rate, atol=0, rtol=1e-12):
                raise ValueError('reference SymbolSignal must use the measured symbol_rate.')
        raw = _complex_vector(reference, 'reference')
        if len(raw) < count:
            raise ValueError('reference has fewer symbols than the measured record.')
        return raw[:count]
