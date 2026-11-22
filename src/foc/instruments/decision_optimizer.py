"""Genie-aided 16-QAM sampling phase and threshold optimization.

This instrument finds a BER-minimizing sampling phase and symmetric PAM4
thresholds from KNOWN transmitted bits and known filtered-noise variances.
It does not equalize the channel or estimate timing from an unknown signal.
"""

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from ..core.signals import BitSignal, SampledSymbols
from .ber_analyzer import BERAnalyzer


@dataclass(frozen=True)
class DecisionOptimizationResult:
    """Optimum and per-phase BER curves for a specified finite search grid.

    ``phase_grid`` and ``threshold_grid`` are searched exactly as supplied.
    ``ber_nominal`` uses nominal [-2/3, 0, 2/3] QAM boundaries; ``ber_optimized``
    optimizes symmetric +/- t separately on the two axes at each phase.
    All estimates are conditional Gaussian BER, not measured error counts.
    """
    sampling_phase: float
    threshold_i: float
    threshold_q: float
    ber: float
    phase_grid: np.ndarray
    threshold_grid: np.ndarray
    ber_nominal: np.ndarray
    ber_optimized: np.ndarray
    thresholds_i_by_phase: np.ndarray
    thresholds_q_by_phase: np.ndarray


class DecisionOptimizer:
    """Find a BER-optimal 16-QAM sampling phase and symmetric I/Q thresholds.

    The ``sample_at(phase)`` callback returns a noiseless normalized FOC
    ``SampledSymbols`` object containing the SAME transmitted symbol indices
    at every phase. ``noise_variance_at(phase)`` returns per-quadrature
    Gaussian variances (scalar or arrays) AFTER receive filtering and
    interpolation, including temporal noise covariance.

    ``transmitted_bits`` must contain exactly the Gray bits for these samples.
    The phase (UI) and positive outer threshold magnitude grids are provided
    by the caller, so neither signal model nor numerical search bounds are
    silently chosen by the instrument. Sampling phase must be in [0, 1).

    A symmetric PAM4 slicer uses thresholds (-t, 0, +t) separately on I and Q.
    For non-symmetric thresholds use BERAnalyzer directly. The optimizer is
    *genie-aided*: it uses reference bits and is NOT a practical timing
    recovery algorithm or an equalizer.
    """

    def __init__(self, symbol_rate: float):
        self.analyzer = BERAnalyzer(16, symbol_rate)
        self.symbol_rate = self.analyzer.symbol_rate

    @staticmethod
    def _grid(name: str, values: Sequence[float], *, is_phase: bool) -> np.ndarray:
        raw = np.asarray(values)
        if raw.dtype.kind not in 'iuf' or raw.ndim != 1 or raw.size < 1:
            raise ValueError(f'{name} must be a nonempty 1-D real array.')
        result = np.array(raw, dtype=float, copy=True)
        if not np.all(np.isfinite(result)) or np.any(np.diff(result) <= 0):
            raise ValueError(f'{name} must be finite and strictly increasing.')
        if is_phase:
            if np.any(result < 0) or np.any(result >= 1):
                raise ValueError(f'{name} must be within [0, 1) UI.')
        elif np.any(result <= 0):
            raise ValueError(f'{name} must contain strictly positive thresholds.')
        return result

    def optimize(
        self, *,
        phases: Sequence[float],
        thresholds: Sequence[float],
        sample_at: Callable[[float], SampledSymbols],
        noise_variance_at: Callable[[float], tuple[float | np.ndarray, float | np.ndarray]],
        transmitted_bits: BitSignal,
    ) -> DecisionOptimizationResult:
        """Grid-search conditional BER; optimize I and Q thresholds independently.

        Independence is exact for expected Gray-bit errors: the BER is a sum
        of I and Q marginal contributions, even if complex I/Q distortions
        are correlated. This is a finite-grid optimum, not a continuous one.
        """
        phase_grid = self._grid('phases', phases, is_phase=True)
        threshold_grid = self._grid('thresholds', thresholds, is_phase=False)
        if not callable(sample_at) or not callable(noise_variance_at):
            raise TypeError('sample_at and noise_variance_at must be callable.')
        if not isinstance(transmitted_bits, BitSignal):
            raise TypeError('transmitted_bits must be a BitSignal.')

        nominal = np.empty(phase_grid.size)
        optimized = np.empty(phase_grid.size)
        best_i = np.empty(phase_grid.size)
        best_q = np.empty(phase_grid.size)
        nominal_t = 2/3

        for p, phase in enumerate(phase_grid):
            sampled = sample_at(float(phase))
            vi, vq = noise_variance_at(float(phase))

            def ber(ti: float, tq: float) -> float:
                return self.analyzer.semi_analytical(
                    noiseless=sampled,
                    transmitted_bits=transmitted_bits,
                    variance_i=vi, variance_q=vq,
                    thresholds_i=np.array([-ti, 0.0, ti]),
                    thresholds_q=np.array([-tq, 0.0, tq]),
                ).ber

            nominal[p] = ber(nominal_t, nominal_t)
            # The I and Q expected Gray-bit error contributions are additive,
            # so these two independent 1D searches equal a 2D grid search.
            i_scores = np.array([ber(float(t), nominal_t) for t in threshold_grid])
            best_i[p] = threshold_grid[np.argmin(i_scores)]
            q_scores = np.array([ber(best_i[p], float(t)) for t in threshold_grid])
            best_q[p] = threshold_grid[np.argmin(q_scores)]
            optimized[p] = ber(best_i[p], best_q[p])

        best = int(np.argmin(optimized))
        result = DecisionOptimizationResult(
            sampling_phase=float(phase_grid[best]),
            threshold_i=float(best_i[best]),
            threshold_q=float(best_q[best]),
            ber=float(optimized[best]),
            phase_grid=phase_grid,
            threshold_grid=threshold_grid,
            ber_nominal=nominal,
            ber_optimized=optimized,
            thresholds_i_by_phase=best_i,
            thresholds_q_by_phase=best_q,
        )
        for key in ('phase_grid', 'threshold_grid', 'ber_nominal', 'ber_optimized',
                    'thresholds_i_by_phase', 'thresholds_q_by_phase'):
            getattr(result, key).flags.writeable = False
        return result
