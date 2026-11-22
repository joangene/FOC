"""Pulse shaping of discrete QAM symbols on the common waveform grid.

The output consists of two *real* normalized electrical waveforms, I(t) and
Q(t). Three alternatives are available: a compact-support raised-cosine pulse
specified in the TIME domain (time_rc), a Nyquist raised-cosine pulse (rc),
and a root-raised-cosine pulse (rrc). All are sampled directly onto the
common time grid, including fractional samples per symbol.

A symbol stream can have fractional samples per symbol fs/Rs: the shaper does
not require the symbol rate to divide the common sample rate.

Notes
-----
* Pulse shaping is applied before the DAC. 'normalized' denotes dimensionless
  electrical drive samples, not physical voltages.
* The Nyquist RC/RRC tails are truncated, introducing small deviations from
  their ideal spectra. The time_rc pulse has finite support by construction.
* The time_rc pulse forms a partition of unity between adjacent symbol
  centers, and has no amplitude overshoot for symbol levels in [-1, 1].
  It is not strictly band-limited; its beta is a TEMPORAL transition fraction.
* The 'zero' boundary treats symbols outside the frame as zero; 'periodic'
  repeats the frame and is useful for FFT-based periodic fiber simulations.
* An RRC transmit filter is not a Nyquist pulse by itself: ideal zero-ISI
  symbol recovery assumes a matching receive RRC filter.
"""

from numbers import Integral, Real
import math

import numpy as np

from ..core.grid import SimulationGrid
from ..core.signals import SymbolSignal, ElectricalSignal


def _pulse_response(x: np.ndarray, kind: str, beta: float) -> np.ndarray:
    """Dimensionless RC/RRC pulse sampled at x=t/T_symbol.

    The RC pulse has unit height at x=0; the RRC pulse uses the conventional
    normalization p(0) = 1-beta+4*beta/pi, before receive-side matching.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    if kind == "time_rc":
        # Compact-support time-domain raised-cosine pulse. x=t/T_symbol:
        #   |x| <= (1-beta)/2:                 1
        #   (1-beta)/2 < |x| < (1+beta)/2:    cos²[pi*(|x|-(1-beta)/2)/(2*beta)]
        #   |x| >= (1+beta)/2:                0
        # At beta=0 the half-symbol jump is assigned 1/2, which preserves
        # complementary adjacent pulses at the precise transition midpoint.
        r = np.abs(x)
        if beta == 0:
            return np.where(r < 0.5, 1.0, np.where(r > 0.5, 0.0, 0.5))
        inside = (1-beta)/2
        outside = (1+beta)/2
        y = np.zeros_like(x)
        y[r <= inside] = 1.0
        transition = (r > inside) & (r < outside)
        arg = (np.pi / (2*beta)) * (r[transition] - inside)
        y[transition] = np.cos(arg)**2
        return y

    if beta == 0:
        return np.sinc(x)

    if kind == "rc":
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.sinc(x) * np.cos(np.pi * beta * x) / (1 - (2 * beta * x)**2)
        singular = np.isclose(np.abs(x), 1/(2*beta), rtol=0, atol=1e-9)
        if np.any(singular):
            y[singular] = beta / 2 * np.sin(np.pi/(2*beta))
        return y

    if kind == "rrc":
        with np.errstate(divide="ignore", invalid="ignore"):
            numerator = np.sin(np.pi*(1-beta)*x) + 4*beta*x*np.cos(np.pi*(1+beta)*x)
            denominator = np.pi*x*(1-(4*beta*x)**2)
            y = numerator / denominator
        origin = np.isclose(x, 0, rtol=0, atol=1e-12)
        special = np.isclose(np.abs(x), 1/(4*beta), rtol=0, atol=1e-9)
        if np.any(origin):
            y[origin] = 1-beta+4*beta/np.pi
        if np.any(special):
            y[special] = beta / np.sqrt(2) * (
                (1+2/np.pi)*np.sin(np.pi/(4*beta))
                + (1-2/np.pi)*np.cos(np.pi/(4*beta))
            )
        return y

    raise RuntimeError("Unsupported pulse type.")


class PulseShaper:
    """Map a complex symbol sequence onto two sampled, real electrical branches.

    Parameters
    ----------
    grid : SimulationGrid
        Shared time grid of the electrical/optical simulator.
    pulse : {'time_rc', 'rc', 'rrc'}
        'time_rc': compact raised-cosine pulse in TIME, useful for smooth
        symbol transitions. 'rc': Nyquist raised cosine. 'rrc': root raised
        cosine, intended for matched filtering at the receiver.
    roll_off : float
        Shape parameter beta, 0 <= beta <= 1. For 'time_rc', beta controls
        the fraction of a symbol period occupied by a cosine-squared edge;
        for 'rc'/'rrc', beta controls excess spectral bandwidth.
    span_symbols : int
        Even positive integer; truncation span for the Nyquist RC/RRC models.
        Accepted but unused for 'time_rc', whose pulse has finite support.
    boundary : {'zero', 'periodic'}
        Behaviour outside the provided symbol frame. 'periodic' requires that
        the frame contain exactly Rs * grid.T symbols (an integer).

    Methods
    -------
    shape(symbols: SymbolSignal) -> tuple[ElectricalSignal, ElectricalSignal]
        Returns dimensionless real I and Q waveforms on the common grid.

    Limits
    ------
    For 'rc'/'rrc', the nominal band-limited sampling condition is
    fs > (1+beta)*Rs, with spectral leakage due to finite time truncation.
    'time_rc' is not strictly bandlimited: fs>Rs is enforced as a basic
    time-sampling constraint, but accurate transition sampling, particularly
    at small beta, requires substantially greater fs/Rs.
    """

    def __init__(
        self,
        grid: SimulationGrid,
        pulse: str = "rrc",
        roll_off: float = 0.2,
        span_symbols: int = 12,
        boundary: str = "zero",
    ) -> None:
        if not isinstance(grid, SimulationGrid):
            raise TypeError("grid must be a SimulationGrid.")
        if pulse not in ("time_rc", "rc", "rrc"):
            raise ValueError("pulse must be 'time_rc', 'rc' or 'rrc'.")
        if isinstance(roll_off, (bool, np.bool_)) or not isinstance(roll_off, Real):
            raise TypeError("roll_off must be a real number.")
        if not math.isfinite(roll_off) or not 0 <= roll_off <= 1:
            raise ValueError("roll_off must be in [0, 1].")
        if (isinstance(span_symbols, (bool, np.bool_))
                or not isinstance(span_symbols, Integral)):
            raise TypeError("span_symbols must be an even integer.")
        if span_symbols < 2 or span_symbols % 2:
            raise ValueError("span_symbols must be an even integer >= 2.")
        if boundary not in ("zero", "periodic"):
            raise ValueError("boundary must be 'zero' or 'periodic'.")

        self.grid = grid
        self.pulse = pulse
        self.roll_off = float(roll_off)
        self.span_symbols = int(span_symbols)
        self.boundary = boundary

    def pulse_response(self, x) -> np.ndarray:
        """Evaluate the untruncated pulse p(x), with x in symbol periods."""
        return _pulse_response(np.asarray(x, dtype=float), self.pulse, self.roll_off)

    def shape(self, symbols: SymbolSignal) -> tuple[ElectricalSignal, ElectricalSignal]:
        """Generate sampled I/Q waveforms from the input symbol sequence.

        Symbol k is nominally centered at t=k/Rs. For 'zero' boundaries the
        samples after the last supplied symbol decay naturally toward zero;
        for 'periodic' boundaries, symbols repeat without an artificial gap.
        """
        if not isinstance(symbols, SymbolSignal):
            raise TypeError("symbols must be a SymbolSignal.")
        Rs = symbols.symbol_rate
        if self.pulse == "time_rc":
            if self.grid.fs <= Rs:
                raise ValueError("Sampling rate fs must exceed symbol_rate for time_rc.")
        elif self.grid.fs <= (1+self.roll_off) * Rs:
            raise ValueError("Sampling rate fs must exceed (1+roll_off)*symbol_rate.")

        n_symbols = len(symbols.symbols)
        if self.boundary == "periodic":
            frame_count = Rs * self.grid.T
            if not np.isclose(frame_count, n_symbols, rtol=1e-12, atol=1e-8):
                raise ValueError(
                    "periodic boundary requires len(symbols) = symbol_rate * grid.T "
                    "(an integer number of complete symbol periods)."
                )

        # All pulse models share the same global grid, even when fs/Rs is
        # fractional. The time-domain RC has compact support: at most two
        # adjacent symbols contribute at any given sample.
        x = self.grid.t * Rs
        if self.pulse == "time_rc":
            k0 = np.floor(x).astype(np.int64)
            phase = x - k0
            p0 = self.pulse_response(phase)
            p1 = self.pulse_response(phase - 1.0)
            if self.boundary == "periodic":
                y = (symbols.symbols[k0 % n_symbols] * p0
                     + symbols.symbols[(k0+1) % n_symbols] * p1)
            else:
                y = np.zeros(self.grid.N, dtype=np.complex128)
                inside0 = (k0 >= 0) & (k0 < n_symbols)
                inside1 = (k0+1 >= 0) & (k0+1 < n_symbols)
                y[inside0] += symbols.symbols[k0[inside0]] * p0[inside0]
                y[inside1] += symbols.symbols[k0[inside1]+1] * p1[inside1]
            return (
                ElectricalSignal(samples=y.real, grid=self.grid, unit="normalized"),
                ElectricalSignal(samples=y.imag, grid=self.grid, unit="normalized"),
            )

        # For the Nyquist RC/RRC models, sum truncated long-tail pulses.
        base = np.floor(x + 0.5).astype(np.int64)
        y = np.zeros(self.grid.N, dtype=np.complex128)
        half_span = self.span_symbols // 2

        for delta in range(-half_span, half_span + 1):
            k = base + delta
            dx = x - k
            support = np.abs(dx) <= half_span + 1e-10
            if self.boundary == "zero":
                support &= (k >= 0) & (k < n_symbols)
            if not np.any(support):
                continue
            coeffs = self.pulse_response(dx[support])
            if self.boundary == "periodic":
                y[support] += symbols.symbols[np.mod(k[support], n_symbols)] * coeffs
            else:
                y[support] += symbols.symbols[k[support]] * coeffs

        return (
            ElectricalSignal(samples=y.real, grid=self.grid, unit="normalized"),
            ElectricalSignal(samples=y.imag, grid=self.grid, unit="normalized"),
        )
