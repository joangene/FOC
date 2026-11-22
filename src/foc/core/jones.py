"""Dual-polarization optical envelope built from two existing SP optical signals.

This is a *representation*, not a polarization-diversity receiver. Its fields
are sqrt(W) complex envelopes in the same absolute optical reference frame.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .grid import SimulationGrid
from .signals import OpticalSignal


@dataclass(frozen=True, eq=False)
class JonesOpticalSignal:
    """Two orthogonal Jones components using a common simulation grid.

    Parameters
    ----------
    x, y : OpticalSignal
        Complex sampled optical envelopes along the chosen X/Y basis [sqrt(W)].
        Both must share the same grid (including optical reference frequency).

    Notes
    -----
    ``from_single`` embeds SP field in X or Y; it does NOT duplicate power.
    ``combine`` joins two physical polarization components, not two copies
    of an already complete optical field. Transformations act on column
    vector [Ex, Ey].T with no implicit power normalization.
    """

    x: OpticalSignal
    y: OpticalSignal

    def __post_init__(self) -> None:
        if not isinstance(self.x, OpticalSignal) or not isinstance(self.y, OpticalSignal):
            raise TypeError("x and y must both be OpticalSignal objects.")
        if self.x.grid != self.y.grid:
            raise ValueError("Both polarizations must share an identical SimulationGrid.")

    @property
    def grid(self) -> SimulationGrid:
        return self.x.grid

    @property
    def power(self) -> np.ndarray:
        """Instantaneous total optical power [W], summed over X and Y."""
        return self.x.power + self.y.power

    @property
    def average_power(self) -> float:
        """Mean total optical power [W]."""
        return float(np.mean(self.power))

    @classmethod
    def from_single(
        cls, signal: OpticalSignal, axis: Literal["x", "y"] = "x"
    ) -> "JonesOpticalSignal":
        """Place one SP field on a chosen axis; the other has zero power."""
        if not isinstance(signal, OpticalSignal):
            raise TypeError("signal must be an OpticalSignal.")
        if axis not in ("x", "y"):
            raise ValueError("axis must be 'x' or 'y'.")
        zero = OpticalSignal(np.zeros(signal.grid.N, dtype=complex), signal.grid)
        return cls(signal, zero) if axis == "x" else cls(zero, signal)

    @classmethod
    def combine(cls, x: OpticalSignal, y: OpticalSignal) -> "JonesOpticalSignal":
        """Join two existing orthogonal optical envelopes."""
        return cls(x=x, y=y)

    def split(self) -> tuple[OpticalSignal, OpticalSignal]:
        """Return the two unchanged single-polarization fields."""
        return self.x, self.y

    def transform(self, matrix) -> "JonesOpticalSignal":
        """Apply the 2x2 Jones matrix to the column [Ex, Ey].T.

        For a unitary matrix power is preserved. General matrices also allow
        polarization-dependent gain/loss; no unitarity is assumed.
        """
        try:
            j = np.asarray(matrix, dtype=np.complex128)
        except (TypeError, ValueError) as exc:
            raise TypeError("Jones matrix must contain numeric values.") from exc
        if j.shape != (2, 2):
            raise ValueError("Jones matrix must have shape (2, 2).")
        if not np.all(np.isfinite(j)):
            raise ValueError("Jones matrix must contain finite values.")
        ex = j[0, 0] * self.x.samples + j[0, 1] * self.y.samples
        ey = j[1, 0] * self.x.samples + j[1, 1] * self.y.samples
        return JonesOpticalSignal(OpticalSignal(ex, self.grid), OpticalSignal(ey, self.grid))
