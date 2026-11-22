"""Single-polarization nested IQ Mach–Zehnder modulator, memoryless.

The IQ modulator is independent of an optional future standalone MZM class:
it shares the physical MZM transfer law but does not instantiate subblocks.
Each internal MZM uses ideal symmetric push-pull electrode actuation, with
an effective finite optical-arm amplitude imbalance for extinction ratio.

With V=0 at the transmission null, theta = pi*V/(2*Vpi), and
    h(V) = sin(theta) + 1j*epsilon*cos(theta),
    epsilon=10**(-ER_dB/20) (0 for ideal infinite ER).

The nested, ideal-quadrature IQ output is
    Eout = Ein * 10**(-IL_dB/20) * (h(VI) + 1j*h(VQ))/2.

Thus a full swing (VI=VQ=Vpi) has output power Pin/2 before additional
insertion loss: an ideal IQ modulator incurs a 3 dB combiner/splitter
penalty under the conventions of this one-output-port model.

Finite ER creates a residual complex field at the null and a voltage-
dependent phase (an effective residual chirp). This scalar ER model fixes
the sign of the internal arm imbalance; it does not represent an arbitrary
coupler layout, explicit chirp parameter, polarization, RF bandwidth, skew,
or imbalance between I and Q device parameters.
"""

import math
from numbers import Real
import numpy as np
from ..core.signals import ElectricalSignal, OpticalSignal


class IQModulator:
    """Push-pull, x-y-cut-equivalent nested IQ modulator.

    Parameters
    ----------
    vpi : float
        Half-wave voltage [V] in each internal MZM (positive).
        The input voltage V=0 is its ideal transmission null; the desired
        full swing to ±Vpi is set in the RFDriver, not by this class.
    extinction_ratio_db : float or None
        Each internal MZM's power extinction ratio [dB]. None means ideal
        infinite extinction ratio. A strictly positive finite ER gives
        an imaginary residual optical field sqrt(Pmin/Pmax).
    insertion_loss_db : float
        ADDITIONAL optical power loss [dB] beyond the intrinsic factor 1/2
        for both I/Q arms at full swing, nonnegative.

    The static 90-degree optical quadrature relationship is fixed.
    """

    def __init__(self, vpi: float, extinction_ratio_db=None, insertion_loss_db=0.0):
        for name, value in [('vpi',vpi),('insertion_loss_db',insertion_loss_db)]:
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):
                raise TypeError(f'{name} must be a real number.')
            if not math.isfinite(value):
                raise ValueError(f'{name} must be finite.')
        if vpi <= 0:
            raise ValueError('vpi must be positive.')
        if insertion_loss_db < 0:
            raise ValueError('insertion_loss_db must be nonnegative.')
        if extinction_ratio_db is not None:
            if isinstance(extinction_ratio_db,(bool,np.bool_)) or not isinstance(extinction_ratio_db,Real):
                raise TypeError('extinction_ratio_db must be a real number or None.')
            if not math.isfinite(extinction_ratio_db) or extinction_ratio_db <= 0:
                raise ValueError('extinction_ratio_db must be finite and positive, or None.')
        self.vpi = float(vpi)
        self.extinction_ratio_db = None if extinction_ratio_db is None else float(extinction_ratio_db)
        self.insertion_loss_db = float(insertion_loss_db)

    @property
    def leakage_amplitude(self):
        """epsilon = sqrt(Pmin/Pmax) of one nested MZM."""
        return (0.0 if self.extinction_ratio_db is None
                else 10.0**(-self.extinction_ratio_db/20.0))

    def mzm_field_transfer(self, voltage):
        """Dimensionless complex field transmission of one internal MZM.

        This is a numerical transfer-function helper, NOT a standalone MZM
        simulation block. Can accept a real scalar or real array [V].
        """
        raw = np.asarray(voltage)
        if raw.dtype.kind not in 'iuf' or not np.all(np.isfinite(raw)):
            raise ValueError('voltage must be finite and real.')
        theta = np.pi * np.asarray(raw, dtype=float) / (2*self.vpi)
        return np.sin(theta) + 1j*self.leakage_amplitude*np.cos(theta)

    def modulate(self, carrier: OpticalSignal, i: ElectricalSignal,
                 q: ElectricalSignal) -> OpticalSignal:
        """Apply voltage-driven nested IQ modulation to a laser field."""
        if not isinstance(carrier, OpticalSignal):
            raise TypeError('carrier must be an OpticalSignal.')
        if not isinstance(i, ElectricalSignal) or not isinstance(q, ElectricalSignal):
            raise TypeError('I and Q must be ElectricalSignal objects.')
        if i.unit != 'V' or q.unit != 'V':
            raise ValueError("Both drive branches must have unit='V'.")
        if carrier.grid != i.grid or carrier.grid != q.grid:
            raise ValueError('Carrier and electrical inputs must share the same SimulationGrid.')
        hi = self.mzm_field_transfer(i.samples)
        hq = self.mzm_field_transfer(q.samples)
        optical_loss_amplitude = 10.0**(-self.insertion_loss_db/20.0)
        out = 0.5*optical_loss_amplitude*carrier.samples*(hi + 1j*hq)
        return OpticalSignal(out, carrier.grid)
