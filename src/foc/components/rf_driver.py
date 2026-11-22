"""Memoryless RF driver: gain, DC bias and optional voltage saturation.

This is one electrical branch. The model has no RF frequency response,
noise, rise-time limit, input impedance, slew rate, nonlinear gain curve,
or separate timing clock. It does not contain Vpi: an IQ modulator will own
its own half-wave voltage; the driver is configured accordingly.
"""
import math
from numbers import Real
import numpy as np
from ..core.signals import ElectricalSignal


class RFDriver:
    """Apply a static voltage gain, DC bias and optional output clipping.

    v_out[n] = clip(gain * v_in[n] + bias_voltage, ±output_limit_voltage).
    With output_limit_voltage=None, output clipping is disabled.

    Parameters
    ----------
    gain : float, default 1.0
        Signed dimensionless voltage gain (negative gain inverts polarity).
    bias_voltage : float, default 0.0
        Output DC bias [V], applied *after* gain and *before* saturation.
    output_limit_voltage : float or None, default None
        Symmetric absolute output limit [V], applied to the TOTAL voltage
        including bias. None selects the unsaturating ideal reference.

    Input/output: ElectricalSignal(unit='V'), same grid, real samples.
    One driver is used per I/Q branch; their parameters can differ.
    """

    def __init__(self,gain=1.0,bias_voltage=0.0,output_limit_voltage=None):
        for name,value in [('gain',gain),('bias_voltage',bias_voltage),
                           ('output_limit_voltage',output_limit_voltage)]:
            if value is None and name=='output_limit_voltage': continue
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):
                raise TypeError(f'{name} must be a real number.')
            if not math.isfinite(value):
                raise ValueError(f'{name} must be finite.')
        if output_limit_voltage is not None and output_limit_voltage<=0:
            raise ValueError('output_limit_voltage must be positive or None.')
        self.gain=float(gain)
        self.bias_voltage=float(bias_voltage)
        self.output_limit_voltage=(None if output_limit_voltage is None
                                   else float(output_limit_voltage))

    def drive(self,signal):
        """Convert input voltage to a new voltage waveform (same grid)."""
        if not isinstance(signal,ElectricalSignal):
            raise TypeError('signal must be an ElectricalSignal.')
        if signal.unit!='V':
            raise ValueError("RFDriver input must have unit='V'.")
        out=self.gain*signal.samples + self.bias_voltage
        if self.output_limit_voltage is not None:
            out=np.clip(out,-self.output_limit_voltage,+self.output_limit_voltage)
        return ElectricalSignal(samples=out,grid=signal.grid,unit='V')
