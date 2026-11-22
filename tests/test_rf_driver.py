import numpy as np
import pytest
from foc import SimulationGrid, ElectricalSignal, RFDriver, DAC, DigitalScaler
GRID=SimulationGrid(100e9,1024)

def sig(x,unit='V'):
    return ElectricalSignal(np.full(GRID.N,x,dtype=float),GRID,unit)

def test_ideal_transfer():
    s=ElectricalSignal(np.linspace(-1,1,GRID.N),GRID,'V')
    out=RFDriver(gain=3.2,bias_voltage=.15).drive(s)
    np.testing.assert_allclose(out.samples,3.2*s.samples+.15)
    assert out.unit=='V' and out.grid is GRID

def test_output_saturation_after_bias():
    x=ElectricalSignal(np.linspace(-2,2,GRID.N),GRID,'V')
    y=RFDriver(gain=2,bias_voltage=.6,output_limit_voltage=1.5).drive(x).samples
    np.testing.assert_allclose(y,np.clip(2*x.samples+.6,-1.5,1.5))
    assert y[0]==-1.5 and y[-1]==1.5

def test_two_branches_independent():
    i=RFDriver(gain=4,bias_voltage=.1).drive(sig(.5))
    q=RFDriver(gain=3,bias_voltage=-.2).drive(sig(.5))
    np.testing.assert_allclose(i.samples,2.1)
    np.testing.assert_allclose(q.samples,1.3)

def test_signed_zero_gain_and_no_saturation():
    np.testing.assert_array_equal(RFDriver(gain=-1).drive(sig(.75)).samples,-.75*np.ones(GRID.N))
    np.testing.assert_array_equal(RFDriver(gain=0,bias_voltage=1.1).drive(sig(.75)).samples,1.1*np.ones(GRID.N))

def test_preserves_input_and_samples_readonly():
    x=sig(.5)
    y=RFDriver(gain=5).drive(x)
    assert not y.samples.flags.writeable
    np.testing.assert_allclose(x.samples,.5)

def test_dac_to_driver_chain():
    inp=ElectricalSignal(np.linspace(-1,1,GRID.N),GRID,'normalized')
    volts=DAC(8,1.0).convert(inp)
    v=RFDriver(gain=4.2,bias_voltage=.25).drive(volts)
    assert np.max(abs(v.samples-.25))==pytest.approx(4.2)

@pytest.mark.parametrize('kwargs',[
    {'gain':float('inf')},{'gain':True},{'gain':'2'},
    {'bias_voltage':float('nan')},{'bias_voltage':True},
    {'output_limit_voltage':0},{'output_limit_voltage':-1},
    {'output_limit_voltage':float('nan')},{'output_limit_voltage':True},
])
def test_invalid_params(kwargs):
    with pytest.raises((TypeError,ValueError)):RFDriver(**kwargs)

def test_reject_non_voltage():
    with pytest.raises(ValueError):RFDriver().drive(sig(.5,'normalized'))
    with pytest.raises(TypeError):RFDriver().drive(np.ones(GRID.N))
