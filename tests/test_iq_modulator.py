import numpy as np
import pytest
from foc import (SimulationGrid,ElectricalSignal,OpticalSignal,
                               Laser,IQModulator,Predistorter,DAC,RFDriver)
G=SimulationGrid(256e9,1024)
E=Laser(power_dbm=0).emit(G)

def volt(value,grid=G):
    return ElectricalSignal(np.full(grid.N,value),grid,'V')

def test_ideal_null_and_full_swing_power():
    m=IQModulator(vpi=4)
    assert m.modulate(E,volt(0),volt(0)).average_power==pytest.approx(0,abs=1e-27)
    for i,q in [(4,4),(4,-4),(-4,4),(-4,-4)]:
        assert m.modulate(E,volt(i),volt(q)).average_power==pytest.approx(.5e-3)
    np.testing.assert_allclose(m.mzm_field_transfer(np.array([-4,0,4])),[-1,0,1],atol=1e-15)

def test_finite_er_power_and_residual_chirp():
    m=IQModulator(vpi=4,extinction_ratio_db=20)
    v=np.array([0,1,2,3,4.])
    h=m.mzm_field_transfer(v)
    assert abs(h[0])**2==pytest.approx(.01)
    assert abs(h[-1])**2==pytest.approx(1)
    assert abs(h[-1])**2/abs(h[0])**2==pytest.approx(100)
    assert np.ptp(np.unwrap(np.angle(h)))>1
    # Both branches zero, finite residual optical power Pin*epsilon**2/2.
    assert m.modulate(E,volt(0),volt(0)).average_power==pytest.approx(.5e-3*.01)

def test_extra_insertion_loss_and_shared_field_phase():
    m=IQModulator(4,insertion_loss_db=6)
    out=m.modulate(E,volt(4),volt(4))
    assert out.average_power==pytest.approx(E.average_power*.5*10**(-.6))
    freq=Laser(power_dbm=0,frequency_offset_hz=20e9).emit(G)
    shifted=m.modulate(freq,volt(4),volt(4))
    np.testing.assert_allclose(shifted.samples/out.samples,freq.samples/E.samples,atol=1e-13)

def test_voltage_bias_changes_transfer():
    m=IQModulator(4)
    a=m.modulate(E,volt(0),volt(0)).samples
    b=m.modulate(E,volt(2),volt(0)).samples
    assert np.abs(a).max()<1e-13
    assert np.abs(b).min()>0

def test_exact_full_chain_with_predistorter():
    samples=np.tile([-1,-1/3,1/3,1],G.N//4)
    pred=Predistorter()
    ui,uq=pred.predistort(ElectricalSignal(samples,G,'normalized'),ElectricalSignal(-samples,G,'normalized'))
    vi=RFDriver(gain=4).drive(DAC().convert(ui))
    vq=RFDriver(gain=4).drive(DAC().convert(uq))
    out=IQModulator(4).modulate(E,vi,vq)
    np.testing.assert_allclose(out.samples/(.5*E.samples),samples-1j*samples,atol=1e-14)

def test_finite_dac_quantization_breaks_exact_compensation():
    samples=np.linspace(-1,1,G.N)
    pred=Predistorter()
    ui,_=pred.predistort(ElectricalSignal(samples,G,'normalized'),ElectricalSignal(samples*0,G,'normalized'))
    va=RFDriver(gain=4).drive(DAC().convert(ui))
    vb=RFDriver(gain=4).drive(DAC(5).convert(ui))
    h=IQModulator(4)
    err=np.max(np.abs(h.mzm_field_transfer(va.samples).real-samples))
    err_q=np.max(np.abs(h.mzm_field_transfer(vb.samples).real-samples))
    assert err<1e-14 and err_q>1e-4

@pytest.mark.parametrize('kwargs',[
    {'vpi':0},{'vpi':-2},{'vpi':'4'}, {'vpi':True},
    {'extinction_ratio_db':0},{'extinction_ratio_db':-3},{'extinction_ratio_db':float('inf')},
    {'extinction_ratio_db':True},{'insertion_loss_db':-1},
    {'insertion_loss_db':float('nan')},{'insertion_loss_db':True},
])
def test_invalid_settings(kwargs):
    with pytest.raises((TypeError,ValueError)):
        IQModulator(vpi=4,**kwargs) if 'vpi' not in kwargs else IQModulator(**kwargs)

def test_reject_bad_sources():
    m=IQModulator(vpi=4)
    with pytest.raises(TypeError):m.modulate(np.ones(G.N),volt(1),volt(1))
    with pytest.raises(TypeError):m.modulate(E,np.ones(G.N),volt(1))
    with pytest.raises(ValueError):m.modulate(E,ElectricalSignal(np.zeros(G.N),G,'normalized'),volt(1))
    with pytest.raises(ValueError):m.modulate(E,volt(1),volt(1,SimulationGrid(128e9,1024)))
    with pytest.raises(ValueError):m.mzm_field_transfer(1+1j)
