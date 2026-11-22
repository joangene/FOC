import numpy as np
import pytest
from foc import (DigitalScaler, DAC, SimulationGrid, ElectricalSignal,
                               BitGenerator, QAMMapper, PulseShaper)
GRID=SimulationGrid(128e9,1024)

def norm(x):
    return ElectricalSignal(np.asarray(x,dtype=float),GRID,'normalized')

def iq(a=1.5,b=0.4):
    return norm(np.linspace(-a,a,GRID.N)),norm(np.linspace(-b,b,GRID.N))

def test_fixed_gain_and_units():
    i,q=iq()
    s=DigitalScaler(gain=.3)
    oi,oq=s.scale(i,q)
    assert oi.grid is GRID and oq.grid is GRID
    assert oi.unit==oq.unit=='normalized'
    assert s.gain_for(i,q)==pytest.approx(.3)
    np.testing.assert_allclose(oi.samples,.3*i.samples)
    np.testing.assert_allclose(oq.samples,.3*q.samples)

def test_auto_peak_two_branch_and_backoff():
    i,q=iq(1.5,0.4)
    s=DigitalScaler(mode='auto',backoff_db=6)
    gain=s.gain_for(i,q)
    assert gain==pytest.approx(10**(-6/20)/1.5)
    a,b=s.scale(i,q)
    assert max(np.max(np.abs(a.samples)),np.max(np.abs(b.samples)))==pytest.approx(10**(-6/20))
    np.testing.assert_allclose(a.samples/i.samples[100], gain*i.samples/i.samples[100])
    assert np.max(np.abs(b.samples))==pytest.approx(.4*gain)

def test_auto_zero_and_fixed_zero():
    i=norm(np.zeros(GRID.N)); q=norm(np.zeros(GRID.N))
    s=DigitalScaler(mode='auto')
    assert s.gain_for(i,q)==1.0
    a,b=s.scale(i,q)
    assert not np.any(a.samples) and not np.any(b.samples)
    assert not np.any(DigitalScaler(gain=0).scale(*iq())[0].samples)

def test_no_clipping_with_fixed_gain():
    i,q=iq(1.4,1.2)
    a,b=DigitalScaler(gain=1).scale(i,q)
    assert max(np.max(abs(a.samples)),np.max(abs(b.samples)))>1
    assert np.max(abs(DAC(8).convert(a).samples))<=1

def test_round_trip_unchanged_input():
    i,q=iq()
    a,b=DigitalScaler(gain=.25).scale(i,q)
    assert not a.samples.flags.writeable
    assert np.max(np.abs(i.samples))==1.5
    np.testing.assert_allclose(DigitalScaler(gain=4).scale(a,b)[0].samples,i.samples)

@pytest.mark.parametrize('kwargs',[
    {'mode':'impossible'},{'gain':-1},{'gain':float('nan')},{'gain':True},
    {'backoff_db':-1},{'backoff_db':float('inf')},
    {'backoff_db':2},{'mode':'auto','gain':2},
])
def test_invalid_parameters(kwargs):
    with pytest.raises((TypeError,ValueError)):DigitalScaler(**kwargs)

def test_reject_wrong_type_unit_grid():
    i,q=iq()
    with pytest.raises(TypeError):DigitalScaler().scale(i,np.zeros(GRID.N))
    with pytest.raises(ValueError,match='normalized'):
        DigitalScaler().scale(i,ElectricalSignal(q.samples,GRID,'V'))
    other=ElectricalSignal(q.samples,SimulationGrid(256e9,1024),'normalized')
    with pytest.raises(ValueError,match='Grid'):DigitalScaler().scale(i,other)

def test_chain_rrc_common_scaling():
    grid=SimulationGrid(256e9,4096)
    Rs=32e9
    syms=QAMMapper(16,Rs).map(BitGenerator(seed=2026).generate(4*int(Rs*grid.T)))
    i,q=PulseShaper(grid,pulse='rrc',roll_off=.25,boundary='periodic').shape(syms)
    out=DigitalScaler(mode='auto',backoff_db=2).scale(i,q)
    assert max(np.max(abs(z.samples)) for z in out)==pytest.approx(10**(-2/20))
    assert max(np.max(abs(DAC(6).convert(z).samples)) for z in out)<=1+1e-12
