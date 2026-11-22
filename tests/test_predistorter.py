import numpy as np
import pytest
from foc import SimulationGrid, ElectricalSignal, Predistorter, DigitalScaler

G=SimulationGrid(256e9,1024)

def sig(x,grid=G,unit='normalized'):
    return ElectricalSignal(np.asarray(x) if np.ndim(x) else np.full(grid.N,x),grid,unit)

def test_arcsine_inverse_precise():
    x=np.linspace(-1,1,G.N)
    i,q=Predistorter().predistort(sig(x),sig(-x))
    np.testing.assert_allclose(np.sin(np.pi*i.samples/2),x,atol=1e-15)
    np.testing.assert_allclose(np.sin(np.pi*q.samples/2),-x,atol=1e-15)
    assert i.unit=='normalized' and q.grid==G
    assert i.samples[0]==pytest.approx(-1) and i.samples[-1]==pytest.approx(1)

def test_zero_and_no_input_mutation():
    x=sig(.4); y=sig(0)
    i,q=Predistorter().predistort(x,y)
    np.testing.assert_array_equal(q.samples,np.zeros(G.N))
    np.testing.assert_allclose(x.samples,.4)
    assert not i.samples.flags.writeable

def test_out_of_range_and_scaler_remedy():
    i,q=sig(np.linspace(-1.3,1.3,G.N)),sig(.25)
    with pytest.raises(ValueError,match='DigitalScaler'):
        Predistorter().predistort(i,q)
    ii,qq=DigitalScaler(mode='auto',backoff_db=1).scale(i,q)
    out=Predistorter().predistort(ii,qq)
    assert np.max(abs(out[0].samples))<1

def test_reject_invalid_inputs():
    pred=Predistorter()
    with pytest.raises(TypeError):pred.predistort(np.zeros(G.N),sig(0))
    with pytest.raises(ValueError):pred.predistort(sig(0,unit='V'),sig(0))
    with pytest.raises(ValueError):pred.predistort(sig(0),sig(0,grid=SimulationGrid(128e9,1024)))


def test_roundoff_at_full_scale_not_mistaken_for_physical_overdrive():
    eps = np.finfo(float).eps
    near_one = sig(1 + 2*eps)
    at_minus_one = sig(-1 - 2*eps)
    u_i,u_q = Predistorter().predistort(near_one, at_minus_one)
    np.testing.assert_array_equal(u_i.samples, np.ones(G.N))
    np.testing.assert_array_equal(u_q.samples, -np.ones(G.N))
    with pytest.raises(ValueError, match='DigitalScaler'):
        Predistorter().predistort(sig(1 + 1e-10), sig(0))
