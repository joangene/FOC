"""Physical contracts for the memoryless transimpedance amplifier."""
import numpy as np
import pytest
from foc import SimulationGrid, ElectricalSignal, OpticalSignal, TIA, CoherentFrontend, Laser

@pytest.fixture
def grid():
    return SimulationGrid(fs=128e9, N=256)

@pytest.mark.parametrize('bad',[0,-1,-1e3,np.nan,np.inf,-np.inf])
def test_reject_nonpositive_nonfinite_gain(bad):
    with pytest.raises(ValueError):
        TIA(bad)

@pytest.mark.parametrize('bad',[True,False,None,1j,'500'])
def test_reject_nonreal_gain(bad):
    with pytest.raises(TypeError):
        TIA(bad)

def test_current_to_volt_scale_preserves_grid_and_readonly(grid):
    wave=np.linspace(-1e-3,2e-3,grid.N)
    amp=TIA(transimpedance_ohm=1000.)
    v=amp.amplify(ElectricalSignal(wave,grid,unit='A'))
    assert v.unit=='V' and v.grid==grid
    np.testing.assert_allclose(v.samples,1000*wave,rtol=0,atol=1e-15)
    assert not v.samples.flags.writeable
    assert amp.transimpedance_ohm==1000

def test_tia_linear_amplification_and_no_clipping(grid):
    curr=ElectricalSignal(np.full(grid.N,0.1),grid,unit='A')
    v=TIA(1000).amplify(curr)
    np.testing.assert_allclose(v.samples,100)
    np.testing.assert_allclose(TIA(400).amplify(curr).samples,0.4*v.samples)

def test_reject_wrong_input(grid):
    tia=TIA()
    with pytest.raises(TypeError,match='ElectricalSignal'):
        tia.amplify(np.ones(grid.N))
    for unit in ('V','normalized'):
        with pytest.raises(ValueError,match="unit='A'"):
            tia.amplify(ElectricalSignal(np.ones(grid.N),grid,unit))

def test_coherent_analog_chain_IQ_physical_scale_and_phase(grid):
    sig=Laser(power_dbm=0,initial_phase_rad=0.4).emit(grid)
    lo=Laser(power_dbm=10,initial_phase_rad=-0.2).emit(grid)
    i,q=CoherentFrontend(responsivity=0.85).detect(sig,lo)
    vi,vq=TIA(400).amplify(i),TIA(400).amplify(q)
    expected=400*0.85*np.sqrt(1e-3*10e-3)*np.exp(0.6j)
    np.testing.assert_allclose(vi.samples+1j*vq.samples,expected,atol=1e-14)

def test_zero_input_yields_zero_output(grid):
    out=TIA(500).amplify(ElectricalSignal(np.zeros(grid.N),grid,'A'))
    assert out.unit=='V' and not np.any(out.samples)
