import numpy as np
import pytest
from foc import SimulationGrid, Laser, OpticalSignal

GRID=SimulationGrid(256e9,4096)

def test_power_dbm_to_w_and_constant_envelope():
    laser=Laser(power_dbm=3.0)
    e=laser.emit(GRID)
    assert isinstance(e,OpticalSignal) and e.grid==GRID
    assert e.average_power==pytest.approx(1e-3*10**.3)
    np.testing.assert_allclose(e.power,laser.power_w,atol=1e-17,rtol=1e-12)

def test_offset_encoded_in_samples_and_phase():
    f=32e9
    e=Laser(power_dbm=-3,frequency_offset_hz=f,initial_phase_rad=.3).emit(GRID)
    e0=Laser(power_dbm=-3,initial_phase_rad=.3).emit(GRID)
    np.testing.assert_allclose(e.samples/e0.samples,np.exp(1j*2*np.pi*f*GRID.t),atol=1e-13)
    assert e.average_power==pytest.approx(e0.average_power)

def test_noiseless_repeatable_and_phase_origin():
    a=Laser(initial_phase_rad=1.2,seed=15)
    e1=a.emit(GRID);e2=a.emit(GRID)
    np.testing.assert_array_equal(e1.samples,e2.samples)
    assert np.angle(e1.samples[0])==pytest.approx(1.2)

def test_wiener_linewidth_seed_and_randomness():
    a=Laser(linewidth_hz=5e6,seed=123)
    b=Laser(linewidth_hz=5e6,seed=123)
    c=Laser(linewidth_hz=5e6,seed=124)
    x=a.emit(GRID).samples; y=b.emit(GRID).samples; z=c.emit(GRID).samples
    np.testing.assert_array_equal(x,y)
    assert not np.array_equal(x,z)
    assert not np.array_equal(x,a.emit(GRID).samples)
    assert np.angle(x[0])==pytest.approx(0)
    assert np.abs(x).mean()==pytest.approx(np.sqrt(1e-3))

def test_phase_noise_variance_is_physical():
    fwhm=20e6
    e=Laser(linewidth_hz=fwhm,seed=123).emit(SimulationGrid(256e9,2**17))
    dphi=np.angle(e.samples[1:]*np.conjugate(e.samples[:-1]))
    var=2*np.pi*fwhm/e.grid.fs
    assert np.var(dphi)==pytest.approx(var,rel=.03)

@pytest.mark.parametrize('kwargs',[
    {'power_dbm':True},{'power_dbm':float('nan')},{'frequency_offset_hz':float('inf')},
    {'initial_phase_rad':True},{'linewidth_hz':-1},{'linewidth_hz':float('nan')},
    {'seed':-1},{'seed':2.5},{'seed':True},
])
def test_invalid_laser_settings(kwargs):
    with pytest.raises((TypeError,ValueError)):
        Laser(**kwargs)

def test_offset_alias_rejection_and_bad_grid():
    with pytest.raises(ValueError):Laser(frequency_offset_hz=GRID.fs/2).emit(GRID)
    with pytest.raises(TypeError):Laser().emit('grid')
