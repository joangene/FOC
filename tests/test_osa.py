"""Physical and numerical consistency checks for OSA phase 1."""
import math

import numpy as np
import pytest

from foc import OSA, OpticalSignal, OpticalSpectrum, SimulationGrid


def tone(grid, power_w=1e-3, offset=0):
    return OpticalSignal(np.sqrt(power_w) * np.exp(2j*np.pi*offset*grid.t), grid)


def test_measured_cw_is_absolute_dbm_and_independent_of_rbw():
    grid=SimulationGrid(fs=256e9,N=8192)
    signal=tone(grid, offset=60e9)
    for rbw in [0.5e9,1e9,4e9]:
        spectrum=OSA(rbw,center=60e9,span=2e9,points=3).measure(signal)
        assert spectrum.power_dbm[1] == pytest.approx(0, abs=1e-8)
        assert spectrum.power_w[1] == pytest.approx(signal.average_power,rel=1e-12)


def test_gaussian_fwhm_three_db():
    grid=SimulationGrid(fs=256e9,N=8192)
    signal=tone(grid,offset=0)
    spectrum=OSA(1e9,span=1e9,points=3).measure(signal)
    assert spectrum.power_w[0]/spectrum.power_w[1] == pytest.approx(0.5,rel=1e-10)
    assert spectrum.power_w[2]/spectrum.power_w[1] == pytest.approx(0.5,rel=1e-10)


def test_parseval_perbin_normalization_is_exact():
    grid=SimulationGrid(fs=256e9,N=8192)
    rng=np.random.default_rng(123)
    A=(rng.standard_normal(grid.N)+1j*rng.standard_normal(grid.N))*2e-2
    sig=OpticalSignal(A,grid)
    total=np.sum(np.abs(np.fft.fft(sig.samples)/grid.N)**2)
    assert total == pytest.approx(sig.average_power,rel=1e-13)


def test_flat_spectrum_power_converts_by_equivalent_noise_bandwidth():
    # Unit-power complex delta[n] gives exactly flat *periodogram* p_k=1/N^2
    # across grid frequencies, so measured central power obeys ENBW near-continuum.
    grid=SimulationGrid(fs=256e9,N=8192)
    samples=np.zeros(grid.N,dtype=complex); samples[0]=1.0
    sig=OpticalSignal(samples,grid)
    spec=OSA(1e9,center=0,span=2e9,points=3).measure(sig)
    expected=sig.average_power * spec.equivalent_noise_bandwidth_hz/grid.fs
    assert spec.power_w[1] == pytest.approx(expected, rel=1e-12)


def test_two_separated_lines_peaks_and_power_ratio():
    grid=SimulationGrid(fs=256e9,N=8192)
    a=tone(grid,power_w=1e-3,offset=-60e9)
    b=tone(grid,power_w=1e-4,offset=60e9)
    wd=OpticalSignal(a.samples+b.samples,grid)
    spec=OSA(1e9,center=0,span=120e9,points=3).measure(wd)
    assert spec.power_dbm[0] == pytest.approx(0.0,abs=1e-8)
    assert spec.power_dbm[-1] == pytest.approx(-10.0,abs=1e-8)
    assert wd.average_power == pytest.approx(1.1e-3,rel=1e-12)


def test_sweep_outside_grid_rejected():
    grid=SimulationGrid(fs=256e9,N=8192)
    with pytest.raises(ValueError,match='Nyquist'):
        OSA(1e9,center=60e9,span=160e9).measure(tone(grid))


@pytest.mark.parametrize('kwargs', [dict(rbw=0),dict(rbw=-1),dict(rbw=float('nan')),
                                   dict(rbw=1e9,span=0),dict(rbw=1e9,points=1),
                                   dict(rbw=1e9,points=True),dict(rbw=1e9,center=float('inf'))])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        OSA(**kwargs)


def test_output_arrays_read_only():
    grid=SimulationGrid(fs=256e9,N=8192)
    spec=OSA(1e9,points=3).measure(tone(grid))
    assert isinstance(spec,OpticalSpectrum)
    assert not spec.power_w.flags.writeable
    assert not spec.frequencies_hz.flags.writeable
    assert spec.equivalent_noise_bandwidth_hz/1e9 == pytest.approx(math.sqrt(math.pi/(4*math.log(2))))
