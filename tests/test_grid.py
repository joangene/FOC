import numpy as np
import pytest

from foc import SimulationGrid


def test_grid_axes_and_fft_convention():
    grid = SimulationGrid(fs=256e9, N=2**14)
    assert grid.N == 16384
    assert np.isclose(grid.T, 64e-9)
    assert np.isclose(grid.df, 15.625e6)
    assert np.isclose(grid.dt, 1/256e9)
    assert grid.t.shape == (grid.N,)
    assert grid.f.shape == (grid.N,)
    assert grid.t[0] == 0
    assert grid.t[-1] < grid.T
    assert grid.f[0] == 0
    assert grid.f[grid.N // 2] == -grid.fs/2
    np.testing.assert_allclose(grid.omega, 2*np.pi*grid.f)


def test_bin_centred_tone_fft():
    grid = SimulationGrid(fs=128e9, N=1024)
    bin_no = 80
    tone = np.exp(1j * 2*np.pi * grid.f[bin_no] * grid.t)
    spectrum = np.fft.fft(tone)
    assert np.argmax(np.abs(spectrum)) == bin_no
    assert np.isclose(abs(spectrum[bin_no]), grid.N)
    assert np.linalg.norm(np.delete(spectrum, bin_no)) < 1e-8 * grid.N


@pytest.mark.parametrize('N', [0, 1, 3, 15, -2, 2.5, True])
def test_invalid_sample_count(N):
    with pytest.raises((TypeError, ValueError)):
        SimulationGrid(fs=100e9, N=N)


@pytest.mark.parametrize('fs', [0, -1, np.inf, np.nan, '1e9', True])
def test_invalid_sample_rate(fs):
    with pytest.raises((TypeError, ValueError)):
        SimulationGrid(fs=fs, N=256)


def test_optional_absolute_optical_reference_frequency():
    legacy = SimulationGrid(fs=64e9, N=256)
    assert legacy.optical_reference_frequency_hz is None
    assert legacy == SimulationGrid(64e9, 256)
    ref = SimulationGrid(64e9, 256, optical_reference_frequency_hz=193.4e12)
    assert ref.optical_reference_frequency_hz == 193.4e12
    assert ref.fs == legacy.fs and ref.T == legacy.T and ref.df == legacy.df
    assert ref != legacy


@pytest.mark.parametrize('reference', [0, -193.4e12, np.inf, np.nan, True, '193.4e12'])
def test_invalid_absolute_optical_reference_frequency(reference):
    with pytest.raises((TypeError, ValueError)):
        SimulationGrid(64e9, 256, optical_reference_frequency_hz=reference)
