"""Validation of the isolated, lossless chromatic-dispersion component."""

import numpy as np
import pytest

from foc import ChromaticDispersion, JonesOpticalSignal, OpticalSignal, SimulationGrid


def _field(seed=13):
    grid = SimulationGrid(fs=64e9, N=4096)
    rng = np.random.default_rng(seed)
    return OpticalSignal(rng.normal(size=grid.N) + 1j*rng.normal(size=grid.N), grid)


def test_identity_zero_distance_or_zero_dispersion():
    inp = _field()
    for model in (
        ChromaticDispersion(0, -21.7, 0.12),
        ChromaticDispersion(80, 0, 0),
    ):
        out = model.propagate(inp)
        np.testing.assert_allclose(out.samples, inp.samples, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("beta2,beta3", [(-21.7, 0), (0, 0.12), (-21.7, 0.12)])
def test_energy_is_conserved(beta2, beta3):
    inp = _field()
    out = ChromaticDispersion(80, beta2, beta3).propagate(inp)
    assert out.average_power == pytest.approx(inp.average_power, rel=1e-12)


def test_opposite_dispersion_perfectly_recovers_waveform():
    inp = _field()
    distorted = ChromaticDispersion(80, -21.7, 0.12).propagate(inp)
    recovered = ChromaticDispersion(80, 21.7, -0.12).propagate(distorted)
    np.testing.assert_allclose(recovered.samples, inp.samples, atol=2e-12, rtol=2e-12)


def test_beta3_is_not_cancelled_by_beta2_compensation_alone():
    inp = _field()
    distorted = ChromaticDispersion(4000, -21.7, 0.12).propagate(inp)
    imperfect = ChromaticDispersion(4000, 21.7).propagate(distorted)
    assert np.linalg.norm(imperfect.samples - inp.samples) / np.linalg.norm(inp.samples) > 0.01


def test_default_beta3_is_identical_to_explicit_zero():
    inp = _field()
    default = ChromaticDispersion(80, -21.7).propagate(inp)
    explicit = ChromaticDispersion(80, -21.7, 0.0).propagate(inp)
    np.testing.assert_array_equal(default.samples, explicit.samples)


def test_single_bin_tone_has_expected_frequency_domain_phase():
    grid = SimulationGrid(fs=80e9, N=1024)
    k = 37
    amplitude = np.exp(1j * 2 * np.pi * k * np.arange(grid.N) / grid.N)
    inp = OpticalSignal(amplitude, grid)
    length_km, beta2_ps2_per_km = 100, -21.7
    out = ChromaticDispersion(length_km, beta2_ps2_per_km).propagate(inp)
    expected = np.exp(-0.5j * beta2_ps2_per_km * 1e-24 * length_km * grid.omega[k]**2)
    np.testing.assert_allclose(out.samples, expected * amplitude, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("k", [37, -37])
def test_pure_beta3_tone_has_expected_odd_spectral_phase(k):
    grid = SimulationGrid(fs=160e9, N=1024)
    # Each tone sits exactly on an FFT bin, with a known signed offset.
    tone = np.exp(1j * 2 * np.pi * k * np.arange(grid.N) / grid.N)
    length_km, beta3 = 900, 0.12
    out = ChromaticDispersion(length_km, 0, beta3).propagate(OpticalSignal(tone, grid))
    omega = 2 * np.pi * (k * grid.df)
    expected = np.exp(-1j * beta3 * 1e-36 * length_km * omega**3 / 6)
    np.testing.assert_allclose(out.samples, expected * tone, rtol=1e-12, atol=1e-12)


def test_beta2_beta3_combined_matches_independent_fft_reference():
    # The shifted-FFT reference follows the standalone Week-2 notebook.
    inp = _field()
    grid = inp.grid
    beta2, beta3, L = -21.7, 0.12, 800
    f_shift = np.fft.fftshift(np.fft.fftfreq(grid.N, d=grid.dt))
    omega = 2 * np.pi * f_shift
    H = np.exp(-1j * L * (beta2 * 1e-24 * omega**2 / 2
                          + beta3 * 1e-36 * omega**3 / 6))
    expected = np.fft.ifft(np.fft.ifftshift(np.fft.fftshift(np.fft.fft(inp.samples)) * H))
    out = ChromaticDispersion(L, beta2, beta3).propagate(inp)
    np.testing.assert_allclose(out.samples, expected, atol=1e-12, rtol=1e-12)


def test_jones_components_propagate_independently_and_power_is_preserved():
    x = _field(seed=13)
    y = _field(seed=17)
    signal = JonesOpticalSignal(x, y)
    model = ChromaticDispersion(100, -21.7, 0.12)
    out = model.propagate(signal)
    assert isinstance(out, JonesOpticalSignal)
    assert out.average_power == pytest.approx(signal.average_power, rel=1e-12)
    np.testing.assert_allclose(out.x.samples, model.propagate(x).samples)
    np.testing.assert_allclose(out.y.samples, model.propagate(y).samples)


@pytest.mark.parametrize('kwargs,error', [
    ({'length_km': -1, 'beta2_ps2_per_km': -21.7}, ValueError),
    ({'length_km': np.inf, 'beta2_ps2_per_km': -21.7}, ValueError),
    ({'length_km': 80, 'beta2_ps2_per_km': np.nan}, ValueError),
    ({'length_km': True, 'beta2_ps2_per_km': -21.7}, TypeError),
    ({'length_km': 80, 'beta2_ps2_per_km': 'abc'}, TypeError),
    ({'length_km': 80, 'beta2_ps2_per_km': -21.7, 'beta3_ps3_per_km': np.inf}, ValueError),
    ({'length_km': 80, 'beta2_ps2_per_km': -21.7, 'beta3_ps3_per_km': np.nan}, ValueError),
    ({'length_km': 80, 'beta2_ps2_per_km': -21.7, 'beta3_ps3_per_km': True}, TypeError),
    ({'length_km': 80, 'beta2_ps2_per_km': -21.7, 'beta3_ps3_per_km': '0.1'}, TypeError),
])
def test_parameter_validation(kwargs, error):
    with pytest.raises(error):
        ChromaticDispersion(**kwargs)


def test_input_type_validation():
    with pytest.raises(TypeError):
        ChromaticDispersion(80, -21.7).propagate(np.ones(8))
