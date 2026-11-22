"""PulseShaper: pulse limits, interface, normalization, and mixed symbol rates."""

import numpy as np
import pytest

from foc import (
    SimulationGrid, BitGenerator, QAMMapper, PulseShaper,
    ElectricalSignal, SymbolSignal,
)


def test_16qam_chain_two_real_normalized_branches():
    grid = SimulationGrid(fs=256e9, N=2**13)
    Rs = 32e9
    syms = QAMMapper(16, Rs).map(BitGenerator(seed=7).generate(4 * int(Rs*grid.T)))
    I, Q = PulseShaper(grid).shape(syms)
    assert isinstance(I, ElectricalSignal) and isinstance(Q, ElectricalSignal)
    assert I.unit == Q.unit == "normalized"
    assert I.grid is grid and Q.grid is grid
    assert I.samples.shape == Q.samples.shape == (grid.N,)
    assert np.all(np.isfinite(I.samples)) and np.all(np.isfinite(Q.samples))
    assert np.std(I.samples) > 0 and np.std(Q.samples) > 0


@pytest.mark.parametrize("pulse", ["rc", "rrc"])
@pytest.mark.parametrize("beta", [0, .1, .25, .5, 1.])
def test_pulse_response_symmetry_and_finiteness(pulse, beta):
    sh = PulseShaper(SimulationGrid(256e9, 512), pulse=pulse, roll_off=beta)
    x = np.linspace(-10, 10, 1001)
    h = sh.pulse_response(x)
    assert np.all(np.isfinite(h))
    np.testing.assert_allclose(h, h[::-1], atol=1e-12)
    if pulse == "rc":
        assert h[500] == pytest.approx(1., abs=1e-13)
    else:
        assert h[500] == pytest.approx(1-beta+4*beta/np.pi, abs=1e-13)


def test_rc_nyquist_samples_reproduce_input_symbols_inside_frame():
    grid = SimulationGrid(256e9, 2**14)
    syms = SymbolSignal(np.random.default_rng(16).standard_normal(2048)
                        + 1j*np.random.default_rng(17).standard_normal(2048), 32e9)
    I, Q = PulseShaper(grid, pulse='rc', roll_off=.2, span_symbols=12).shape(syms)
    sampled = I.samples[8*6::8] + 1j*Q.samples[8*6::8]
    np.testing.assert_allclose(sampled[:-6], syms.symbols[6:-6], atol=1e-12)


def test_rrc_is_not_nyquist_by_itself():
    grid = SimulationGrid(256e9, 2**13)
    syms = SymbolSignal(np.random.default_rng(7).standard_normal(1024).astype(complex), 32e9)
    I, Q = PulseShaper(grid, pulse='rrc', roll_off=.25).shape(syms)
    assert np.mean(np.abs(I.samples[8*7:-8*7:8] - syms.symbols[7:-7])) > .002
    assert np.allclose(Q.samples, 0)


def test_pulse_at_rc_singularity_beta_half():
    grid = SimulationGrid(256e9, 2**10)
    sh = PulseShaper(grid, pulse='rc', roll_off=0.5)
    h = sh.pulse_response(np.array([-1., 1.]))
    np.testing.assert_allclose(h, [0.25*np.sin(np.pi), 0.25*np.sin(np.pi)], atol=1e-13)


def test_rrc_special_points_analytic():
    sh = PulseShaper(SimulationGrid(256e9, 1024), pulse='rrc', roll_off=.25)
    h = sh.pulse_response(np.array([-1., 0., 1.]))
    assert np.all(np.isfinite(h))
    np.testing.assert_allclose(h[0], h[-1], atol=1e-12)
    assert h[1] == pytest.approx(1-.25+1/np.pi)


def test_mixed_symbol_rates_and_fractional_sps_on_shared_grid():
    grid = SimulationGrid(256e9, 2**14)
    a = SymbolSignal(np.ones(2048, complex), 32e9)
    b = SymbolSignal(np.ones(2560, complex), 40e9)
    sh = PulseShaper(grid, boundary='periodic', roll_off=.25)
    Ia, Qa = sh.shape(a)
    Ib, Qb = sh.shape(b)
    assert grid.fs/b.symbol_rate == 6.4
    assert np.mean(Ia.samples) == pytest.approx(1, abs=0.01)
    assert np.mean(Ib.samples) == pytest.approx(1, abs=0.01)
    assert Ia.grid is Ib.grid and Qa.grid is Qb.grid


def test_arbitrary_rate_and_zero_boundary_not_require_integer_frame():
    grid = SimulationGrid(256e9, 2**12)
    Rs = 33.3e9
    n_syms = int(np.ceil(grid.T*Rs))
    syms = SymbolSignal(np.ones(n_syms,dtype=complex), Rs)
    I, Q = PulseShaper(grid, boundary='zero').shape(syms)
    assert np.all(np.isfinite(I.samples)) and np.all(Q.samples == 0)
    with pytest.raises(ValueError, match="periodic boundary"):
        PulseShaper(grid, boundary='periodic').shape(syms)


def test_periodic_repetition_matches_cyclic_symbol_shift():
    grid = SimulationGrid(256e9, 2**11)
    symbols = SymbolSignal(np.random.default_rng(12).standard_normal(256).astype(complex), 32e9)
    sh = PulseShaper(grid, pulse='rrc', boundary='periodic')
    I0, _ = sh.shape(symbols)
    I1, _ = sh.shape(SymbolSignal(np.roll(symbols.symbols, 1), 32e9))
    np.testing.assert_allclose(I1.samples, np.roll(I0.samples, 8), atol=1e-12)


@pytest.mark.parametrize("pulse", ["rc", "rrc"])
def test_impulse_far_from_center_is_zero_if_outside_span(pulse):
    grid = SimulationGrid(256e9, 2**12)
    symbols = np.zeros(512, dtype=complex)
    symbols[256] = 1.0+1.0j
    I, Q = PulseShaper(grid, pulse=pulse, span_symbols=8).shape(SymbolSignal(symbols, 32e9))
    np.testing.assert_allclose(I.samples, Q.samples)
    assert I.samples[8*(256+5)] == 0
    assert I.samples[8*(256-5)] == 0


@pytest.mark.parametrize("kwargs", [
    {"pulse": "gaussian"}, {"roll_off": -0.1}, {"roll_off": 1.1},
    {"roll_off": "0.2"}, {"roll_off": np.nan}, {"span_symbols": 5},
    {"span_symbols": 0}, {"span_symbols": True}, {"boundary": "auto"},
])
def test_invalid_configurations(kwargs):
    with pytest.raises((TypeError, ValueError)):
        PulseShaper(SimulationGrid(256e9, 2**10), **kwargs)


def test_reject_invalid_grid_and_symbol_input():
    with pytest.raises(TypeError):
        PulseShaper(None)
    with pytest.raises(TypeError):
        PulseShaper(SimulationGrid(256e9, 1024)).shape(np.ones(30))


def test_reject_aliasing_bandwidth_condition():
    grid = SimulationGrid(40e9, 1024)
    s = SymbolSignal(np.ones(512, complex), 32e9)
    with pytest.raises(ValueError, match="Sampling rate"):
        PulseShaper(grid, roll_off=.25).shape(s)


def test_no_average_energy_normalization():
    grid = SimulationGrid(256e9, 2048)
    syms = SymbolSignal(np.ones(256, complex), 32e9)
    sh = PulseShaper(grid, pulse='rc', roll_off=.2, boundary='periodic')
    I, _ = sh.shape(syms)
    assert np.mean(I.samples**2) == pytest.approx(1, abs=.02)
    assert I.samples[0] == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize("beta", [0, 0.05, 0.25, 0.5, 0.75, 1.0])
def test_time_rc_pulse_compact_symmetric_and_interpolating(beta):
    sh = PulseShaper(SimulationGrid(256e9, 1024), pulse="time_rc", roll_off=beta)
    x = np.linspace(-1.3, 1.3, 5201)
    h = sh.pulse_response(x)
    np.testing.assert_allclose(h, h[::-1], atol=3e-14)
    assert np.all((h >= 0) & (h <= 1))
    assert sh.pulse_response(np.array([0.]))[0] == pytest.approx(1.)
    np.testing.assert_array_equal(sh.pulse_response(np.array([-1., 1.])), [0., 0.])
    # Every two adjacent copies sum to one between symbol centers.
    u = np.linspace(0, 1, 5001)
    np.testing.assert_allclose(sh.pulse_response(u) + sh.pulse_response(u - 1),
                               np.ones_like(u), atol=1e-13)


@pytest.mark.parametrize("beta", [0, 0.1, 0.5, 1])
def test_time_rc_symbol_sample_recovery_and_no_overshoot(beta):
    grid = SimulationGrid(256e9, 2**13)
    rng = np.random.default_rng(41)
    s = SymbolSignal(rng.choice([-1, -1/3, 1/3, 1], 1024)
                     + 1j*rng.choice([-1, -1/3, 1/3, 1], 1024), 32e9)
    I, Q = PulseShaper(grid, pulse="time_rc", roll_off=beta,
                       boundary="periodic").shape(s)
    np.testing.assert_allclose(I.samples[::8] + 1j*Q.samples[::8],
                               s.symbols, atol=2e-13)
    assert max(np.max(np.abs(I.samples)), np.max(np.abs(Q.samples))) <= 1 + 1e-12
    assert I.unit == Q.unit == "normalized"


@pytest.mark.parametrize("beta", [0.0, 0.25, 0.7, 1.0])
def test_time_rc_flat_adjacent_equal_symbol_levels(beta):
    grid = SimulationGrid(256e9, 2**11)
    s = SymbolSignal(np.ones(256, complex) * (0.5+0.25j), 32e9)
    I, Q = PulseShaper(grid, pulse="time_rc", roll_off=beta,
                       boundary="periodic").shape(s)
    np.testing.assert_allclose(I.samples, 0.5, atol=1e-13)
    np.testing.assert_allclose(Q.samples, 0.25, atol=1e-13)


def test_time_rc_zero_boundary_and_short_frame():
    grid = SimulationGrid(256e9, 2**10)
    s = SymbolSignal(np.array([1+0j]), 32e9)
    I, Q = PulseShaper(grid, pulse="time_rc", roll_off=1.,
                       boundary="zero").shape(s)
    assert I.samples[0] == pytest.approx(1.)
    assert I.samples[2] == pytest.approx(np.cos(np.pi/8)**2)
    np.testing.assert_allclose(I.samples[8:], 0., atol=1e-15)
    np.testing.assert_allclose(Q.samples, 0.)


def test_time_rc_fractional_samples_per_symbol():
    grid = SimulationGrid(256e9, 2**14)
    s = SymbolSignal(np.ones(2560, complex), 40e9)
    I, Q = PulseShaper(grid, pulse="time_rc", roll_off=.5,
                       boundary="periodic").shape(s)
    assert grid.fs / s.symbol_rate == 6.4
    np.testing.assert_allclose(I.samples, 1., atol=1e-12)
    np.testing.assert_allclose(Q.samples, 0.)


def test_time_rc_requires_basic_temporal_sampling_but_no_false_bandlimit():
    s = SymbolSignal(np.ones(512, complex), 32e9)
    with pytest.raises(ValueError, match="Sampling rate"):
        PulseShaper(SimulationGrid(32e9, 1024), pulse="time_rc").shape(s)
    # The TIME-domain RC is not strictly bandlimited; its beta must not be
    # mistaken for Nyquist spectral roll-off in a sampling-rate validation.
    I, _ = PulseShaper(SimulationGrid(48e9, 1024),
                       pulse="time_rc", roll_off=1.).shape(s)
    assert np.all(np.isfinite(I.samples))


def test_existing_nyquist_models_unchanged_including_edge_response():
    grid = SimulationGrid(256e9, 2048)
    x = np.array([-1., 0., 1.])
    for pulse in ("rc", "rrc"):
        sh = PulseShaper(grid, pulse=pulse, roll_off=0.)
        np.testing.assert_allclose(sh.pulse_response(x), [0, 1, 0], atol=1e-13)
