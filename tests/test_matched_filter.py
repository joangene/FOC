"""Receive RRC matched filter: waveform fidelity, noise and public I/Q API."""

import numpy as np
import pytest

from foc import (ElectricalSignal, MatchedFilter, PulseShaper,
                 SimulationGrid, SymbolSampler, SymbolSignal)


def _iq(grid, values, unit="V"):
    return (ElectricalSignal(values.real, grid, unit=unit),
            ElectricalSignal(values.imag, grid, unit=unit))


def _complex(iq):
    return iq[0].samples + 1j * iq[1].samples


def _transmitted(grid, rate=32e9, beta=0.2, span=12, seed=11):
    rng = np.random.default_rng(seed)
    count = int(np.ceil(rate * grid.T))
    values = (rng.choice([-3, -1, 1, 3], count)
              + 1j*rng.choice([-3, -1, 1, 3], count)) / np.sqrt(10)
    symbols = SymbolSignal(values, rate)
    i, q = PulseShaper(grid, pulse="rrc", roll_off=beta,
                       span_symbols=span, boundary="zero").shape(symbols)
    return symbols, i, q


@pytest.mark.parametrize("beta", [0, 0.2, 0.5, 1.0])
def test_taps_are_real_symmetric_readonly_and_have_nominal_span(beta):
    grid = SimulationGrid(256e9, 8192)
    filt = MatchedFilter(32e9, roll_off=beta, span_symbols=12)
    h = filt.taps(grid)
    assert h.shape == (97,)
    assert h.dtype == np.float64
    assert not h.flags.writeable
    np.testing.assert_allclose(h, h[::-1], atol=1e-15, rtol=1e-15)
    assert np.all(np.isfinite(h))


def test_discrete_pulse_matched_unit_gain_without_fitted_normalization():
    grid = SimulationGrid(256e9, 1024)
    f = MatchedFilter(32e9, 0.2, 12)
    h = f.taps(grid)
    shaper = PulseShaper(grid, pulse="rrc", roll_off=0.2, span_symbols=12)
    points = (np.arange(len(h))-len(h)//2) / 8
    pulse = shaper.pulse_response(points)
    assert np.dot(h, pulse) == pytest.approx(1.0, abs=2e-15)


@pytest.mark.parametrize("beta, threshold", [(0.2, 0.015), (0.5, 0.015), (1.0, 0.015)])
def test_16qam_rrc_pair_recovers_symbols_without_gain_fit(beta, threshold):
    grid = SimulationGrid(256e9, 8192)
    symbols, i, q = _transmitted(grid, beta=beta)
    actual_i, actual_q = MatchedFilter(32e9, beta).filter(i, q)
    recovered = actual_i.samples[::8] + 1j*actual_q.samples[::8]
    interior = slice(12, -12)
    target = symbols.symbols[interior]
    err = np.linalg.norm(recovered[interior]-target)/np.linalg.norm(target)
    assert err < threshold
    assert actual_i.unit == actual_q.unit == "normalized"
    assert actual_i.grid is grid and actual_q.grid is grid


def test_no_matched_filter_is_worse_for_rrc_16qam():
    grid = SimulationGrid(256e9, 8192)
    symbols, i, q = _transmitted(grid, beta=0.25)
    without = i.samples[::8] + 1j*q.samples[::8]
    with_mf = _complex(MatchedFilter(32e9, 0.25).filter(i,q))[::8]
    target = symbols.symbols[12:-12]
    evm_raw = np.linalg.norm(without[12:-12]-target)/np.linalg.norm(target)
    evm_matched = np.linalg.norm(with_mf[12:-12]-target)/np.linalg.norm(target)
    assert evm_matched < 0.02
    assert evm_matched < evm_raw * 0.2


def test_fractional_samples_per_symbol_and_symbol_sampler_compatibility():
    grid = SimulationGrid(256e9, 8192)
    rate = 40e9   # 6.4 samples per symbol
    symbols, i, q = _transmitted(grid, rate=rate, beta=0.25)
    filt = MatchedFilter(rate, 0.25)
    assert len(filt.taps(grid)) == 77
    ri, rq = filt.filter(i, q)
    samples = SymbolSampler(rate).sample(ri, rq, max_symbols=len(symbols.symbols)).samples
    err = np.linalg.norm(samples[12:-12]-symbols.symbols[12:-12])/np.linalg.norm(symbols.symbols[12:-12])
    assert err < .025  # includes cubic fractional-sample interpolation


def test_matched_filter_noise_gain_agrees_with_sum_squared_taps():
    grid = SimulationGrid(256e9, 32768)
    filt = MatchedFilter(32e9, 0.2)
    h = filt.taps(grid)
    rng = np.random.default_rng(123)
    waveform = rng.normal(size=grid.N) + 1j*rng.normal(size=grid.N)
    y = _complex(filt.filter(*_iq(grid, waveform, unit="A")))
    # The white input has per-quadrature variance 1; the matched-filter
    # variance is sum(h**2), up to statistical uncertainty.
    interior = y[1000:-1000]
    assert np.var(interior.real) == pytest.approx(float(np.sum(h*h)), rel=0.05)
    assert np.var(interior.imag) == pytest.approx(float(np.sum(h*h)), rel=0.05)


def test_impulse_response_is_linearly_convolved_and_no_wraparound():
    grid = SimulationGrid(256e9, 1024)
    filt = MatchedFilter(32e9)
    z = np.zeros(grid.N, dtype=complex)
    z[-1] = 1.0 + 2j
    result = _complex(filt.filter(*_iq(grid, z)))
    np.testing.assert_allclose(result[:100], 0, atol=5e-14)
    # Centered coefficient appears at the impulse position; no wrap.
    assert result[-1] == pytest.approx((1 + 2j)*filt.taps(grid)[48])


def test_real_imaginary_channels_receive_identical_filter_and_preserve_unit():
    grid = SimulationGrid(256e9, 1024)
    z = np.random.default_rng(88).normal(size=grid.N)
    f = MatchedFilter(32e9)
    ri, rq = f.filter(*_iq(grid, z + 1j*z, unit="V"))
    np.testing.assert_allclose(ri.samples, rq.samples, atol=1e-14)
    assert ri.unit == rq.unit == "V"
    assert ri.grid is grid and rq.grid is grid
    assert not np.shares_memory(ri.samples, z)


@pytest.mark.parametrize("params, expected", [
    ({"symbol_rate": 0}, ValueError),
    ({"symbol_rate": -1}, ValueError),
    ({"symbol_rate": np.inf}, ValueError),
    ({"symbol_rate": True}, TypeError),
    ({"symbol_rate": "32e9"}, TypeError),
    ({"symbol_rate": 32e9, "roll_off": -0.01}, ValueError),
    ({"symbol_rate": 32e9, "roll_off": 1.01}, ValueError),
    ({"symbol_rate": 32e9, "roll_off": np.nan}, ValueError),
    ({"symbol_rate": 32e9, "roll_off": True}, TypeError),
    ({"symbol_rate": 32e9, "span_symbols": 3}, ValueError),
    ({"symbol_rate": 32e9, "span_symbols": 0}, ValueError),
    ({"symbol_rate": 32e9, "span_symbols": True}, TypeError),
    ({"symbol_rate": 32e9, "span_symbols": 12.0}, TypeError),
])
def test_invalid_configuration(params, expected):
    with pytest.raises(expected):
        MatchedFilter(**params)


def test_grid_and_input_validation():
    grid = SimulationGrid(256e9, 1024)
    i = ElectricalSignal(np.zeros(grid.N), grid, unit="V")
    q = ElectricalSignal(np.zeros(grid.N), grid, unit="V")
    filt = MatchedFilter(32e9)
    with pytest.raises(TypeError):
        filt.taps(None)
    with pytest.raises(TypeError):
        filt.filter(i, np.zeros(grid.N))
    with pytest.raises(ValueError, match="same SimulationGrid"):
        filt.filter(i, ElectricalSignal(np.zeros(2048), SimulationGrid(256e9, 2048), unit="V"))
    with pytest.raises(ValueError, match="identical units"):
        filt.filter(i, ElectricalSignal(np.zeros(grid.N), grid, unit="A"))
    with pytest.raises(ValueError, match="Sampling rate"):
        MatchedFilter(32e9, 0.5).filter(
            ElectricalSignal(np.zeros(1024), SimulationGrid(40e9, 1024)),
            ElectricalSignal(np.zeros(1024), SimulationGrid(40e9, 1024)))
    with pytest.raises(ValueError, match="exceed grid.N"):
        MatchedFilter(32e9, span_symbols=200).taps(grid)
