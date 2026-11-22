"""Carrier phase estimators: noise, ambiguity, phase diffusion and guardrails."""
import numpy as np
import pytest

from foc import (CarrierPhaseRecovery, CarrierPhaseResult, Laser,
                 SampledSymbols, SimulationGrid)


def _phase_noisy_samples(M=4, n=4096, linewidth_hz=120e3, phase0=0.20,
                         rate=32e9, sigma=0.025, seed=31, unit='normalized'):
    rng = np.random.default_rng(seed)
    grid = SimulationGrid(rate, n)
    L = int(np.sqrt(M))
    levels = np.arange(-(L-1), L, 2)/(L-1)
    ideal = rng.choice(levels, n) + 1j*rng.choice(levels, n)
    tx = Laser(power_dbm=0.0, initial_phase_rad=phase0,
               linewidth_hz=linewidth_hz, seed=10).emit(grid)
    lo = Laser(power_dbm=0.0, initial_phase_rad=0,
               linewidth_hz=linewidth_hz, seed=11).emit(grid)
    phase_factor = tx.samples/lo.samples
    measured = ideal*phase_factor + sigma*(rng.normal(size=n)+1j*rng.normal(size=n))
    return (SampledSymbols(measured, rate, grid.t, unit=unit), ideal, phase_factor)


def _evm(x, ideal):
    return np.linalg.norm(x[80:-80]-ideal[80:-80])/np.linalg.norm(ideal[80:-80])


@pytest.mark.parametrize('M,method', [(4, 'viterbi-viterbi'), (4,'blind-phase-search'),
                                    (16,'blind-phase-search'), (64,'blind-phase-search')])
def test_blind_phase_noise_recovery_from_two_real_lasers(M, method):
    sampled, ideal, phase_factor = _phase_noisy_samples(M=M)
    model = CarrierPhaseRecovery(method=method, M=M, window_symbols=41,
                                 n_test_phases=64)
    result = model.recover(sampled)
    assert isinstance(result, CarrierPhaseResult)
    assert result.method == method
    assert _evm(result.corrected.samples, ideal) < (0.075 if M == 64 else 0.05)
    assert _evm(result.corrected.samples, ideal) < _evm(sampled.samples, ideal) / 2
    assert result.corrected.symbol_rate == sampled.symbol_rate
    assert result.corrected.unit == sampled.unit
    np.testing.assert_array_equal(result.corrected.times_s, sampled.times_s)
    assert not result.phase_rad.flags.writeable
    assert not result.corrected.samples.flags.writeable


def test_exact_constant_phase_vv_and_bps():
    for M, method in [(4,'viterbi-viterbi'), (16,'blind-phase-search')]:
        sampled, ideal, _ = _phase_noisy_samples(M=M, linewidth_hz=0, sigma=0, n=512)
        rec = CarrierPhaseRecovery(method, M, 31, 64).recover(sampled)
        assert _evm(rec.corrected.samples, ideal) < 0.004
        assert abs(np.mean(rec.phase_rad[40:-40])-0.2) < 0.005


def test_vv_preserves_voltage_units_and_no_gain_normalization():
    r, ideal, _ = _phase_noisy_samples(M=4, n=512, linewidth_hz=0, sigma=0, unit='V')
    twice = SampledSymbols(12*r.samples,r.symbol_rate,r.times_s,'V')
    result = CarrierPhaseRecovery('viterbi-viterbi', 4, 21).recover(twice)
    assert result.corrected.unit == 'V'
    assert _evm(result.corrected.samples/12, ideal) < 1e-10


def test_bps_requires_known_amplitude_scaling():
    r, _, _ = _phase_noisy_samples(M=16, n=512, unit='A')
    with pytest.raises(ValueError, match='unit='):
        CarrierPhaseRecovery('blind-phase-search', 16).recover(r)


def test_unavoidable_quadrant_ambiguity():
    # In ideal square QAM, pi/2 rotations produce the same set of points.
    # Recovery can yield zero residual carrier *error* but a pi/2 data swap.
    rate = 32e9
    n = 512
    rng = np.random.default_rng(40)
    ideal = rng.choice([-1,1], n) + 1j*rng.choice([-1,1], n)
    phase = 0.2 + np.pi/2
    obs = SampledSymbols(ideal*np.exp(1j*phase), rate, np.arange(n)/rate, 'normalized')
    rec = CarrierPhaseRecovery('viterbi-viterbi', 4, 31).recover(obs)
    # The corrected result is one of the four exactly valid QPSK rotations.
    ratios = rec.corrected.samples / ideal
    assert np.max(np.abs(ratios-np.mean(ratios))) < 1e-12
    assert min(abs(np.mean(ratios)-1j**k) for k in range(4)) < 1e-12


def test_bps_negative_phase_and_short_window():
    r, ideal, _ = _phase_noisy_samples(16, phase0=-0.4, linewidth_hz=0,
                                        sigma=0.015, seed=15)
    rec = CarrierPhaseRecovery('blind-phase-search', 16, 19, 64).recover(r)
    assert _evm(rec.corrected.samples, ideal) < 0.045
    assert abs(np.mean(rec.phase_rad[50:-50])+0.4) < 0.01


@pytest.mark.parametrize('kwargs,exc', [
    ({'method':'wrong'},ValueError),
    ({'method':'viterbi-viterbi','M':16},ValueError),
    ({'method':'blind-phase-search','M':8},ValueError),
    ({'window_symbols':0},ValueError),
    ({'window_symbols':12},ValueError),
    ({'window_symbols':True},TypeError),
    ({'window_symbols':3.5},TypeError),
    ({'n_test_phases':7},ValueError),
    ({'n_test_phases':513},ValueError),
    ({'n_test_phases':True},TypeError),
    ({'n_test_phases':12.5},TypeError),
])
def test_bad_configurations(kwargs,exc):
    with pytest.raises(exc):
        CarrierPhaseRecovery(**kwargs)


def test_invalid_sample_types_short_blocks_zero_and_bad_time_grid():
    model = CarrierPhaseRecovery('viterbi-viterbi',4,41)
    with pytest.raises(TypeError):
        model.recover(np.zeros(512))
    s, _, _ = _phase_noisy_samples(n=512)
    with pytest.raises(ValueError, match='at least'):
        model.estimate(SampledSymbols(s.samples[:20],s.symbol_rate,s.times_s[:20]))
    with pytest.raises(ValueError, match='all-zero'):
        model.estimate(SampledSymbols(np.zeros(512), s.symbol_rate,s.times_s))
    shifted = s.times_s.copy()
    shifted[50] += 0.05/s.symbol_rate
    with pytest.raises(ValueError, match='uniformly'):
        model.estimate(SampledSymbols(s.samples,s.symbol_rate,shifted))
    wrong = np.arange(512)/(2*s.symbol_rate)
    with pytest.raises(ValueError, match='uniformly'):
        model.estimate(SampledSymbols(s.samples,s.symbol_rate,wrong))
