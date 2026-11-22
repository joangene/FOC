"""EDFA physical gain, ASE PSD, polarization, sampling and coherent detection."""

import math

import numpy as np
import pytest

from foc import (
    CoherentFrontend, EDFA, EDFAOutput, ElectricalLowPassFilter, JonesOpticalSignal,
    Laser, OpticalNoise, OpticalSignal, SimulationGrid,
)
from foc.components.edfa import PLANCK_CONSTANT_J_S


NU = 193.4e12


def test_finite_gain_nf_and_ase_psd():
    grid = SimulationGrid(fs=64e9, N=1024, optical_reference_frequency_hz=NU)
    gain = 100.0
    n_sp = 1.35
    factor = (1 + 2*n_sp*(gain-1))/gain
    edfa = EDFA(gain_db=20, noise_figure_db=10*np.log10(factor))
    assert edfa.spontaneous_emission_factor == pytest.approx(n_sp)
    psd = n_sp * PLANCK_CONSTANT_J_S * NU * (gain-1)
    assert edfa.ase_spectrum(grid).psd_per_pol_w_per_hz == pytest.approx(psd)
    assert edfa.noise_factor == pytest.approx(factor)
    assert edfa.ase_spectrum(grid).total_power_w == pytest.approx(2*psd*5e12)


def test_ideal_noise_factor_is_not_exactly_three_db_at_finite_gain():
    gain = 10.0
    noise_figure_db = 10*np.log10(2-1/gain)
    edfa = EDFA(gain_db=10, noise_figure_db=noise_figure_db)
    assert edfa.spontaneous_emission_factor == pytest.approx(1.0)
    with pytest.raises(ValueError, match="below the ideal"):
        EDFA(gain_db=10, noise_figure_db=2.0)


def test_statistical_gain_preserves_sp_deterministic_field():
    grid = SimulationGrid(64e9, 2048, NU)
    signal = Laser(power_dbm=-20).emit(grid)
    edfa = EDFA(gain_db=17, noise_figure_db=5)
    out = edfa.amplify(signal)
    assert isinstance(out, EDFAOutput)
    assert out.mode == "statistical"
    assert isinstance(out.signal, OpticalSignal)
    assert out.noise is not None
    np.testing.assert_allclose(out.signal.samples, signal.samples*np.sqrt(edfa.gain), rtol=1e-14)
    assert out.signal.average_power == pytest.approx(signal.average_power*edfa.gain)
    assert out.noise.psd_per_pol_w_per_hz == edfa.ase_spectrum(grid).psd_per_pol_w_per_hz


def test_jones_statistical_and_sampled_amp_and_independent_x_y():
    grid = SimulationGrid(64e9, 32768, NU)
    signal = JonesOpticalSignal.from_single(Laser(power_dbm=-35).emit(grid))
    edfa = EDFA(gain_db=15, noise_figure_db=5, seed=17)
    out = edfa.amplify(signal)
    assert isinstance(out.signal, JonesOpticalSignal)
    assert out.signal.y.average_power == 0.0
    assert out.signal.average_power == pytest.approx(edfa.gain*signal.average_power)
    assert out.noise.total_power_w == pytest.approx(2*out.noise.psd_per_pol_w_per_hz*5e12)
    sampled = edfa.amplify(signal, mode="sampled")
    assert sampled.noise is None
    assert isinstance(sampled.signal, JonesOpticalSignal)
    expected = edfa.ase_spectrum(grid).sampled_power_w(grid)
    assert sampled.signal.y.average_power == pytest.approx(expected, rel=0.025)
    x_noise = sampled.signal.x.samples - out.signal.x.samples
    assert np.mean(np.abs(x_noise)**2) == pytest.approx(expected, rel=0.025)
    cross = np.vdot(x_noise, sampled.signal.y.samples) / grid.N
    assert abs(cross) < 0.04 * expected


def test_sampled_ase_is_seed_reproducible_and_advances():
    grid = SimulationGrid(64e9, 2048, NU)
    signal = Laser(power_dbm=-40).emit(grid)
    a = EDFA(gain_db=15, noise_figure_db=5, seed=2026)
    b = EDFA(gain_db=15, noise_figure_db=5, seed=2026)
    a1 = a.amplify(signal, mode="sampled").signal.samples
    b1 = b.amplify(signal, mode="sampled").signal.samples
    np.testing.assert_array_equal(a1, b1)
    a2 = a.amplify(signal, mode="sampled").signal.samples
    assert np.any(a2 != a1)
    np.testing.assert_array_equal(a2, b.amplify(signal, mode="sampled").signal.samples)


def test_band_limited_sampling_does_not_alias_broadband_ase():
    grid = SimulationGrid(64e9, 32768, NU)
    noise = OpticalNoise(2e-17, bandwidth_hz=20e9)
    field = noise.sample(grid, seed=1)
    expected = noise.sampled_power_w(grid)
    assert expected == pytest.approx(noise.psd_per_pol_w_per_hz*20e9, rel=2e-4)
    assert field.average_power == pytest.approx(expected, rel=0.03)
    spectrum = np.fft.fft(field.samples)
    mask = noise._frequency_mask(grid)
    assert np.all(spectrum[~mask] == pytest.approx(0.0, abs=1e-12))
    assert np.sum(mask) < grid.N
    wide = OpticalNoise(2e-17, bandwidth_hz=5e12)
    # Full optical ASE is much wider than the finite sampled Nyquist band.
    assert wide.total_power_w == pytest.approx(2*2e-17*5e12)
    assert wide.sampled_power_w(grid, polarizations=2) == pytest.approx(2*2e-17*grid.fs)


def test_flat_ase_optical_band_power_and_osnr_conventions():
    noise = OpticalNoise(1e-18, bandwidth_hz=4e12)
    assert noise.power_in_band(12.5e9) == pytest.approx(2*1e-18*12.5e9)
    assert noise.power_in_band(12.5e9, polarizations=1) == pytest.approx(1e-18*12.5e9)
    assert noise.osnr(1e-3) == pytest.approx(1e-3/(2*1e-18*12.5e9))
    assert noise.power_in_band(10e9, center_offset_hz=1e13) == 0
    assert noise.with_power_gain(1e-2).psd_per_pol_w_per_hz == pytest.approx(1e-20)
    with pytest.raises(ValueError, match="complete"):
        OpticalNoise(1e-18, bandwidth_hz=1e9).osnr(1e-3)


def test_two_edfas_accumulate_noise_and_optical_power_correctly():
    grid = SimulationGrid(64e9, 4096, NU)
    signal = Laser(power_dbm=-20).emit(grid)
    first = EDFA(gain_db=15, noise_figure_db=5)
    second = EDFA(gain_db=11, noise_figure_db=5)
    a = first.amplify(signal)
    b = second.amplify(a.signal, noise=a.noise)
    n_expected = (first.ase_spectrum(grid).psd_per_pol_w_per_hz * second.gain
                  + second.ase_spectrum(grid).psd_per_pol_w_per_hz)
    assert b.noise.psd_per_pol_w_per_hz == pytest.approx(n_expected)
    assert b.signal.average_power == pytest.approx(signal.average_power*first.gain*second.gain)
    assert b.noise.osnr(b.signal.average_power) == pytest.approx(
        b.signal.average_power/(2*n_expected*12.5e9))


def test_sampled_cascade_corresponds_to_statistical_cascade():
    grid = SimulationGrid(64e9, 2**16, NU)
    zero = OpticalSignal(np.zeros(grid.N, complex), grid)
    a = EDFA(gain_db=15, noise_figure_db=5, seed=300)
    b = EDFA(gain_db=12, noise_figure_db=6, seed=301)
    sampled_a = a.amplify(zero, mode="sampled")
    sampled_b = b.amplify(sampled_a.signal, mode="sampled")
    expected = a.ase_spectrum(grid).sampled_power_w(grid)*b.gain + b.ase_spectrum(grid).sampled_power_w(grid)
    assert sampled_b.signal.average_power == pytest.approx(expected, rel=0.025)
    stat_a = a.amplify(zero)
    stat_b = b.amplify(stat_a.signal, noise=stat_a.noise)
    assert stat_b.noise.sampled_power_w(grid) == pytest.approx(expected)
    assert sampled_b.noise is None


def test_materialize_input_statistical_ase_once_then_amplify():
    grid = SimulationGrid(64e9, 32768, NU)
    zero = OpticalSignal(np.zeros(grid.N, complex), grid)
    input_noise = OpticalNoise(1.2e-17, bandwidth_hz=5e12)
    amp = EDFA(gain_db=10, noise_figure_db=5, seed=9)
    out = amp.amplify(zero, noise=input_noise, mode="sampled")
    expected = (input_noise.psd_per_pol_w_per_hz * amp.gain
                + amp.ase_spectrum(grid).psd_per_pol_w_per_hz) * grid.fs
    assert out.signal.average_power == pytest.approx(expected, rel=0.025)
    assert out.noise is None


def test_lo_ase_variance_matches_frontend_monte_carlo_without_filter():
    grid = SimulationGrid(64e9, 2**16, NU)
    noise = OpticalNoise(1.9e-17, bandwidth_hz=5e12)
    lo = Laser(power_dbm=10).emit(grid)
    r = 0.83
    sampled = noise.sample(grid, seed=333)
    measured_i, measured_q = CoherentFrontend(responsivity=r).detect(sampled, lo)
    theory = noise.coherent_current_variance(grid, lo_power_w=lo.average_power,
                                            responsivity_a_per_w=r)
    assert np.var(measured_i.samples) == pytest.approx(theory, rel=0.02)
    assert np.var(measured_q.samples) == pytest.approx(theory, rel=0.02)
    assert theory == pytest.approx(0.5*r*r*lo.average_power*noise.psd_per_pol_w_per_hz*grid.fs)


@pytest.mark.parametrize("kind", ["rectangular", "bessel4"])
def test_lo_ase_variance_with_electrical_lpf_matches_monte_carlo(kind):
    grid = SimulationGrid(64e9, 2**16, NU)
    noise = OpticalNoise(2e-17, bandwidth_hz=5e12)
    lo = Laser(power_dbm=10).emit(grid)
    sampled = noise.sample(grid, seed=100)
    i, q = CoherentFrontend(responsivity=0.8).detect(sampled, lo)
    lpf = ElectricalLowPassFilter(9e9, response=kind)
    from foc import ElectricalSignal
    # Filter only accepts volts. TIA gain of 1 ohm is equivalent numerically.
    hi = lpf.filter(ElectricalSignal(i.samples, grid, unit="V"))
    hq = lpf.filter(ElectricalSignal(q.samples, grid, unit="V"))
    positive = lpf.frequency_response(grid)
    theory = noise.coherent_current_variance(
        grid, lo_power_w=lo.average_power, responsivity_a_per_w=0.8,
        electrical_response=positive,  # Native FOC ElectricalLowPassFilter rFFT format
    )
    assert np.var(hi.samples) == pytest.approx(theory, rel=0.035)
    assert np.var(hq.samples) == pytest.approx(theory, rel=0.035)
    assert theory < noise.coherent_current_variance(grid, lo_power_w=lo.average_power,
                                                   responsivity_a_per_w=0.8)


def test_complex_gaussian_circularity_and_quadrature_independence():
    grid = SimulationGrid(64e9, 2**16, NU)
    noise = OpticalNoise(1.5e-17, 5e12)
    samples = noise.sample(grid, seed=7).samples
    assert np.var(samples.real) == pytest.approx(np.var(samples.imag), rel=0.04)
    assert abs(np.mean((samples-np.mean(samples))**2)) / np.var(samples) < 0.02
    assert abs(np.corrcoef(samples.real, samples.imag)[0, 1]) < 0.02


def test_error_paths_validate_band_and_absolute_frequency():
    grid = SimulationGrid(64e9, 1024)
    edfa = EDFA(gain_db=15, noise_figure_db=5)
    with pytest.raises(ValueError, match="optical_reference_frequency_hz"):
        edfa.amplify(Laser().emit(grid))
    for kwargs in [{"gain_db":0, "noise_figure_db":5},
                   {"gain_db":-2,"noise_figure_db":5},
                   {"gain_db":10,"noise_figure_db":-2},
                   {"gain_db":20,"noise_figure_db":5,"ase_bandwidth_hz":0},
                   {"gain_db":20,"noise_figure_db":5,"seed":-4}]:
        with pytest.raises((TypeError, ValueError)):
            EDFA(**kwargs)
    noise = OpticalNoise(1e-17, 5e12)
    with pytest.raises(ValueError, match="bands must match"):
        noise + OpticalNoise(1e-17, 4e12)
    with pytest.raises(ValueError, match="different band"):
        edfa.amplify(Laser().emit(SimulationGrid(64e9,1024,NU)), noise=OpticalNoise(1e-17, 4e12))
    with pytest.raises(ValueError, match="mode"):
        edfa.amplify(Laser().emit(SimulationGrid(64e9,1024,NU)), mode="unknown")
    with pytest.raises(ValueError, match="sampled mode"):
        EDFAOutput(Laser().emit(SimulationGrid(64e9,1024,NU)), noise, "sampled")


def test_edfa_new_public_imports():
    import foc
    from foc.components import EDFA as DirectEDFA, EDFAOutput as DirectOutput
    from foc.core import OpticalNoise as DirectNoise
    assert foc.EDFA is DirectEDFA
    assert foc.EDFAOutput is DirectOutput
    assert foc.OpticalNoise is DirectNoise


def test_materialize_once_and_equivalence_to_direct_sampled_ensemble():
    grid = SimulationGrid(64e9, 2**16, NU)
    zero = OpticalSignal(np.zeros(grid.N, complex), grid)
    edfa = EDFA(gain_db=20, noise_figure_db=5, seed=33)
    statistical = edfa.amplify(zero)
    converted = statistical.materialize(seed=11)
    assert converted.mode == "sampled"
    assert converted.noise is None
    assert converted.signal.average_power == pytest.approx(
        statistical.noise.sampled_power_w(grid), rel=0.025)
    with pytest.raises(ValueError, match="no unrealized"):
        converted.materialize(seed=11)
    np.testing.assert_array_equal(converted.signal.samples,
        statistical.materialize(seed=11).signal.samples)


def test_statistical_jones_materialization_injects_both_polarizations():
    grid = SimulationGrid(64e9, 32768, NU)
    zero = OpticalSignal(np.zeros(grid.N, complex), grid)
    jones = JonesOpticalSignal.from_single(zero)
    edfa = EDFA(gain_db=17, noise_figure_db=5)
    statistical = edfa.amplify(jones)
    sampled = statistical.materialize(seed=9)
    assert isinstance(sampled.signal, JonesOpticalSignal)
    p = statistical.noise.sampled_power_w(grid)
    assert sampled.signal.x.average_power == pytest.approx(p, rel=0.025)
    assert sampled.signal.y.average_power == pytest.approx(p, rel=0.025)


def test_edfa_full_coherent_qpsk_ber_monte_carlo_matches_semianalytical():
    """No pulse shaping/ADC: exact ideal one-sample-per-symbol AWGN benchmark."""
    from foc import BERAnalyzer, BitSignal, QAMMapper, SampledSymbols
    grid = SimulationGrid(64e9, 2**16, NU)
    edfa = EDFA(gain_db=20, noise_figure_db=5, seed=2)
    noise_psd = edfa.ase_spectrum(grid).psd_per_pol_w_per_hz
    target_var_normalized = 0.25
    amplitude = math.sqrt(noise_psd * grid.fs / (2 * target_var_normalized))
    bits = BitSignal(np.random.default_rng(7).integers(0, 2, 2*grid.N), 2*grid.fs)
    symbols = QAMMapper(4, grid.fs).map(bits)
    signal = OpticalSignal(symbols.symbols * amplitude / math.sqrt(edfa.gain), grid)
    amplified_stat = edfa.amplify(signal)
    amplified_mc = amplified_stat.materialize(seed=2)
    lo = Laser(power_dbm=10).emit(grid)
    frontend = CoherentFrontend(responsivity=0.9)
    i, q = frontend.detect(amplified_mc.signal, lo)
    gain_norm = 0.9 * math.sqrt(lo.average_power) * amplitude
    received = SampledSymbols((i.samples + 1j*q.samples)/gain_norm,
                              grid.fs, grid.t, unit="normalized")
    reference = SampledSymbols(symbols.symbols, grid.fs, grid.t, unit="normalized")
    analyzer = BERAnalyzer(M=4, symbol_rate=grid.fs)
    variance_current = amplified_stat.noise.coherent_current_variance(
        grid, lo_power_w=lo.average_power, responsivity_a_per_w=0.9)
    var_normalized = variance_current/gain_norm**2
    assert var_normalized == pytest.approx(target_var_normalized)
    semi = analyzer.semi_analytical(noiseless=reference, transmitted_bits=bits,
                                    variance_i=var_normalized, variance_q=var_normalized)
    mc = analyzer.monte_carlo(received=received, transmitted_bits=bits)
    assert semi.ber == pytest.approx(0.022750131948, rel=1e-5)
    assert mc.ber == pytest.approx(semi.ber, abs=0.0018)


def test_ase_physical_psd_and_osnr_do_not_depend_on_numerical_sampling_rate():
    amp = EDFA(gain_db=20, noise_figure_db=5)
    grid64 = SimulationGrid(64e9, 2048, NU)
    grid128 = SimulationGrid(128e9, 2048, NU)
    a = amp.ase_spectrum(grid64)
    b = amp.ase_spectrum(grid128)
    assert a.psd_per_pol_w_per_hz == pytest.approx(b.psd_per_pol_w_per_hz)
    assert a.total_power_w == pytest.approx(b.total_power_w)
    assert a.osnr(1e-3) == pytest.approx(b.osnr(1e-3))
    assert b.sampled_power_w(grid128) == pytest.approx(2*a.sampled_power_w(grid64))
