"""Analytic and Monte Carlo checks for the coherent receiver noise budget."""

import math

import numpy as np
import pytest

from foc import (
    EDFA, ElectricalLowPassFilter, Laser, NoiseBudgetAnalyzer, OpticalNoise,
    OpticalSignal, ReceiverNoise, SimulationGrid,
)
from foc.components.receiver_noise import ELECTRON_CHARGE_C


NU = 193.4e12


def cw(grid, power_w, phase=0.0):
    return OpticalSignal(np.full(grid.N, math.sqrt(power_w)*np.exp(1j*phase)), grid)


def make(grid, *, p_s=1e-6, p_lo=0.01, psd=2e-17, band=5e12, thermal=12e-12, cutoff=None):
    analyzer = NoiseBudgetAnalyzer(
        responsivity_a_per_w=0.8,
        receiver_noise=ReceiverNoise(thermal_noise_density_a_per_sqrt_hz=thermal),
        lpf=cutoff,
        transimpedance_ohm=500.0,
    )
    ase = OpticalNoise(psd, band) if psd is not None else None
    return analyzer, cw(grid, p_s), cw(grid, p_lo), ase


def test_closed_form_no_lpf_ase_broadband_contributions():
    grid = SimulationGrid(64e9, 1024, NU)
    an, sig, lo, ase = make(grid)
    budget = an.analyze(sig, lo, optical_noise=ase)
    b = grid.fs/2
    r, q, psd = 0.8, ELECTRON_CHARGE_C, ase.psd_per_pol_w_per_hz
    assert budget.thermal_variance_a2 == pytest.approx((12e-12)**2*b)
    assert budget.shot_lo_variance_a2 == pytest.approx(q*r*0.01*b)
    assert budget.shot_signal_variance_a2 == pytest.approx(q*r*1e-6*b)
    assert budget.shot_ase_variance_a2 == pytest.approx(q*r*(2*psd*5e12)*b)
    assert budget.lo_ase_variance_a2 == pytest.approx(0.5*r*r*0.01*psd*grid.fs)
    assert budget.optical_ase_power_w == pytest.approx(2*psd*5e12)
    assert budget.signal_current_power_a2 == pytest.approx(r*r*0.01*1e-6)
    assert budget.osnr_linear == pytest.approx(1e-6/(2*psd*12.5e9))
    assert budget.waveform_snr_linear == pytest.approx(
        budget.signal_current_power_a2/(2*budget.total_variance_a2)
    )
    assert sum(budget.source_fractions.values()) == pytest.approx(1.0)


def test_no_ase_has_infinite_osnr_not_infinite_electrical_snr():
    grid = SimulationGrid(64e9, 1024, NU)
    an, sig, lo, _ = make(grid)
    b = an.analyze(sig, lo)
    assert math.isinf(b.osnr_linear)
    assert math.isfinite(b.waveform_snr_linear)
    assert b.waveform_snr_linear > 0
    assert b.lo_ase_variance_a2 == 0
    assert b.optical_ase_power_w == 0


def test_osnr_fixed_as_lo_changes_and_snr_moves_from_thermal_to_plateau():
    grid = SimulationGrid(64e9, 2048, NU)
    an, sig, _, ase = make(grid, thermal=50e-12)
    b_low = an.analyze(sig, cw(grid, 1e-7), optical_noise=ase)
    b_high = an.analyze(sig, cw(grid, 1e-2), optical_noise=ase)
    b_higher = an.analyze(sig, cw(grid, 1e-1), optical_noise=ase)
    assert b_low.osnr_linear == b_high.osnr_linear == b_higher.osnr_linear
    assert b_high.waveform_snr_linear > b_low.waveform_snr_linear * 20
    assert b_higher.waveform_snr_linear / b_high.waveform_snr_linear < 1.05


def test_optical_ase_beyond_nyquist_changes_shot_not_lo_ase():
    grid = SimulationGrid(64e9, 4096, NU)
    an, sig, lo, _ = make(grid, thermal=0)
    narrow = OpticalNoise(2e-17, 120e9)
    broad = OpticalNoise(2e-17, 5e12)
    x = an.analyze(sig, lo, optical_noise=narrow)
    y = an.analyze(sig, lo, optical_noise=broad)
    assert y.lo_ase_variance_a2 == pytest.approx(x.lo_ase_variance_a2)
    assert y.shot_ase_variance_a2 / x.shot_ase_variance_a2 == pytest.approx(5e12/120e9)


@pytest.mark.parametrize("kind", ["rectangular", "bessel4"])
def test_electrical_filter_matches_bessel_rectangular_analytical_bandwidth(kind):
    grid = SimulationGrid(64e9, 2**13, NU)
    lpf = ElectricalLowPassFilter(9e9, response=kind)
    an, sig, lo, ase = make(grid, cutoff=lpf)
    b = an.analyze(sig, lo, optical_noise=ase)
    h = lpf.frequency_response(grid)
    imp = np.fft.irfft(h, n=grid.N)
    ebw = grid.fs / 2 * np.sum(imp**2)
    assert b.electrical_equivalent_bandwidth_hz == pytest.approx(ebw)
    assert b.shot_lo_variance_a2 == pytest.approx(ELECTRON_CHARGE_C*.8*.01*ebw)
    assert b.thermal_variance_a2 == pytest.approx((12e-12)**2*ebw)
    assert b.lo_ase_variance_a2 == pytest.approx(
        ase.coherent_current_variance(grid, lo_power_w=lo.average_power,
                                      responsivity_a_per_w=.8,
                                      electrical_response=h)
    )
    assert b.signal_current_power_a2 == pytest.approx(.8**2*.01*1e-6, rel=1e-11)


def test_time_varying_modulated_signal_shot_uses_mean_optical_power():
    grid = SimulationGrid(64e9, 4096, NU)
    watts = 1e-6 * (1 + .7 * np.cos(2*np.pi*4e9*grid.t))
    sig = OpticalSignal(np.sqrt(watts), grid)
    lo = cw(grid, 3e-3)
    an = NoiseBudgetAnalyzer(lpf=ElectricalLowPassFilter(7e9), responsivity_a_per_w=.8)
    b = an.analyze(sig, lo)
    assert b.shot_signal_variance_a2 == pytest.approx(
        ELECTRON_CHARGE_C*.8*sig.average_power*b.electrical_equivalent_bandwidth_hz
    )


def test_switchoff_shot_preserves_thermal_and_ase():
    grid = SimulationGrid(64e9, 2048, NU)
    an = NoiseBudgetAnalyzer(receiver_noise=ReceiverNoise(shot_noise=False, thermal_noise_density_a_per_sqrt_hz=20e-12))
    b = an.analyze(cw(grid, 1e-5), cw(grid, 1e-2), optical_noise=OpticalNoise(1e-17, 5e12))
    assert b.shot_variance_a2 == 0
    assert b.thermal_variance_a2 > 0
    assert b.lo_ase_variance_a2 > 0


def test_simulation_monte_carlo_total_iq_variance_matches_theory():
    grid = SimulationGrid(64e9, 2**17, NU)
    an, sig, lo, ase = make(grid, p_s=0, p_lo=4e-3, psd=2e-17,
                             thermal=25e-12, cutoff=ElectricalLowPassFilter(8e9, response="bessel4"))
    expected = an.analyze(sig, lo, optical_noise=ase)
    v_i, v_q = an.sample_voltages(sig, lo, optical_noise=ase, seed=2026)
    theoretical = expected.total_variance_a2 * 500**2
    assert np.var(v_i.samples) == pytest.approx(theoretical, rel=.055)
    assert np.var(v_q.samples) == pytest.approx(theoretical, rel=.055)
    assert abs(np.corrcoef(v_i.samples, v_q.samples)[0,1]) < .04


def test_sampled_monte_carlo_follows_total_broadband_shot_psd_without_aliasing():
    grid = SimulationGrid(64e9, 2**17, NU)
    broad_ase = OpticalNoise(3e-17, 5e12)
    an = NoiseBudgetAnalyzer(responsivity_a_per_w=.8)
    zero, lo = cw(grid, 0), cw(grid, 1e-3)
    prediction = an.analyze(zero, lo, optical_noise=broad_ase)
    v_i, v_q = an.sample_voltages(zero, lo, optical_noise=broad_ase, seed=24)
    assert np.var(v_i.samples) == pytest.approx(prediction.total_variance_a2, rel=.025)
    assert np.var(v_q.samples) == pytest.approx(prediction.total_variance_a2, rel=.025)


def test_edfa_statistical_output_integrates_without_materializing():
    grid = SimulationGrid(64e9, 8192, NU)
    signal = Laser(power_dbm=-43).emit(grid)
    amplified = EDFA(gain_db=18, noise_figure_db=5).amplify(signal)
    an = NoiseBudgetAnalyzer(responsivity_a_per_w=.81)
    b = an.analyze(amplified.signal, Laser(power_dbm=10).emit(grid), optical_noise=amplified.noise)
    assert b.optical_signal_power_w == pytest.approx(signal.average_power*10**1.8)
    assert b.optical_ase_power_w == pytest.approx(amplified.noise.total_power_w)
    assert b.osnr_linear == pytest.approx(amplified.noise.osnr(amplified.signal.average_power))


def test_reject_grid_mismatch_nonconstant_lo_and_invalid_inputs():
    g = SimulationGrid(64e9, 1024, NU)
    s, lo = cw(g, 1e-5), cw(g, 1e-2)
    an = NoiseBudgetAnalyzer()
    with pytest.raises(ValueError, match="SimulationGrid"):
        an.analyze(s, cw(SimulationGrid(64e9, 2048, NU), 1e-2))
    with pytest.raises(ValueError, match="constant complex LO"):
        an.analyze(s, Laser(power_dbm=5, frequency_offset_hz=1e9).emit(g), optical_noise=OpticalNoise(1e-17, 5e12))
    with pytest.raises(TypeError, match="OpticalNoise"):
        an.analyze(s, lo, optical_noise="not noise")
    with pytest.raises(ValueError, match="reference_bandwidth_hz"):
        an.analyze(s, lo, reference_bandwidth_hz=0)
    with pytest.raises(ValueError, match="seed"):
        an.sample_voltages(s, lo, seed=-5)
    with pytest.raises(ValueError, match="complete OSNR reference"):
        an.analyze(s, lo, optical_noise=OpticalNoise(1e-17, 1e9))


def test_independent_noise_budget_components_consistent_when_zero_sources():
    grid = SimulationGrid(64e9, 1024, NU)
    an = NoiseBudgetAnalyzer(receiver_noise=ReceiverNoise(shot_noise=False))
    b = an.analyze(cw(grid, 1e-6), cw(grid, 1e-2))
    assert b.total_variance_a2 == 0
    assert b.dominant_source == "none"
    assert all(v == 0 for v in b.source_fractions.values())
    assert math.isinf(b.waveform_snr_linear)


def test_filter_noise_statistics_do_not_depend_artificially_on_fs():
    measured = []
    for fs in (64e9, 128e9):
        grid = SimulationGrid(fs, 2**15, NU)
        edfa_out = EDFA(gain_db=14, noise_figure_db=5).amplify(Laser(power_dbm=-40).emit(grid))
        an = NoiseBudgetAnalyzer(
            responsivity_a_per_w=.8,
            receiver_noise=ReceiverNoise(thermal_noise_density_a_per_sqrt_hz=10e-12),
            lpf=ElectricalLowPassFilter(9e9, response="bessel4"),
        )
        b = an.analyze(edfa_out.signal, Laser(power_dbm=10).emit(grid), optical_noise=edfa_out.noise)
        measured.append(b)
    assert measured[0].total_variance_a2 == pytest.approx(measured[1].total_variance_a2, rel=.002)
    assert measured[0].lo_ase_variance_a2 == pytest.approx(measured[1].lo_ase_variance_a2, rel=.002)
    assert measured[0].waveform_snr_linear == pytest.approx(measured[1].waveform_snr_linear, rel=.002)


def test_regime_classification_groups_shot_components():
    # Together, the separate shot components dominate even if none is individually biggest.
    from foc import NoiseBudget
    b = NoiseBudget(
        thermal_variance_a2=3.0,
        shot_lo_variance_a2=2.0,
        shot_signal_variance_a2=2.0,
        shot_ase_variance_a2=2.0,
        lo_ase_variance_a2=4.0,
        signal_current_power_a2=1.0,
        optical_signal_power_w=1e-6,
        optical_ase_power_w=0.0,
        lo_power_w=0.01,
        osnr_linear=math.inf,
        electrical_equivalent_bandwidth_hz=10e9,
    )
    assert b.dominant_source == "shot"
    assert b.shot_variance_a2 == 6.0
    assert b.regime_fractions["shot"] == pytest.approx(6/13)
    assert sum(b.regime_fractions.values()) == pytest.approx(1)


def test_sample_voltages_seed_reproducibility():
    grid = SimulationGrid(64e9, 1024, NU)
    an, sig, lo, ase = make(grid)
    a = an.sample_voltages(sig, lo, optical_noise=ase, seed=131)
    b = an.sample_voltages(sig, lo, optical_noise=ase, seed=131)
    c = an.sample_voltages(sig, lo, optical_noise=ase, seed=132)
    np.testing.assert_array_equal(a[0].samples, b[0].samples)
    np.testing.assert_array_equal(a[1].samples, b[1].samples)
    assert np.any(a[0].samples != c[0].samples)
