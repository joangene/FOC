"""System-level checks of physical shot/thermal noise and LPF noise bandwidth."""

import numpy as np
import pytest

from foc import (
    CoherentFrontend, CoherentReceiver, ElectricalLowPassFilter, Laser,
    OpticalSignal, ReceiverNoise, SimulationGrid, TIA,
)


Q_E = 1.602176634e-19


def optical(grid, power_w):
    return OpticalSignal(np.full(grid.N, np.sqrt(power_w), dtype=complex), grid)


def test_lo_only_shot_noise_and_electrical_filter_against_independent_theory():
    grid = SimulationGrid(fs=80e9, N=2**17)
    signal, lo = optical(grid, 0.0), optical(grid, 10e-3)
    responsivity, tia_gain = 0.8, 500.0
    noise = ReceiverNoise(seed=2011)
    stats = noise.statistics(signal, lo, responsivity=responsivity)

    # In each balanced branch, the two illuminated diodes contribute
    # I_plus + I_minus = responsivity * P_LO / 2.
    expected_shot_psd = 2 * Q_E * responsivity * 10e-3 / 2
    np.testing.assert_allclose(stats.shot_psd_a2_per_hz, expected_shot_psd)
    assert stats.thermal_psd_a2_per_hz == 0
    noise_i, noise_q = noise.generate(signal, lo, responsivity=responsivity)
    assert noise_i.unit == noise_q.unit == "A"
    assert np.abs(np.corrcoef(noise_i.samples, noise_q.samples)[0, 1]) < 0.02

    for cutoff_hz in (5e9, 10e9):
        filt = ElectricalLowPassFilter(cutoff_hz)
        # The actual receiver puts the TIA before the electrical LPF.
        measured = filt.filter(TIA(tia_gain).amplify(noise_i)).samples
        # Independent one-sided white PSD integration over FFT bins: DC
        # contributes half a bin; non-DC positive bins each contribute df.
        passed_positive_bins = int(np.count_nonzero(filt.frequency_response(grid))) - 1
        b_eq_hz = (passed_positive_bins + 0.5) * grid.df
        theoretical = (tia_gain**2) * expected_shot_psd * b_eq_hz
        np.testing.assert_allclose(
            stats.voltage_variance(transimpedance_ohm=tia_gain, lpf=filt),
            theoretical, rtol=2e-12
        )
        assert np.var(measured) == pytest.approx(theoretical, rel=0.055)


def test_thermal_and_shot_variances_add_without_using_tia_as_resistor():
    grid = SimulationGrid(fs=64e9, N=2**17)
    signal, lo = optical(grid, 0), optical(grid, 5e-3)
    density = 20e-12  # A/sqrt(Hz), input-referred for each balanced branch
    noise = ReceiverNoise(thermal_noise_density_a_per_sqrt_hz=density, seed=9)
    stats = noise.statistics(signal, lo, responsivity=0.9)
    assert stats.thermal_psd_a2_per_hz == pytest.approx(density**2)
    expected = (Q_E * 0.9 * 5e-3 + density**2) * (grid.fs / 2)
    np.testing.assert_allclose(stats.sample_variance_a2, expected)
    i, q = noise.generate(signal, lo, responsivity=0.9)
    assert np.var(i.samples) == pytest.approx(expected, rel=0.035)
    assert np.var(q.samples) == pytest.approx(expected, rel=0.035)


def test_receiver_optional_noise_preserves_default_and_explicit_off_state():
    grid = SimulationGrid(fs=128e9, N=8192)
    signal = optical(grid, 1e-6)
    lo = Laser(power_dbm=10).emit(grid)
    reference_gain = 1.0
    default = CoherentReceiver(16, 16e9, frontend=CoherentFrontend(0.8))
    disabled = CoherentReceiver(
        16, 16e9, frontend=CoherentFrontend(0.8),
        receiver_noise=ReceiverNoise(shot_noise=False, seed=7),
    )
    trace_old = default.receive(signal, lo, reference_gain=reference_gain, return_trace=True)
    trace_off = disabled.receive(signal, lo, reference_gain=reference_gain, return_trace=True)
    np.testing.assert_array_equal(trace_old.current_i.samples, trace_off.current_i.samples)
    np.testing.assert_array_equal(trace_old.adc_q.samples, trace_off.adc_q.samples)
    np.testing.assert_array_equal(trace_old.bits.bits, trace_off.bits.bits)

    noisy_a = CoherentReceiver(16, 16e9, receiver_noise=ReceiverNoise(seed=88))
    noisy_b = CoherentReceiver(16, 16e9, receiver_noise=ReceiverNoise(seed=88))
    first = noisy_a.receive(signal, lo, reference_gain=reference_gain, return_trace=True)
    second = noisy_b.receive(signal, lo, reference_gain=reference_gain, return_trace=True)
    np.testing.assert_array_equal(first.current_i.samples, second.current_i.samples)
    np.testing.assert_array_equal(first.current_q.samples, second.current_q.samples)
    assert np.any(first.current_i.samples != trace_old.current_i.samples)


def test_noise_rejects_invalid_physical_inputs():
    grid = SimulationGrid(fs=8e9, N=1024)
    s = optical(grid, 1e-3)
    lo = optical(grid, 10e-3)
    for invalid in (True, -1.0, np.nan):
        with pytest.raises((TypeError, ValueError)):
            ReceiverNoise(thermal_noise_density_a_per_sqrt_hz=invalid)
    with pytest.raises(ValueError, match="responsivity"):
        ReceiverNoise().statistics(s, lo, responsivity=0.0)
    with pytest.raises(ValueError, match="SimulationGrid"):
        ReceiverNoise().generate(s, optical(SimulationGrid(fs=8e9, N=2048), 1e-3),
                                 responsivity=1.0)
