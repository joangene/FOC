"""Rectangular-reference and Bessel-4 frequency, timing, and unit contracts."""

import numpy as np
import pytest

from foc import ElectricalLowPassFilter, ElectricalSignal, SimulationGrid


@pytest.fixture
def grid():
    return SimulationGrid(fs=256e9, N=1024)


@pytest.mark.parametrize("bad", [0, -1, -1e9, np.nan, np.inf, -np.inf])
def test_invalid_cutoff_value(bad):
    with pytest.raises(ValueError):
        ElectricalLowPassFilter(bad)


@pytest.mark.parametrize("bad", [True, False, None, 1j, "30e9"])
def test_invalid_cutoff_type(bad):
    with pytest.raises(TypeError):
        ElectricalLowPassFilter(bad)


@pytest.mark.parametrize("bad", [128e9, 130e9])
def test_reject_cutoffs_above_or_at_nyquist(grid, bad):
    filt = ElectricalLowPassFilter(bad)
    with pytest.raises(ValueError, match="Nyquist"):
        filt.frequency_response(grid)
    with pytest.raises(ValueError, match="Nyquist"):
        filt.filter(ElectricalSignal(np.zeros(grid.N), grid, unit="V"))


def test_reject_invalid_grid_or_signal(grid):
    filt = ElectricalLowPassFilter(30e9)
    with pytest.raises(TypeError, match="SimulationGrid"):
        filt.frequency_response(grid.fs)
    with pytest.raises(TypeError, match="ElectricalSignal"):
        filt.filter(np.zeros(grid.N))
    for bad_unit in ("A", "normalized"):
        with pytest.raises(ValueError, match="unit='V'"):
            filt.filter(ElectricalSignal(np.zeros(grid.N), grid, unit=bad_unit))


def test_frequency_response_includes_cutoff_bin_and_excludes_next_bin(grid):
    cutoff = 30e9  # df = 250 MHz; the cutoff lies exactly on a bin.
    h = ElectricalLowPassFilter(cutoff).frequency_response(grid)
    f = np.fft.rfftfreq(grid.N) * grid.fs
    np.testing.assert_array_equal(h, (f <= cutoff).astype(float))
    assert h[f == cutoff].item() == 1.0
    assert h[f == cutoff + grid.df].item() == 0.0
    assert not h.flags.writeable


def test_pass_stop_phase_and_volts_no_gain_change(grid):
    t = grid.t
    low = 0.65 * np.cos(2 * np.pi * 10e9 * t + 0.45)
    high = 0.38 * np.cos(2 * np.pi * 75e9 * t - 1.2)
    original = ElectricalSignal(low + high + 0.12, grid, unit="V")
    filtered = ElectricalLowPassFilter(30e9).filter(original)
    assert filtered.unit == "V" and filtered.grid is grid
    assert not filtered.samples.flags.writeable
    np.testing.assert_allclose(filtered.samples, low + 0.12, rtol=0, atol=1e-13)
    np.testing.assert_allclose(original.samples, low + high + 0.12, rtol=0, atol=1e-15)


def test_linearity_and_independent_output(grid):
    a = np.sin(2*np.pi*12e9*grid.t)
    b = np.sin(2*np.pi*52e9*grid.t)
    filt = ElectricalLowPassFilter(20e9)
    to_signal = lambda x: ElectricalSignal(x, grid, unit="V")
    composite = filt.filter(to_signal(2*a - 3*b))
    separate = 2*filt.filter(to_signal(a)).samples - 3*filt.filter(to_signal(b)).samples
    np.testing.assert_allclose(composite.samples, separate, atol=1e-13)
    assert not np.shares_memory(composite.samples, a)


def test_cutoff_is_in_hz_and_not_in_fft_bin_index(grid):
    t = grid.t
    signal = ElectricalSignal(np.cos(2*np.pi*16e9*t) + np.cos(2*np.pi*48e9*t), grid, unit="V")
    filtered = ElectricalLowPassFilter(24e9).filter(signal)
    np.testing.assert_allclose(filtered.samples, np.cos(2*np.pi*16e9*t), atol=1e-13)


@pytest.mark.parametrize("bad", [None, True, 4, "gaussian", "bessel", "butterworth"])
def test_invalid_response_choice(bad):
    with pytest.raises((TypeError, ValueError), match="response"):
        ElectricalLowPassFilter(20e9, response=bad)


def test_default_and_explicit_rectangular_remain_identical(grid):
    default = ElectricalLowPassFilter(30e9)
    explicit = ElectricalLowPassFilter(30e9, response="rectangular")
    np.testing.assert_array_equal(default.frequency_response(grid),
                                  explicit.frequency_response(grid))
    assert default.dc_group_delay_s == explicit.dc_group_delay_s == 0
    assert default.response == "rectangular"


def test_bessel4_minus_three_db_cutoff_and_nonzero_group_delay(grid):
    cutoff = 30e9  # An FFT bin, because df = 0.25 GHz.
    filt = ElectricalLowPassFilter(cutoff, response="bessel4")
    h = filt.frequency_response(grid)
    f = np.fft.rfftfreq(grid.N) * grid.fs
    assert not h.flags.writeable
    assert h.dtype == complex
    assert h[0] == 1 + 0j
    assert h[-1].imag == 0  # Real-valued Nyquist FFT bin.
    assert abs(h[f == cutoff].item()) == pytest.approx(1 / np.sqrt(2), abs=1e-13)
    assert abs(h[1]) < 1 and abs(h[-2]) < abs(h[1])
    assert np.angle(h[f == cutoff]).item() < 0  # Physical phase lag.
    phase = np.unwrap(np.angle(h[:4]))
    estimated_tau = -(phase[2] - phase[0]) / (2 * np.pi * (f[2] - f[0]))
    assert estimated_tau == pytest.approx(filt.dc_group_delay_s, rel=2e-5)
    assert filt.dc_group_delay_s > 0


def test_bessel4_sinusoid_has_correct_amplitude_and_phase(grid):
    cutoff, tone_hz = 30e9, 10e9
    filt = ElectricalLowPassFilter(cutoff, response="bessel4")
    phase = 0.31
    voltage = np.cos(2*np.pi*tone_hz*grid.t + phase) + 0.15
    y = filt.filter(ElectricalSignal(voltage, grid, unit="V"))
    index = int(round(tone_hz / grid.df))
    h = filt.frequency_response(grid)[index]
    expected = 0.15 + abs(h) * np.cos(2*np.pi*tone_hz*grid.t + phase + np.angle(h))
    np.testing.assert_allclose(y.samples, expected, atol=2e-13)


def test_bessel4_step_has_much_less_ringing_than_rectangular():
    grid = SimulationGrid(fs=256e9, N=8192)
    square = np.zeros(grid.N)
    square[grid.N // 4:3*grid.N // 4] = 1
    vin = ElectricalSignal(square, grid, unit="V")
    ideal = ElectricalLowPassFilter(12e9).filter(vin).samples
    bessel = ElectricalLowPassFilter(12e9, response="bessel4").filter(vin).samples
    overshoot_ideal = max(ideal.max() - 1, -ideal.min())
    overshoot_bessel = max(bessel.max() - 1, -bessel.min())
    assert overshoot_ideal > 0.05
    assert overshoot_bessel < 0.02


def test_bessel4_variance_matches_filter_noise_equivalent_bandwidth():
    from foc import OpticalSignal, ReceiverNoise, TIA

    grid = SimulationGrid(fs=80e9, N=2**16)
    filt = ElectricalLowPassFilter(10e9, response="bessel4")
    s = OpticalSignal(np.zeros(grid.N, dtype=complex), grid)
    lo = OpticalSignal(np.full(grid.N, np.sqrt(10e-3), dtype=complex), grid)
    model = ReceiverNoise(thermal_noise_density_a_per_sqrt_hz=25e-12, seed=210)
    stats = model.statistics(s, lo, responsivity=0.8)
    z = model.generate(s, lo, responsivity=0.8)[0]
    transimpedance_ohm = 500
    h = filt.frequency_response(grid)
    filter_energy = (abs(h[0])**2 + abs(h[-1])**2
                     + 2*np.sum(abs(h[1:-1])**2)) / grid.N
    unfiltered_var = stats.sample_variance_a2[0]
    expected = (transimpedance_ohm**2) * unfiltered_var * filter_energy
    np.testing.assert_allclose(stats.voltage_variance(
        transimpedance_ohm=transimpedance_ohm, lpf=filt), expected, rtol=2e-12)
    filtered_noise = filt.filter(TIA(transimpedance_ohm).amplify(z)).samples
    assert np.var(filtered_noise) == pytest.approx(expected, rel=0.06)
