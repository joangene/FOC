"""Independent reference checks for attenuation-only spans and EDFA chains."""

import math

import numpy as np
import pytest

from foc import (
    AmplifiedLink, EDFA, FiberSpan, JonesOpticalSignal, Laser,
    OpticalNoise, OpticalSignal, SimulationGrid,
)

NU = 193.4e12


def _grid(N=4096):
    return SimulationGrid(fs=64e9, N=N, optical_reference_frequency_hz=NU)


def _make_link(n=5, length=80.0, alpha=0.2, nf=5.0):
    spans = [FiberSpan(length_km=length, attenuation_db_per_km=alpha) for _ in range(n)]
    amplifiers = [EDFA(gain_db=length*alpha, noise_figure_db=nf, seed=2026+i)
                  for i in range(n)]
    return AmplifiedLink(spans, amplifiers)


def test_loss_in_db_and_field_amplitude_single_polarization():
    grid = _grid()
    input_signal = Laser(power_dbm=0).emit(grid)
    span = FiberSpan(length_km=80, attenuation_db_per_km=0.2)
    assert span.loss_db == pytest.approx(16)
    assert span.power_transmission == pytest.approx(10**(-1.6))
    output = span.propagate(input_signal)
    assert output.noise is None
    np.testing.assert_allclose(output.signal.samples, input_signal.samples*10**(-16/20))
    assert output.signal.average_power == pytest.approx(input_signal.average_power*10**(-16/10))


def test_one_span_statistical_ase_uses_power_not_field_attenuation():
    grid = _grid()
    field = Laser(power_dbm=0).emit(grid)
    noise = OpticalNoise(2e-17, bandwidth_hz=5e12)
    span = FiberSpan(60, 0.25)
    out = span.propagate(field, noise=noise)
    assert out.noise.psd_per_pol_w_per_hz == pytest.approx(noise.psd_per_pol_w_per_hz * span.power_transmission)
    assert out.noise.total_power_w == pytest.approx(noise.total_power_w * span.power_transmission)
    assert out.noise.bandwidth_hz == noise.bandwidth_hz
    assert out.noise.center_offset_hz == noise.center_offset_hz
    # Linear loss leaves signal/noise ratio invariant before next EDFA.
    assert out.noise.osnr(out.signal.average_power) == pytest.approx(noise.osnr(field.average_power))


def test_jones_power_and_polarization_ratio_preserved():
    grid = _grid()
    x = OpticalSignal(np.ones(grid.N, dtype=complex) * np.sqrt(2e-3), grid)
    y = OpticalSignal(np.ones(grid.N, dtype=complex) * (1j*np.sqrt(1e-3)), grid)
    vector = JonesOpticalSignal.combine(x, y)
    span = FiberSpan(80, 0.2)
    output = span.propagate(vector)
    assert isinstance(output.signal, JonesOpticalSignal)
    assert output.signal.average_power == pytest.approx(3e-3*span.power_transmission)
    assert output.signal.x.average_power/output.signal.y.average_power == pytest.approx(2.0)
    np.testing.assert_allclose(output.signal.y.samples, y.samples*np.sqrt(span.power_transmission))


def test_flat_zero_attenuation_is_identity():
    grid = _grid()
    field = Laser(power_dbm=-5).emit(grid)
    span = FiberSpan(13, 0.0)
    out = span.propagate(field, noise=OpticalNoise(1e-17, 4e12))
    np.testing.assert_allclose(out.signal.samples, field.samples)
    assert out.noise.psd_per_pol_w_per_hz == 1e-17


def test_fiber_invalid_parameters_and_wrong_input():
    for kwargs in [dict(length_km=0), dict(length_km=-2), dict(length_km=float('nan')),
                   dict(length_km=20, attenuation_db_per_km=-0.01),
                   dict(length_km=20, attenuation_db_per_km=float('inf'))]:
        with pytest.raises((TypeError, ValueError)):
            FiberSpan(**kwargs)
    with pytest.raises(TypeError):
        FiberSpan(80).propagate(np.zeros(8))
    with pytest.raises(TypeError):
        FiberSpan(80).propagate(Laser().emit(_grid()), noise=1.0)


def test_ideal_gain_compensated_chain_output_power_is_constant():
    signal = Laser(power_dbm=0).emit(_grid())
    link = _make_link(n=12)
    result = link.run(signal)
    assert len(result.points) == 2*12+1
    assert result.total_length_km == pytest.approx(960)
    assert result.signal.average_power == pytest.approx(signal.average_power, rel=1e-13)
    assert all(pt.field_power_w == pytest.approx(signal.average_power, rel=1e-13)
               for pt in result.points if pt.location == 'edfa_output')
    assert all(pt.field_power_w == pytest.approx(signal.average_power * 10**(-16/10), rel=1e-13)
               for pt in result.points if pt.location == 'fiber_output')
    assert result.points[0].location == 'launch'
    assert result.points[-1].location == 'edfa_output'
    assert result.points[-1].distance_km == 960


def test_ase_in_n_identical_compensated_spans_and_osnr_degrades_10logn():
    grid = _grid()
    signal = Laser(power_dbm=0).emit(grid)
    stage = EDFA(gain_db=16, noise_figure_db=5)
    n_new = stage.ase_spectrum(grid).psd_per_pol_w_per_hz
    for count in (1, 2, 5, 10, 20):
        result = _make_link(n=count).run(signal)
        expected_psd = count * n_new
        assert result.noise.psd_per_pol_w_per_hz == pytest.approx(expected_psd, rel=1e-13)
        expected_osnr = signal.average_power/(2*expected_psd*12.5e9)
        assert result.noise.osnr(result.signal.average_power) == pytest.approx(expected_osnr, rel=1e-13)
        assert result.points[-1].osnr_db == pytest.approx(10*math.log10(expected_osnr))
    a = _make_link(n=1).run(signal)
    b = _make_link(n=10).run(signal)
    assert a.points[-1].osnr_db - b.points[-1].osnr_db == pytest.approx(10.0, abs=1e-12)


def test_osnr_is_unchanged_by_fiber_after_one_amplifier():
    signal = Laser(power_dbm=-5).emit(_grid())
    out = _make_link(n=2).run(signal)
    # Before the second EDFA, both signal and *existing* ASE are attenuated.
    before = out.points[-2]
    after1 = out.points[2]
    assert before.location == 'fiber_output'
    assert before.ase_psd_per_pol_w_per_hz == pytest.approx(after1.ase_psd_per_pol_w_per_hz*10**(-16/10))
    assert before.osnr_db == pytest.approx(after1.osnr_db, abs=1e-12)
    # New ASE at EDFA #2 decreases OSNR.
    assert out.points[-1].osnr_db < before.osnr_db


def test_unequal_spans_and_gains_obey_general_recurrence():
    signal = Laser(power_dbm=-10).emit(_grid())
    spans = [FiberSpan(40, 0.2), FiberSpan(80, 0.23), FiberSpan(105, 0.19)]
    amps = [EDFA(gain_db=10, noise_figure_db=4.5),
            EDFA(gain_db=18.4, noise_figure_db=5.2),
            EDFA(gain_db=19.95, noise_figure_db=6.0)]
    result = AmplifiedLink(spans, amps).run(signal)
    p_expected = signal.average_power
    n_expected = 0.0
    for span, amp in zip(spans, amps):
        p_expected *= span.power_transmission*amp.gain
        n_expected = n_expected*span.power_transmission*amp.gain + amp.ase_spectrum(signal.grid).psd_per_pol_w_per_hz
    assert result.signal.average_power == pytest.approx(p_expected)
    assert result.noise.psd_per_pol_w_per_hz == pytest.approx(n_expected)
    assert result.points[-1].osnr_db == pytest.approx(10*math.log10(p_expected/(2*n_expected*12.5e9)))


def test_statistical_noise_from_upstream_is_preserved_and_propagated():
    grid = _grid()
    signal = Laser(power_dbm=0).emit(grid)
    incoming = OpticalNoise(1.1e-17, bandwidth_hz=5e12)
    link = _make_link(n=4)
    result = link.run(signal, noise=incoming)
    expected = incoming.psd_per_pol_w_per_hz + 4*link.amplifiers[0].ase_spectrum(grid).psd_per_pol_w_per_hz
    assert result.noise.psd_per_pol_w_per_hz == pytest.approx(expected)
    assert result.points[0].osnr_db == pytest.approx(10*math.log10(incoming.osnr(signal.average_power)))


def test_statistical_noise_may_be_materialized_exactly_once_at_receiver():
    grid = _grid(N=2**16)
    field = Laser(power_dbm=0).emit(grid)
    result = _make_link(n=5).run(field)
    sampled = result.output.materialize(seed=222)
    expected_noise_power = result.noise.sampled_power_w(grid)
    generated = sampled.signal.samples - result.signal.samples
    assert np.mean(np.abs(generated)**2) == pytest.approx(expected_noise_power, rel=0.025)
    assert sampled.noise is None
    with pytest.raises(ValueError, match='no unrealized'):
        sampled.materialize(seed=222)


def test_monte_carlo_per_edfa_matches_statistical_ensemble_in_linear_chain():
    grid = _grid(N=2**16)
    zero = OpticalSignal(np.zeros(grid.N, complex), grid)
    link = _make_link(n=4)
    sampled = link.run(zero, mode='sampled')
    statistical = _make_link(n=4).run(zero, mode='statistical')
    assert sampled.output.mode == 'sampled'
    assert sampled.noise is None
    assert all(p.osnr_db is None for p in sampled.points)
    assert all(p.ase_psd_per_pol_w_per_hz is None for p in sampled.points)
    assert sampled.signal.average_power == pytest.approx(
        statistical.noise.sampled_power_w(grid), rel=0.025)


def test_monte_carlo_with_jones_contains_both_polizations():
    grid = _grid(N=2**16)
    zero = OpticalSignal(np.zeros(grid.N, complex), grid)
    link = _make_link(n=3)
    result = link.run(JonesOpticalSignal.from_single(zero), mode='sampled')
    expected = _make_link(n=3).run(zero).noise.sampled_power_w(grid)
    assert result.signal.x.average_power == pytest.approx(expected, rel=0.03)
    assert result.signal.y.average_power == pytest.approx(expected, rel=0.03)


def test_link_rejects_bad_shapes_and_ambiguous_mixed_noise():
    span = FiberSpan(80)
    amp = EDFA(gain_db=16, noise_figure_db=5)
    for bad in [([], []), ([span], []), ([], [amp]), ([span, span], [amp])]:
        with pytest.raises(ValueError):
            AmplifiedLink(*bad)
    with pytest.raises(TypeError):
        AmplifiedLink(['fiber'], [amp])
    with pytest.raises(TypeError):
        AmplifiedLink([span], ['amp'])
    link = AmplifiedLink([span], [amp])
    field = Laser().emit(_grid())
    with pytest.raises(ValueError, match='Sampled mode'):
        link.run(field, noise=OpticalNoise(1e-17, 5e12), mode='sampled')
    with pytest.raises(ValueError, match='mode'):
        link.run(field, mode='not_a_mode')
    with pytest.raises(TypeError):
        link.run(field, noise=1e-17)
    with pytest.raises(TypeError):
        link.run('signal')


def test_mismatched_ase_bands_fail_explicitly():
    signal = Laser(power_dbm=0).emit(_grid())
    span = FiberSpan(80)
    amp = EDFA(gain_db=16, noise_figure_db=5)
    with pytest.raises(ValueError, match='different band'):
        AmplifiedLink([span], [amp]).run(signal, noise=OpticalNoise(2e-17, 4e12))


def test_public_api_for_link():
    from foc.components import FiberSpan as ComponentFiber
    from foc.systems import AmplifiedLink as SystemLink
    import foc
    assert foc.FiberSpan is ComponentFiber
    assert foc.AmplifiedLink is SystemLink
