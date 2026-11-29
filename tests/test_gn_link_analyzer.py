"""Physical and analytical cross-checks for GNLinkAnalyzer."""

import math

import numpy as np
import pytest

from foc import (EDFA, GNLinkAnalyzer, GNLinkResult, GNModel,
                 SimulationGrid, Laser, FiberSpan, AmplifiedLink)


NU = 193.4e12


def make_analyzer(n_spans=10, gamma=1.3, nf_db=5, gain_db=16.0):
    gn = GNModel(80, 0.2, -21.7, gamma, 32e9, 50e9, 11)
    edfa = EDFA(gain_db=gain_db, noise_figure_db=nf_db)
    return GNLinkAnalyzer(gn_model=gn, edfa=edfa, n_spans=n_spans,
                          optical_reference_frequency_hz=NU)


def test_edfa_ase_two_polarizations_matches_statistical_noise_object():
    analyzer = make_analyzer(n_spans=1)
    grid = SimulationGrid(fs=64e9, N=64, optical_reference_frequency_hz=NU)
    noise = analyzer.edfa.ase_spectrum(grid)
    expected = noise.power_in_band(32e9, polarizations=2)
    assert analyzer.ase_power_per_span_w == pytest.approx(expected, rel=1e-14)
    # Independent expression of finite-gain EDFA noise.
    h = 6.62607015e-34
    f = 10 ** (5 / 10)
    g = 10 ** (16 / 10)
    assert expected == pytest.approx(h * NU * (f*g - 1) * 32e9)


def test_ase_matches_amplified_link_statistical_propagation():
    analyzer = make_analyzer(n_spans=4)
    grid = SimulationGrid(fs=64e9, N=64, optical_reference_frequency_hz=NU)
    signal = Laser(power_dbm=0).emit(grid)
    link = AmplifiedLink(
        spans=[FiberSpan(80, 0.2) for _ in range(4)],
        amplifiers=[EDFA(gain_db=16, noise_figure_db=5) for _ in range(4)],
    )
    result = link.run(signal, mode="statistical")
    assert result.noise.power_in_band(32e9, polarizations=2) == pytest.approx(
        analyzer.ase_power_w, rel=1e-12)


def test_reference_optimum_and_ase_equals_twice_nli():
    a = make_analyzer()
    power = a.optimum_launch_power_w
    assert power == pytest.approx((a.ase_power_per_span_w / (
        2*a.gn_model.eta_per_span_w_inv2))**(1/3), rel=1e-13)
    assert a.ase_power_w == pytest.approx(2 * a.nli_power_w(power), rel=1e-13)
    assert a.optimum_snr_db == pytest.approx(a.snr_db(power))
    assert a.snr_db(power*0.5) < a.optimum_snr_db
    assert a.snr_db(power*2.0) < a.optimum_snr_db


def test_result_noise_budget_and_snr():
    a = make_analyzer()
    power = 0.001
    result = a.analyze(power)
    assert isinstance(result, GNLinkResult)
    assert result.launch_power_w == pytest.approx(power)
    assert result.ase_power_w == pytest.approx(a.ase_power_w)
    assert result.nli_power_w == pytest.approx(10 * 685.4151856820811 * power**3)
    assert result.total_noise_power_w == pytest.approx(result.ase_power_w+result.nli_power_w)
    assert result.snr_linear == pytest.approx(power / result.total_noise_power_w)
    assert result.snr_db == pytest.approx(10*math.log10(result.snr_linear))


def test_span_count_scales_ase_nli_and_inverse_snr_but_not_optimum_power():
    a = make_analyzer(n_spans=5)
    b = make_analyzer(n_spans=20)
    p = 1e-3
    assert b.ase_power_w == pytest.approx(4*a.ase_power_w)
    assert b.nli_power_w(p) == pytest.approx(4*a.nli_power_w(p))
    assert b.eta_link_w_inv2 == pytest.approx(4*a.eta_link_w_inv2)
    assert a.snr_linear(p) == pytest.approx(4*b.snr_linear(p))
    assert a.optimum_launch_power_w == pytest.approx(b.optimum_launch_power_w)
    assert a.optimum_snr_db-b.optimum_snr_db == pytest.approx(10*math.log10(4))


def test_snr_arrays_zero_power_and_monotonic_noise_figure():
    a = make_analyzer()
    powers = np.array([0, 0.2e-3, 0.8e-3, 1.6e-3])
    snr = a.snr_linear(powers)
    assert snr.shape == powers.shape
    assert snr[0] == 0
    assert a.snr_db(powers)[0] == -math.inf
    np.testing.assert_allclose(snr[1:], [a.snr_linear(p) for p in powers[1:]])
    higher_nf = make_analyzer(nf_db=7)
    assert higher_nf.ase_power_w > a.ase_power_w
    assert higher_nf.optimum_launch_power_w > a.optimum_launch_power_w
    assert higher_nf.optimum_snr_db < a.optimum_snr_db


def test_zero_nonlinearity_gives_unbounded_optimum_in_idealized_model():
    a = make_analyzer(gamma=0)
    assert a.eta_link_w_inv2 == 0
    assert a.nli_power_w(1e-3) == 0
    assert math.isinf(a.optimum_launch_power_w)
    assert math.isinf(a.optimum_snr_linear)
    assert math.isinf(a.optimum_snr_db)
    assert a.snr_linear(2e-3) == pytest.approx(2*a.snr_linear(1e-3))


def test_reject_mismatched_span_gain():
    with pytest.raises(ValueError, match="gain_db"):
        make_analyzer(gain_db=15)


@pytest.mark.parametrize("kwargs", [
    dict(gn_model=None), dict(edfa=None),
    dict(n_spans=0), dict(n_spans=-1), dict(n_spans=True),
    dict(n_spans=1.5), dict(optical_reference_frequency_hz=0),
    dict(optical_reference_frequency_hz=float("nan")),
    dict(optical_reference_frequency_hz=True),
])
def test_reject_invalid_constructor_kwargs(kwargs):
    a = make_analyzer()
    defaults = dict(gn_model=a.gn_model, edfa=a.edfa, n_spans=10,
                    optical_reference_frequency_hz=NU)
    defaults.update(kwargs)
    with pytest.raises((TypeError, ValueError)):
        GNLinkAnalyzer(**defaults)


@pytest.mark.parametrize("power", [-0.001, float("nan"), float("inf"),
                                    [1e-3,-1e-3]])
def test_reject_invalid_launch_power(power):
    with pytest.raises(ValueError):
        make_analyzer().snr_linear(power)


def test_analyze_rejects_vector():
    with pytest.raises(TypeError, match="scalar"):
        make_analyzer().analyze(np.array([1e-3, 2e-3]))


def test_public_api_exports():
    from foc.instruments import GNLinkAnalyzer as G, GNLinkResult as R
    from foc import GNLinkAnalyzer as T, GNLinkResult as U
    assert G is T
    assert R is U
