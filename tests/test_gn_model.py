"""Independent checks of the analytical incoherent GN model (Poggiolini 2014)."""

import math

import numpy as np
import pytest

from foc.instruments.gn_model import GNModel


def reference_model(spacing=50e9, n_channels=11):
    return GNModel(
        length_km=80.0,
        attenuation_db_per_km=0.2,
        beta2_ps2_per_km=-21.7,
        gamma_per_w_km=1.3,
        symbol_rate_hz=32e9,
        channel_spacing_hz=spacing,
        n_channels=n_channels,
    )


def test_reference_50_ghz_eta_and_effective_lengths():
    model = reference_model()
    assert model.power_attenuation_per_km == pytest.approx(0.04605170185988092)
    assert model.effective_length_km == pytest.approx(21.16927488697646)
    assert model.asymptotic_effective_length_km == pytest.approx(21.71472409516259)
    assert model.eta_per_span_w_inv2 == pytest.approx(685.4151856820811, rel=1e-11)


def test_nyquist_special_case_matches_eq_36_independently():
    model = reference_model(spacing=32e9)
    beta2 = 21.7e-24
    rs = 32e9
    bw = 11 * rs
    alpha_power = 0.2 * math.log(10) / 10
    le = (1 - math.exp(-alpha_power * 80)) / alpha_power
    lea = 1 / alpha_power
    # Eq. (36) with G_WDM = P_ch/R_s, P_NLI = G_NLI(0)*R_s,
    # and P_ch=1 W, so eta_1 numerically equals P_NLI at 1 W.
    g_wdm = 1 / rs
    gnli_psd = ((8 / 27) * (1.3**2 * g_wdm**3 * le**2) / (math.pi * beta2 * lea)
                * math.asinh((math.pi**2 / 2) * beta2 * lea * bw**2))
    eta_eq36 = gnli_psd * rs
    assert eta_eq36 == pytest.approx(940.9796976141189, rel=1e-11)
    assert model.eta_per_span_w_inv2 == pytest.approx(eta_eq36, rel=1e-13)


def test_cubic_power_and_linear_span_accumulation():
    model = reference_model()
    p = 1e-3
    assert model.nli_power_w(2*p) == pytest.approx(8 * model.nli_power_w(p))
    assert model.nli_power_w(p, n_spans=10) == pytest.approx(
        10 * model.nli_power_w(p))
    assert model.nli_psd_per_span_w_per_hz(p) == pytest.approx(
        model.nli_power_w(p) / model.symbol_rate_hz)
    assert model.nli_power_w(0.0, n_spans=10) == 0.0


def test_array_power_sweep():
    model = reference_model()
    powers = np.array([0, 0.5e-3, 1e-3, 2e-3])
    np.testing.assert_allclose(model.nli_power_w(powers, n_spans=4),
                               4 * model.eta_per_span_w_inv2 * powers**3, rtol=1e-13)


def test_wdm_trends():
    assert reference_model(spacing=32e9).eta_per_span_w_inv2 > reference_model().eta_per_span_w_inv2
    assert reference_model(n_channels=21).eta_per_span_w_inv2 > reference_model().eta_per_span_w_inv2
    assert reference_model(n_channels=1).eta_per_span_w_inv2 < reference_model().eta_per_span_w_inv2


def test_beta2_sign_does_not_change_nli():
    positive = GNModel(80, 0.2, 21.7, 1.3, 32e9, 50e9, 11)
    negative = reference_model()
    assert positive.eta_per_span_w_inv2 == pytest.approx(negative.eta_per_span_w_inv2)


def test_zero_gamma_gives_zero_nli():
    model = GNModel(80, 0.2, -21.7, 0, 32e9, 50e9, 11)
    assert model.eta_per_span_w_inv2 == 0.0
    assert model.nli_power_w(1e-3, n_spans=10) == 0.0


@pytest.mark.parametrize("changes", [
    dict(length_km=0), dict(length_km=-1),
    dict(attenuation_db_per_km=0), dict(attenuation_db_per_km=-0.1),
    dict(beta2_ps2_per_km=0), dict(gamma_per_w_km=-1),
    dict(symbol_rate_hz=0), dict(channel_spacing_hz=0),
    dict(channel_spacing_hz=30e9), dict(n_channels=0), dict(n_channels=4),
    dict(length_km=float('nan')), dict(beta2_ps2_per_km=float('inf')),
])
def test_reject_invalid_parameters(changes):
    defaults = dict(length_km=80, attenuation_db_per_km=0.2,
                    beta2_ps2_per_km=-21.7, gamma_per_w_km=1.3,
                    symbol_rate_hz=32e9, channel_spacing_hz=50e9,
                    n_channels=11)
    defaults.update(changes)
    with pytest.raises((ValueError, TypeError)):
        GNModel(**defaults)


@pytest.mark.parametrize("power", [-1e-3, float('nan'), float('inf'), [1e-3, -2e-3]])
def test_reject_invalid_power(power):
    with pytest.raises(ValueError):
        reference_model().nli_power_w(power)


@pytest.mark.parametrize("n_spans", [0, -1, 1.5, True])
def test_reject_invalid_n_spans(n_spans):
    with pytest.raises((ValueError, TypeError)):
        reference_model().nli_power_w(1e-3, n_spans=n_spans)
