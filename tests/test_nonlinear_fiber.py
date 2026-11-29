"""Independent scalar NLSE tests based on OFT Week-3 SSFM reference (2026-10-19)."""

import math

import numpy as np
import pytest

from foc import NonlinearFiber, OpticalSignal, SimulationGrid


GRID = SimulationGrid(fs=2e12, N=2**13)
T_PS = (np.arange(GRID.N) - GRID.N//2) * (1e12 / GRID.fs)


def pulse(*, n_channels=1, peak_w=0.05, width_ps=20.0):
    env = math.sqrt(peak_w) * np.exp(-0.5 * (T_PS / width_ps)**2)
    offsets = np.arange(-(n_channels//2), n_channels//2 + 1)
    return OpticalSignal(env * sum(np.exp(1j*2*np.pi*o*50e9*(T_PS*1e-12)) for o in offsets), GRID)


def error(actual, reference):
    return np.linalg.norm(actual - reference) / np.linalg.norm(reference)


def test_linear_limit_matches_exact_cd_and_attenuation_with_beta3():
    field = pulse(n_channels=3)
    model = NonlinearFiber(length_km=20, attenuation_db_per_km=0.2,
                           beta2_ps2_per_km=-21.7, beta3_ps3_per_km=0.1,
                           gamma_per_w_km=0, step_km=0.1)
    actual = model.propagate(field)
    omega = field.grid.omega
    alpha = 0.2*math.log(10)/10
    transfer = np.exp(20 * (-alpha/2 - 1j*(-21.7e-24)*omega**2/2
                            -1j*(0.1e-36)*omega**3/6))
    expected = np.fft.ifft(np.fft.fft(field.samples) * transfer)
    assert error(actual.samples, expected) < 1e-13
    assert actual.grid is field.grid
    assert model.n_steps == 200
    assert model.actual_step_km == pytest.approx(0.1)


def test_pure_kerr_exact_phase_without_loss_or_dispersion():
    field = pulse()
    model = NonlinearFiber(20, 0, 0, 0, 1.3, 3.0)
    actual = model.propagate(field)
    expected = field.samples*np.exp(-1j*1.3*20*np.abs(field.samples)**2)
    assert error(actual.samples, expected) < 2e-13
    assert model.n_steps == 7
    assert model.actual_step_km == pytest.approx(20/7)


def test_kerr_with_attenuation_uses_power_loss_not_field_loss():
    field = pulse()
    model = NonlinearFiber(20, 0.2, 0, 0, 1.3, .05)
    alpha = .2*math.log(10)/10
    leff = -math.expm1(-alpha*20)/alpha
    expected = field.samples * np.exp(-alpha*20/2) * np.exp(
        -1j*1.3*np.abs(field.samples)**2*leff)
    actual = model.propagate(field)
    assert error(actual.samples, expected) < 3e-7


def test_kerr_with_loss_converges_second_order():
    field = pulse()
    alpha = .2*math.log(10)/10
    leff = -math.expm1(-alpha*20)/alpha
    expected = field.samples*np.exp(-alpha*20/2)*np.exp(-1j*1.3*np.abs(field.samples)**2*leff)
    errors = []
    for h in (.2, .1, .05):
        out = NonlinearFiber(20, .2, 0, 0, 1.3, h).propagate(field)
        errors.append(error(out.samples, expected))
    assert 3.95 < errors[0]/errors[1] < 4.05
    assert 3.95 < errors[1]/errors[2] < 4.05


def test_energy_balance_for_dispersive_lossy_wdm_and_input_immutability():
    field = pulse(n_channels=3)
    original = field.samples.copy()
    model = NonlinearFiber(20, .2, -21.7, 0, 1.3, 0.05)
    actual = model.propagate(field)
    energy_ratio = np.vdot(actual.samples,actual.samples).real / np.vdot(original,original).real
    assert energy_ratio == pytest.approx(10**(-4/10), rel=1e-11)
    np.testing.assert_array_equal(field.samples, original)
    assert actual is not field


def test_nonlinear_wdm_strang_second_order_convergence():
    field = pulse(n_channels=3)
    y1 = NonlinearFiber(20, .2, -21.7, 0, 1.3, .1).propagate(field).samples
    y2 = NonlinearFiber(20, .2, -21.7, 0, 1.3, .05).propagate(field).samples
    y3 = NonlinearFiber(20, .2, -21.7, 0, 1.3, .025).propagate(field).samples
    r = error(y1,y2)/error(y2,y3)
    assert 3.7 < r < 4.3


def test_two_carrier_fwm_idler_generation():
    grid = SimulationGrid(fs=256e9,N=2**13)
    fields = np.sqrt(0.025)*(np.ones(grid.N,dtype=complex)+np.exp(1j*2*np.pi*25e9*grid.t))
    inp = OpticalSignal(fields,grid)
    out = NonlinearFiber(1, 0, 0, 0, 1.3, .5).propagate(inp)
    spectrum = np.abs(np.fft.fft(out.samples))
    freqs = np.fft.fftfreq(grid.N, 1/grid.fs)
    idx = lambda f: np.argmin(abs(freqs-f))
    assert spectrum[idx(-25e9)] > 1e-4*spectrum[idx(0)]
    assert spectrum[idx(50e9)] > 1e-4*spectrum[idx(25e9)]
    # With no Kerr, idlers are absent except for numerical roundoff.
    linear = NonlinearFiber(1, 0, 0, 0, 0, .5).propagate(inp)
    spectrum0 = np.abs(np.fft.fft(linear.samples))
    assert spectrum0[idx(-25e9)] < 1e-11*spectrum0[idx(0)]


def test_gamma_zero_exact_linear_case_independent_of_step():
    field=pulse()
    a=NonlinearFiber(20, 0.2, -21.7, 0.1, 0, step_km=20).propagate(field)
    b=NonlinearFiber(20, 0.2, -21.7, 0.1, 0, step_km=0.01).propagate(field)
    np.testing.assert_array_equal(a.samples,b.samples)


def test_invalid_input_type_and_jones_not_supported():
    from foc import JonesOpticalSignal
    model=NonlinearFiber(1)
    with pytest.raises(TypeError, match='OpticalSignal'):
        model.propagate(np.ones(10))
    with pytest.raises(TypeError, match='OpticalSignal'):
        model.propagate(JonesOpticalSignal.from_single(pulse()))


@pytest.mark.parametrize('kwargs',[
    dict(length_km=0), dict(length_km=-1), dict(step_km=0),
    dict(step_km=-1), dict(attenuation_db_per_km=-0.1),
    dict(gamma_per_w_km=-1), dict(gamma_per_w_km=float('nan')),
    dict(beta2_ps2_per_km=float('inf')),
    dict(beta3_ps3_per_km=float('nan')), dict(length_km=True),
    dict(step_km='50m'),
])
def test_invalid_parameters(kwargs):
    with pytest.raises((ValueError,TypeError)):
        NonlinearFiber(length_km=1,**{k:v for k,v in kwargs.items() if k!='length_km'}) if 'length_km' not in kwargs else NonlinearFiber(**kwargs)


def test_public_import():
    from foc.components import NonlinearFiber as A
    from foc import NonlinearFiber as B
    assert A is B
