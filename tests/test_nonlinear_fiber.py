"""Independent scalar NLSE and dual-polarization Manakov SSFM tests."""

import math

import numpy as np
import pytest

from foc import JonesOpticalSignal, NonlinearFiber, OpticalSignal, SimulationGrid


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


def test_invalid_input_type():
    model=NonlinearFiber(1)
    with pytest.raises(TypeError, match='OpticalSignal'):
        model.propagate(np.ones(10))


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


def jones_pulse(n_channels=1):
    x = pulse(n_channels=n_channels, peak_w=0.03, width_ps=20.0)
    # Unequal, time-shifted fields with nontrivial relative phase.
    y0 = pulse(n_channels=n_channels, peak_w=0.017, width_ps=27.0)
    y = OpticalSignal(np.roll(y0.samples, 13) * np.exp(0.37j), GRID)
    return JonesOpticalSignal(x, y)


def jones_samples(signal):
    return np.stack((signal.x.samples, signal.y.samples))


def test_manakov_exact_linear_limit_and_step_independence():
    field = jones_pulse(3)
    L, alpha_db, b2, b3 = 20, .2, -21.7, .1
    omega = GRID.omega
    H = np.exp(L * (-alpha_db*math.log(10)/20
                    -1j*b2*1e-24*omega**2/2
                    -1j*b3*1e-36*omega**3/6))
    expected = np.fft.ifft(np.fft.fft(jones_samples(field), axis=-1)*H, axis=-1)
    a = NonlinearFiber(L, alpha_db, b2, b3, 0, .1).propagate(field)
    b = NonlinearFiber(L, alpha_db, b2, b3, 0, L).propagate(field)
    assert isinstance(a, JonesOpticalSignal)
    assert a.grid is field.grid
    assert error(jones_samples(a), expected) < 1e-13
    np.testing.assert_array_equal(jones_samples(a), jones_samples(b))


def test_manakov_exact_common_kerr_phase():
    field = jones_pulse()
    samples = jones_samples(field)
    phase = np.exp(-1j*(8/9)*1.3*20*np.sum(np.abs(samples)**2, axis=0))
    out = NonlinearFiber(20, 0, 0, 0, 1.3, 3).propagate(field)
    assert error(jones_samples(out), samples*phase) < 2e-13
    np.testing.assert_allclose(out.power, field.power, atol=1e-14, rtol=1e-12)


def test_manakov_kerr_with_attenuation_and_second_order_convergence():
    field = jones_pulse()
    samples = jones_samples(field)
    alpha = .2*math.log(10)/10
    leff = -math.expm1(-alpha*20)/alpha
    expected = samples*np.exp(-alpha*20/2)*np.exp(
        -1j*(8/9)*1.3*leff*np.sum(np.abs(samples)**2, axis=0))
    errors = [error(jones_samples(NonlinearFiber(20, .2, 0, 0, 1.3, h)
                    .propagate(field)), expected) for h in (.2, .1, .05)]
    assert errors[-1] < 3e-7
    assert 3.95 < errors[0]/errors[1] < 4.05
    assert 3.95 < errors[1]/errors[2] < 4.05


@pytest.mark.parametrize("axis", ["x", "y"])
def test_manakov_single_nonzero_axis_matches_scaled_scalar(axis):
    field = pulse(n_channels=3)
    dp = JonesOpticalSignal.from_single(field, axis=axis)
    actual = NonlinearFiber(5, .2, -21.7, .1, 1.3, .05).propagate(dp)
    expected = NonlinearFiber(5, .2, -21.7, .1, (8/9)*1.3, .05).propagate(field)
    assert error(getattr(actual, axis).samples, expected.samples) < 1e-12
    np.testing.assert_array_equal(getattr(actual, "y" if axis == "x" else "x").samples,
                                  np.zeros(GRID.N, dtype=complex))


def test_manakov_unitary_rotation_equivariance():
    field = jones_pulse(3)
    U = np.array([[1, 1j], [1j, 1]])/np.sqrt(2)
    model = NonlinearFiber(5, .2, -21.7, .1, 1.3, .05)
    a = model.propagate(field.transform(U))
    b = model.propagate(field).transform(U)
    assert error(jones_samples(a), jones_samples(b)) < 1e-12


def test_manakov_loss_energy_balance_and_immutability():
    field = jones_pulse(3)
    before = jones_samples(field)
    out = NonlinearFiber(20, .2, -21.7, .1, 1.3, .05).propagate(field)
    for source, result in zip(field.split(), out.split()):
        assert result.average_power/source.average_power == pytest.approx(
            10**(-4/10), rel=1e-11)
    np.testing.assert_array_equal(jones_samples(field), before)
    assert out is not field and out.grid is field.grid


def test_manakov_dispersive_wdm_second_order_convergence():
    field = jones_pulse(3)
    a, b, c = [jones_samples(NonlinearFiber(20, .2, -21.7, .1, 1.3, h)
                               .propagate(field)) for h in (.1, .05, .025)]
    assert 3.7 < error(a, b)/error(b, c) < 4.3


def test_manakov_cross_polarization_kerr_coupling():
    # An X-axis CW gains sidebands from the intensity beating on the Y axis.
    grid = SimulationGrid(fs=256e9, N=2**12)
    x = OpticalSignal(np.full(grid.N, np.sqrt(.01), dtype=complex), grid)
    y = OpticalSignal(np.sqrt(.02)*(1+np.exp(1j*2*np.pi*25e9*grid.t)), grid)
    field = JonesOpticalSignal(x, y)
    out = NonlinearFiber(1, 0, 0, 0, 1.3, .5).propagate(field)
    spectrum = np.abs(np.fft.fft(out.x.samples))
    k = int(round(25e9/grid.df))
    assert spectrum[k] > 1e-3*spectrum[0]
    assert spectrum[-k] > 1e-3*spectrum[0]
    isolated = NonlinearFiber(1, 0, 0, 0, 1.3, .5).propagate(
        JonesOpticalSignal.from_single(x))
    assert np.abs(np.fft.fft(isolated.x.samples)[k]) < 1e-12*spectrum[0]
