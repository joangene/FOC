"""Fresnel-Savory finite FIR, using FOC's own propagation sign convention."""

import numpy as np
import pytest

from foc import CDCompensator, ChromaticDispersion, ElectricalSignal, OpticalSignal, SimulationGrid


def _inputs(grid, z, *, unit="V"):
    return (ElectricalSignal(np.real(z), grid, unit=unit),
            ElectricalSignal(np.imag(z), grid, unit=unit))


def _complex(pair):
    return pair[0].samples + 1j * pair[1].samples


def test_identity_zero_dispersion_preserves_complex_waveform_and_metadata():
    grid = SimulationGrid(fs=64e9, N=1024)
    z = np.random.default_rng(7).normal(size=grid.N) + 1j*np.random.default_rng(4).normal(size=grid.N)
    for k in [CDCompensator(0, -21.7), CDCompensator(80, 0, n_taps=17)]:
        a, b = _inputs(grid, z, unit="A")
        i, q = k.compensate(a, b)
        np.testing.assert_array_equal(_complex((i,q)), z)
        assert i.grid is grid and q.grid is grid
        assert i.unit == "A" and q.unit == "A"
        assert not np.shares_memory(i.samples, a.samples)


def test_savory_taps_have_correct_magnitude_phase_and_conjugate_symmetry():
    grid = SimulationGrid(fs=100e9, N=4096)
    obj = CDCompensator(200, -21.7, n_taps=273)
    h = obj.taps(grid)
    rho = 2*np.pi*(-21.7)*200*1e-24/grid.dt**2
    k = np.arange(273) - 136
    reference = (np.exp(1j*np.sign(rho)*np.pi/4) / np.sqrt(abs(rho))
                 * np.exp(-1j*np.pi*k**2/rho))
    np.testing.assert_allclose(h, reference, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(h, h[::-1], rtol=1e-14, atol=1e-14)
    assert not h.flags.writeable
    assert obj.recommended_n_taps(grid) == 273


@pytest.mark.parametrize('sign', [-1, 1])
def test_sufficient_taps_invert_beta2_for_bandlimited_pulse(sign):
    grid = SimulationGrid(fs=100e9, N=8192)
    t = np.arange(grid.N) - grid.N//2
    # Gaussian envelope stays safely inside the simulation window and
    # concentrates power below ~10 GHz, well below the ADC Nyquist.
    z = np.exp(-(t/20)**2) * np.exp(1j*0.13)
    optical = OpticalSignal(z, grid)
    L, beta = 200, sign*21.7
    dispersed = ChromaticDispersion(L, beta).propagate(optical)
    model = CDCompensator(L, beta, kaiser_beta=4.0)
    recovered = _complex(model.compensate(*_inputs(grid, dispersed.samples)))
    sl = slice(grid.N//2-500, grid.N//2+500)
    evm = np.linalg.norm((recovered-z)[sl])/np.linalg.norm(z[sl])
    assert evm < 0.012


def test_more_taps_improve_this_bandlimited_case():
    grid = SimulationGrid(fs=100e9, N=8192)
    t = np.arange(grid.N) - grid.N//2
    z = np.exp(-(t/20)**2) * np.exp(1j*0.13)
    disturbed = ChromaticDispersion(200, -21.7).propagate(OpticalSignal(z, grid))
    electrical = _inputs(grid, disturbed.samples)
    evms = []
    for n in (31, 81, 151, 273):
        restored = _complex(CDCompensator(200, -21.7, n_taps=n, kaiser_beta=4).compensate(*electrical))
        sl = slice(grid.N//2-500, grid.N//2+500)
        evms.append(np.linalg.norm((restored-z)[sl])/np.linalg.norm(z[sl]))
    assert evms[-1] < evms[0]/10
    assert evms[-1] < evms[-2]


def test_windowing_changes_taps_and_does_not_renormalize_them():
    grid = SimulationGrid(fs=100e9, N=4096)
    rectangular = CDCompensator(200, -21.7, n_taps=201).taps(grid)
    tapered = CDCompensator(200, -21.7, n_taps=201, kaiser_beta=5).taps(grid)
    np.testing.assert_allclose(tapered, rectangular*np.kaiser(201,5))
    assert abs(tapered[0]) < abs(rectangular[0])


def test_linear_convolution_does_not_wrap_frame_end_to_front():
    grid = SimulationGrid(fs=100e9, N=1024)
    z = np.zeros(grid.N, dtype=complex)
    z[-1] = 1
    recovered = _complex(CDCompensator(100, -21.7, n_taps=51).compensate(*_inputs(grid,z)))
    np.testing.assert_allclose(recovered[:100], 0, atol=1e-13)


def test_refuses_excessive_tap_count_for_grid():
    grid = SimulationGrid(fs=100e9, N=128)
    with pytest.raises(ValueError, match="exceed grid.N"):
        CDCompensator(500, -21.7).taps(grid)
    with pytest.raises(ValueError, match="exceed grid.N"):
        CDCompensator(80, -21.7, n_taps=129).taps(grid)


@pytest.mark.parametrize('kwargs,err', [
    ({'length_km': -1, 'beta2_ps2_per_km': -21.7}, ValueError),
    ({'length_km': 100, 'beta2_ps2_per_km': np.nan}, ValueError),
    ({'length_km': True, 'beta2_ps2_per_km': -21.7}, TypeError),
    ({'length_km': 100, 'beta2_ps2_per_km': -21.7, 'n_taps': 20}, ValueError),
    ({'length_km': 100, 'beta2_ps2_per_km': -21.7, 'n_taps': 0}, ValueError),
    ({'length_km': 100, 'beta2_ps2_per_km': -21.7, 'n_taps': 3.0}, TypeError),
    ({'length_km': 100, 'beta2_ps2_per_km': -21.7, 'kaiser_beta': -1}, ValueError),
    ({'length_km': 100, 'beta2_ps2_per_km': -21.7, 'kaiser_beta': np.inf}, ValueError),
])
def test_bad_parameters(kwargs,err):
    with pytest.raises(err):
        CDCompensator(**kwargs)


def test_input_validation():
    grid = SimulationGrid(fs=100e9, N=1024)
    grid2 = SimulationGrid(fs=80e9, N=1024)
    i = ElectricalSignal(np.ones(grid.N), grid, unit="V")
    q = ElectricalSignal(np.zeros(grid.N), grid, unit="V")
    obj = CDCompensator(80, -21.7)
    with pytest.raises(TypeError):
        obj.compensate(np.ones(1024), q)
    with pytest.raises(ValueError, match="same SimulationGrid"):
        obj.compensate(i, ElectricalSignal(np.ones(grid2.N), grid2, unit="V"))
    with pytest.raises(ValueError, match="identical units"):
        obj.compensate(i, ElectricalSignal(np.ones(grid.N), grid, unit="A"))
