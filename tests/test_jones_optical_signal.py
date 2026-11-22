import numpy as np
import pytest

from foc import JonesOpticalSignal, OpticalSignal, SimulationGrid


def make_field(grid, phase=0.0, power=1e-3):
    return OpticalSignal(np.sqrt(power) * np.exp(1j * (phase + 2*np.pi*3e9*grid.t)), grid)


def test_combine_split_power_and_public_export():
    g = SimulationGrid(64e9, 256, optical_reference_frequency_hz=193.4e12)
    a = make_field(g, phase=0.1, power=1e-3)
    b = make_field(g, phase=0.7, power=2e-3)
    j = JonesOpticalSignal.combine(a, b)
    assert j.grid == g
    assert j.split() == (a, b)
    np.testing.assert_allclose(j.power, a.power+b.power, rtol=1e-13)
    assert np.isclose(j.average_power, 3e-3)


@pytest.mark.parametrize('axis', ['x','y'])
def test_from_single_preserves_total_power(axis):
    g = SimulationGrid(64e9, 128)
    original = make_field(g)
    j = JonesOpticalSignal.from_single(original, axis=axis)
    np.testing.assert_allclose(j.power, original.power)
    x, y = j.split()
    assert (x if axis == 'x' else y) is original
    np.testing.assert_array_equal((y if axis == 'x' else x).samples, 0)


def test_jones_rotation_inverse_and_total_power():
    g = SimulationGrid(64e9, 512, optical_reference_frequency_hz=193.4e12)
    original = JonesOpticalSignal(make_field(g, phase=0.3), make_field(g, phase=1.6, power=0.8e-3))
    theta = 0.39
    rotation = np.array([[np.cos(theta), -np.sin(theta)],
                         [np.sin(theta),  np.cos(theta)]])
    after = original.transform(rotation)
    np.testing.assert_allclose(after.power, original.power, rtol=1e-13, atol=1e-18)
    restored = after.transform(rotation.conj().T)
    np.testing.assert_allclose(restored.x.samples, original.x.samples, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(restored.y.samples, original.y.samples, rtol=1e-13, atol=1e-15)


def test_equal_splitting_power_from_rotation_not_copy():
    g = SimulationGrid(64e9, 64)
    original = JonesOpticalSignal.from_single(make_field(g))
    u = np.array([[1, 1], [1, -1]], dtype=float) / np.sqrt(2)
    j = original.transform(u)
    np.testing.assert_allclose(j.x.power, original.power/2, rtol=1e-13)
    np.testing.assert_allclose(j.y.power, original.power/2, rtol=1e-13)


def test_general_jones_matrix_not_assumed_unitary():
    g = SimulationGrid(64e9, 64)
    j = JonesOpticalSignal.from_single(make_field(g))
    attenuated = j.transform(np.diag([0.5, 1.0]))
    np.testing.assert_allclose(attenuated.power, 0.25*j.power)


def test_invalid_grids_and_inputs():
    a = make_field(SimulationGrid(64e9, 64))
    b = make_field(SimulationGrid(64e9, 64, optical_reference_frequency_hz=193.4e12))
    with pytest.raises(ValueError, match='identical'):
        JonesOpticalSignal(a, b)
    with pytest.raises(TypeError):
        JonesOpticalSignal(a, [0]*64)
    with pytest.raises(ValueError, match='axis'):
        JonesOpticalSignal.from_single(a, axis='z')
    with pytest.raises(TypeError):
        JonesOpticalSignal.from_single('not optical')
    with pytest.raises(ValueError, match='shape'):
        JonesOpticalSignal.from_single(a).transform(np.eye(3))
    with pytest.raises(ValueError, match='finite'):
        JonesOpticalSignal.from_single(a).transform([[1, np.nan],[0,1]])
