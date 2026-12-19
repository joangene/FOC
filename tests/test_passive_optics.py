import numpy as np
import pytest

import foc
from foc import JonesOpticalSignal, Laser, OpticalSignal, SimulationGrid
from foc.components import OpticalSplitter, PolarizationBeamCombiner, PolarizationBeamSplitter


def test_public_imports():
    for component in (OpticalSplitter, PolarizationBeamCombiner, PolarizationBeamSplitter):
        assert getattr(foc, component.__name__) is component
        assert component.__name__ in foc.__all__
        assert component.__name__ in foc.components.__all__


def test_single_noisy_carrier_supplies_both_arms():
    grid = SimulationGrid(64e9, 2048, optical_reference_frequency_hz=193.4e12)
    carrier = Laser(power_dbm=0, frequency_offset_hz=1e9, linewidth_hz=1e6, seed=7).emit(grid)
    a, b = OpticalSplitter().split(carrier)
    for arm in (a, b):
        assert arm.grid == grid
        np.testing.assert_allclose(arm.average_power, 0.5e-3, rtol=1e-13)
        np.testing.assert_allclose(arm.samples * np.sqrt(2), carrier.samples, rtol=1e-13)
    np.testing.assert_array_equal(a.samples, b.samples)
    dp = PolarizationBeamCombiner().combine(a, b)
    np.testing.assert_allclose(dp.power, carrier.power, rtol=1e-13)


@pytest.mark.parametrize('scale', [0, 0.3, 2])
def test_unequal_time_varying_fields_and_dark_port(scale):
    g = SimulationGrid(32e9, 256)
    rng = np.random.default_rng(42)
    x = OpticalSignal(0.01 * (rng.normal(size=g.N) + 1j*rng.normal(size=g.N)), g)
    y = OpticalSignal(scale * np.exp(0.7j) * x.samples[::-1], g)
    a, b = OpticalSplitter().split(x)
    np.testing.assert_allclose(a.power + b.power, x.power, rtol=1e-13)
    dp = PolarizationBeamCombiner().combine(x, y)
    np.testing.assert_array_equal(dp.x.samples, x.samples)
    np.testing.assert_array_equal(dp.y.samples, y.samples)
    np.testing.assert_allclose(dp.power, x.power + y.power, rtol=1e-13)
    left, right = PolarizationBeamSplitter().split(dp)
    np.testing.assert_array_equal(left.samples, x.samples)
    np.testing.assert_array_equal(right.samples, y.samples)


def test_pbs_projects_on_fixed_axes():
    g = SimulationGrid(64e9, 64)
    carrier = Laser().emit(g)
    dp = JonesOpticalSignal.from_single(carrier).transform([[0.8, -0.6], [0.6, 0.8]])
    x, y = PolarizationBeamSplitter().split(dp)
    np.testing.assert_allclose(x.power, 0.64 * carrier.power)
    np.testing.assert_allclose(y.power, 0.36 * carrier.power)


def test_incompatible_inputs():
    a = Laser().emit(SimulationGrid(64e9, 64))
    b = Laser().emit(SimulationGrid(64e9, 64, optical_reference_frequency_hz=193.4e12))
    with pytest.raises(ValueError):
        PolarizationBeamCombiner().combine(a, b)
    with pytest.raises(TypeError):
        OpticalSplitter().split(JonesOpticalSignal.from_single(a))
    with pytest.raises(TypeError):
        PolarizationBeamSplitter().split(a)
    with pytest.raises(TypeError):
        PolarizationBeamCombiner().combine(a, None)
