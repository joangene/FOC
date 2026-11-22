import numpy as np
import pytest

from foc import (SimulationGrid, BitSignal, SymbolSignal,
                               ElectricalSignal, OpticalSignal)


def test_bits_and_symbols_dont_require_grid():
    bits = BitSignal([0, 1, 1, 0], bit_rate=128e9)
    symbols = SymbolSignal([1+1j, -1-1j], symbol_rate=32e9)
    assert bits.bits.dtype == np.uint8
    assert symbols.symbols.dtype == np.complex128
    assert symbols.symbol_rate == 32e9
    assert len(bits.bits) == 4
    assert len(symbols.symbols) == 2


def test_electrical_is_real_and_has_grid_length():
    grid = SimulationGrid(64e9, 1024)
    a = ElectricalSignal(np.zeros(grid.N), grid)
    assert a.unit == 'normalized'
    assert a.samples.dtype == np.float64
    with pytest.raises(ValueError):
        ElectricalSignal(np.ones(grid.N-1), grid)
    with pytest.raises(ValueError):
        ElectricalSignal(np.ones(grid.N, dtype=complex), grid)
    v = ElectricalSignal(np.ones(grid.N), grid, unit='V')
    assert v.unit == 'V'


def test_optical_field_power_and_frequency_offset():
    grid = SimulationGrid(256e9, 4096)
    p_w = 1e-3
    f_offset = 50e9  # aligned to a grid frequency bin
    carrier = np.sqrt(p_w)*np.exp(1j*2*np.pi*f_offset*grid.t)
    signal = OpticalSignal(carrier, grid)
    np.testing.assert_allclose(signal.power, p_w, rtol=1e-12)
    assert np.isclose(signal.average_power, p_w)
    assert np.isclose(grid.f[np.argmax(np.abs(np.fft.fft(signal.samples)))], f_offset)
    assert not hasattr(signal, 'carrier_frequency')


def test_no_aliased_implicit_type_changes():
    grid = SimulationGrid(64e9, 16)
    source = np.zeros(grid.N)
    sig = ElectricalSignal(source, grid)
    source[0] = 123
    assert sig.samples[0] == 0
    with pytest.raises(ValueError):
        sig.samples[0] = 12


@pytest.mark.parametrize('bits', [[0, 2], [0, -1], [0, 1.0], [], [[0, 1]]])
def test_invalid_bits(bits):
    with pytest.raises(ValueError):
        BitSignal(bits)


def test_invalid_symbol_rate():
    with pytest.raises(ValueError):
        SymbolSignal([1+1j], symbol_rate=0)


def test_invalid_nonfinite_samples():
    grid = SimulationGrid(64e9, 8)
    arr = np.ones(grid.N, dtype=complex)
    arr[3] = np.nan
    with pytest.raises(ValueError):
        OpticalSignal(arr, grid)


def test_distinct_grid_representations_are_not_auto_combined():
    a = SimulationGrid(64e9, 8)
    b = SimulationGrid(128e9, 8)
    sa = OpticalSignal(np.ones(8), a)
    sb = OpticalSignal(np.ones(8), b)
    assert sa.grid != sb.grid
