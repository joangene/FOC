"""DAC: conversion units, exact quantization, clipping and I/Q use."""

import numpy as np
import pytest

from foc import (SimulationGrid, ElectricalSignal, DAC,
                               QAMMapper, BitGenerator, PulseShaper)

GRID = SimulationGrid(128e9, 2**10)


def signal(x):
    return ElectricalSignal(np.asarray(x, dtype=float), GRID, 'normalized')


def test_ideal_dac_is_linear_and_unclipped():
    x = np.linspace(-1.5, +1.5, GRID.N)
    out = DAC(full_scale_voltage=.8).convert(signal(x))
    assert out.unit == 'V' and out.grid is GRID
    np.testing.assert_array_equal(out.samples, .8*x)


@pytest.mark.parametrize('bits', [1, 2, 3, 4, 8, 12])
def test_finite_levels_are_uniform_and_represent_endpoints(bits):
    x = np.linspace(-1, 1, GRID.N)
    dac = DAC(bits, full_scale_voltage=2.0)
    out = dac.convert(signal(x))
    assert out.grid is GRID and out.unit == 'V'
    assert out.samples[0] == pytest.approx(-2.)
    assert out.samples[-1] == pytest.approx(+2.)
    delta = dac.quantization_step
    codes = (out.samples + 2)/delta
    np.testing.assert_allclose(codes, np.rint(codes), atol=1e-10)
    assert np.max(np.abs(out.samples)) <= 2 + 1e-14


def test_one_bit_sign_dac():
    x = np.full(GRID.N, .5)
    x[:GRID.N//2] = -.5
    out = DAC(1).convert(signal(x))
    np.testing.assert_array_equal(np.unique(out.samples), [-1.,+1.])


def test_two_bit_dac_exactly_represents_16qam_axis_levels():
    x = np.tile([-1., -1/3, 1/3, +1.], GRID.N//4)
    out = DAC(2).convert(signal(x))
    np.testing.assert_allclose(out.samples, x, atol=2e-16)


def test_limited_quantizer_saturates_at_fullscale():
    x = np.concatenate([np.full(GRID.N//2, -1.8),
                        np.full(GRID.N//2, 1.7)])
    out = DAC(5, .4).convert(signal(x))
    assert np.all(out.samples[:GRID.N//2] == -.4)
    assert np.all(out.samples[GRID.N//2:] == +.4)


def test_quantization_error_is_bounded_by_half_lsb_in_range():
    x = np.linspace(-.999, .999, GRID.N)
    for B in (2, 4, 8, 12):
        dac = DAC(B, 1.5)
        e = dac.convert(signal(x)).samples - 1.5*x
        assert np.max(np.abs(e)) <= dac.quantization_step/2 + 1e-12


def test_zero_is_not_an_output_level_for_even_number_of_levels():
    dac = DAC(4, 1.0)
    y = dac.convert(signal(np.zeros(GRID.N))).samples
    np.testing.assert_allclose(np.abs(y), np.full(GRID.N, dac.quantization_step/2), atol=1e-15)


def test_iq_chains_are_real_independent_and_same_grid():
    grid = SimulationGrid(256e9, 2**12)
    Rs=32e9
    n=int(Rs*grid.T)
    bits=BitGenerator(seed=123).generate(4*n)
    syms=QAMMapper(M=16, symbol_rate=Rs).map(bits)
    I,Q=PulseShaper(grid,pulse='time_rc',roll_off=.5,boundary='periodic').shape(syms)
    dac=DAC(6,full_scale_voltage=.7)
    vI,vQ=dac.convert(I),dac.convert(Q)
    assert vI.unit==vQ.unit=='V' and vI.grid is vQ.grid is grid
    assert np.isrealobj(vI.samples) and np.isrealobj(vQ.samples)
    assert not np.array_equal(vI.samples,vQ.samples)
    assert max(np.abs(vI.samples).max(),np.abs(vQ.samples).max()) <= .7+1e-14


def test_output_is_immutable_and_independent():
    x = np.zeros(GRID.N)
    out = DAC().convert(signal(x))
    assert not out.samples.flags.writeable
    x[:] = 1
    assert not np.any(out.samples)


@pytest.mark.parametrize('resolution_bits', [0, -1, 53, 2.3, True, '8'])
def test_invalid_resolution(resolution_bits):
    with pytest.raises((TypeError, ValueError)):
        DAC(resolution_bits)


@pytest.mark.parametrize('full_scale_voltage', [0, -1, float('nan'), float('inf'), True, '1'])
def test_invalid_full_scale_voltage(full_scale_voltage):
    with pytest.raises((TypeError, ValueError)):
        DAC(8, full_scale_voltage)


def test_reject_invalid_signal_type_and_wrong_units():
    with pytest.raises(TypeError):
        DAC().convert(np.ones(GRID.N))
    with pytest.raises(ValueError, match='normalized'):
        DAC().convert(ElectricalSignal(np.ones(GRID.N), GRID, 'V'))
