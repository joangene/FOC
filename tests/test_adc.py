"""ADC input contract, finite/full-scale behavior, and coherent integration."""

import numpy as np
import pytest

from foc import (ADC, DAC, SimulationGrid, ElectricalSignal, Laser, CoherentFrontend,
                 TIA, Transmitter, BitGenerator, DigitalScaler, IQModulator)

GRID = SimulationGrid(fs=256e9, N=1024)


def voltage(values):
    return ElectricalSignal(np.asarray(values, dtype=float), GRID, 'V')


def test_ideal_adc_is_exact_identity_and_no_implicit_clipping():
    samples = np.linspace(-1.8, 1.8, GRID.N)
    result = ADC(full_scale_voltage=.5).convert(voltage(samples))
    assert result.unit == 'V' and result.grid is GRID
    assert not result.samples.flags.writeable
    np.testing.assert_array_equal(result.samples, samples)
    assert ADC().quantization_step is None


@pytest.mark.parametrize('bits', [1,2,3,4,8,12,16,52])
def test_finite_adc_level_range_and_round_trip_codes(bits):
    x = np.linspace(-1.5,1.5,GRID.N)
    adc = ADC(bits, full_scale_voltage=2.0)
    out = adc.convert(voltage(2*x))
    codes = adc.encode(voltage(2*x))
    assert out.unit == 'V' and out.grid is GRID
    assert codes.dtype == np.int64 and not codes.flags.writeable
    assert np.all(codes >= 0) and np.all(codes <= 2**bits-1)
    np.testing.assert_allclose(out.samples, 2*(2*codes/(2**bits-1)-1), atol=1e-14)
    assert adc.quantization_step == pytest.approx(4/(2**bits-1))
    assert out.samples.min() == pytest.approx(-2.)
    assert out.samples.max() == pytest.approx(2.)


def test_two_bit_adc_exact_codes_levels_and_clipping():
    x = np.tile([-2.,-1.,-1/3,1/3,1.,2.], GRID.N//6 + 1)[:GRID.N]
    adc = ADC(2, 1.)
    out = adc.convert(voltage(x)).samples
    np.testing.assert_allclose(out, np.clip(x, -1, 1), atol=4e-16)
    np.testing.assert_array_equal(adc.encode(voltage(x))[:6], [0,0,1,2,3,3])


def test_quantization_error_half_lsb_when_not_clipped():
    x = np.linspace(-.999,.999,GRID.N)
    for B in (2,3,8,12):
        adc = ADC(B,1)
        err = adc.convert(voltage(x)).samples - x
        assert np.max(np.abs(err)) <= adc.quantization_step / 2 + 1e-14


def test_finite_adc_zero_input_is_midrise_and_not_zero():
    for B in (1,2,4,8):
        adc = ADC(B,1.)
        out = adc.convert(voltage(np.zeros(GRID.N))).samples
        np.testing.assert_allclose(np.abs(out), adc.quantization_step/2, atol=1e-15)


def test_adc_dac_share_levels_with_different_input_units():
    inp = np.linspace(-.9,.9,GRID.N)
    out_adc = ADC(5,full_scale_voltage=.7).convert(voltage(.7*inp))
    out_dac = DAC(5,full_scale_voltage=.7).convert(
        ElectricalSignal(inp,GRID,'normalized'))
    np.testing.assert_allclose(out_adc.samples,out_dac.samples,atol=1e-15)


@pytest.mark.parametrize('bad', [0,-1,53,2.5,True,'8',np.float64(4)])
def test_bad_resolution_rejected(bad):
    with pytest.raises((TypeError,ValueError)):
        ADC(bad)


@pytest.mark.parametrize('bad', [0,-1,np.nan,np.inf,-np.inf,True,None,1j,'1'])
def test_bad_full_scale_rejected(bad):
    with pytest.raises((TypeError,ValueError)):
        ADC(8,bad)


def test_bad_input_rejected():
    with pytest.raises(TypeError):
        ADC(8).convert(np.zeros(GRID.N))
    for unit in ('A','normalized'):
        with pytest.raises(ValueError,match="unit='V'"):
            ADC(8).convert(ElectricalSignal(np.zeros(GRID.N),GRID,unit))
        with pytest.raises(ValueError,match="unit='V'"):
            ADC(8).encode(ElectricalSignal(np.zeros(GRID.N),GRID,unit))
    with pytest.raises(ValueError,match='not defined'):
        ADC().encode(voltage(np.zeros(GRID.N)))


def test_coherent_chain_preserves_ideal_voltage_and_quantizes_both_branches():
    grid = SimulationGrid(256e9,8192)
    tx = Transmitter(grid,M=16,symbol_rate=32e9,
                     bit_generator=BitGenerator(seed=123),
                     digital_scaler=DigitalScaler(mode='fixed',gain=1.0),
                     iq_modulator=IQModulator(vpi=3.2,extinction_ratio_db=None),
                     predistortion=True)
    optical = tx.transmit()
    photocurrents = CoherentFrontend(.8).detect(optical,Laser(power_dbm=10).emit(grid))
    v = tuple(TIA(500).amplify(branch) for branch in photocurrents)
    v_ideal=tuple(ADC().convert(branch) for branch in v)
    v_finite=tuple(ADC(3,full_scale_voltage=.7).convert(branch) for branch in v)
    for j in range(2):
        np.testing.assert_array_equal(v_ideal[j].samples,v[j].samples)
        assert v_finite[j].grid is grid and v_finite[j].unit == 'V'
        assert np.all(np.abs(v_finite[j].samples) <= .7+1e-15)
        assert np.any(v_finite[j].samples != v[j].samples)
