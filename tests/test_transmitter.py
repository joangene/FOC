"""Integration and contract tests for the composed transmitter wrapper."""

import numpy as np
import pytest

from foc import (
    SimulationGrid, BitGenerator, BitSignal, SymbolSignal, ElectricalSignal,
    OpticalSignal, QAMMapper, PulseShaper, DigitalScaler, Predistorter,
    DAC, RFDriver, Laser, IQModulator, Transmitter, TransmissionTrace,
)

GRID = SimulationGrid(fs=256e9, N=1024)
RS = 32e9


def configured_tx(*, seed=123, **kwargs):
    return Transmitter(GRID, 16, RS, bit_generator=BitGenerator(seed), **kwargs)


def test_default_frame_and_signal_contract():
    tx = configured_tx()
    assert tx.frame_symbols == 128
    assert tx.bit_rate == 128e9
    out = tx.transmit()
    assert isinstance(out, OpticalSignal)
    assert out.grid == GRID and out.samples.shape == (GRID.N,)
    assert np.all(np.isfinite(out.samples))
    assert out.average_power > 0


def test_composition_is_identical_to_separate_blocks():
    bits = BitGenerator(seed=7).generate(128 * 4, bit_rate=4*RS)
    tx = configured_tx()
    trace = tx.transmit(bits, return_trace=True)
    assert isinstance(trace, TransmissionTrace)
    assert trace.bits is bits
    symbols = QAMMapper(16, RS).map(bits)
    i, q = PulseShaper(GRID, pulse='time_rc', roll_off=0.5, boundary='periodic').shape(symbols)
    i, q = DigitalScaler(mode='fixed', gain=0.98).scale(i, q)
    i, q = Predistorter().predistort(i, q)
    vi, vq = DAC().convert(i), DAC().convert(q)
    vi, vq = RFDriver(gain=4.0).drive(vi), RFDriver(gain=4.0).drive(vq)
    carrier = Laser().emit(GRID)
    reference = IQModulator(vpi=4.0).modulate(carrier, vi, vq)
    np.testing.assert_array_equal(trace.optical.samples, reference.samples)
    np.testing.assert_array_equal(trace.carrier.samples, carrier.samples)
    np.testing.assert_array_equal(trace.drive_i.samples, vi.samples)
    np.testing.assert_allclose(trace.scaled_i.samples, 0.98*trace.shaped_i.samples, rtol=0, atol=0)
    assert trace.dac_i.unit == 'V'
    assert trace.shaped_i.unit == 'normalized'
    assert not trace.optical.samples.flags.writeable


def test_predistortion_exactly_recovers_normalized_qam_symbols():
    tx = configured_tx(digital_scaler=DigitalScaler(mode='fixed', gain=0.8))
    trace = tx.transmit(return_trace=True)
    sps = int(GRID.fs / RS)
    at_symbols = trace.optical.samples[::sps] / trace.carrier.samples[::sps]
    np.testing.assert_allclose(2*at_symbols, .8*trace.symbols.symbols, rtol=0, atol=2e-15)


def test_disable_predistortion_gives_nonlinear_transfer():
    yes = configured_tx(predistortion=True).transmit(return_trace=True)
    no = configured_tx(predistortion=False).transmit(return_trace=True)
    assert no.predistorted_i is no.scaled_i
    assert no.predistorted_q is no.scaled_q
    assert np.max(np.abs(no.optical.samples - yes.optical.samples)) > 1e-4


def test_given_bits_and_symbol_input_equivalence():
    bits = BitGenerator(21).generate(4 * 128)
    symbols = QAMMapper(16, RS).map(bits)
    tx = configured_tx()
    out_bits = tx.transmit(bits)
    out_symbols = tx.transmit_symbols(symbols, return_trace=True)
    np.testing.assert_array_equal(out_bits.samples, out_symbols.optical.samples)
    assert out_symbols.bits is None
    np.testing.assert_array_equal(out_symbols.symbols.symbols, symbols.symbols)


def test_random_source_is_stateful_and_reproducible():
    tx1 = configured_tx(seed=44)
    tx2 = configured_tx(seed=44)
    a, b = tx1.transmit(), tx1.transmit()
    c, d = tx2.transmit(), tx2.transmit()
    np.testing.assert_array_equal(a.samples, c.samples)
    np.testing.assert_array_equal(b.samples, d.samples)
    assert not np.array_equal(a.samples, b.samples)


def test_externally_configured_components_respected():
    dac = DAC(5, full_scale_voltage=0.6)
    laser = Laser(power_dbm=-3, frequency_offset_hz=35e9,
                  initial_phase_rad=.23, linewidth_hz=100e3, seed=123)
    iqm = IQModulator(vpi=3.7, extinction_ratio_db=23, insertion_loss_db=2)
    scaler = DigitalScaler(mode='fixed', gain=.65)
    tx = configured_tx(dac=dac, laser=laser, iq_modulator=iqm,
                       digital_scaler=scaler)
    trace = tx.transmit(return_trace=True)
    assert tx.driver_i.gain == pytest.approx(3.7/.6)
    assert tx.driver_q.gain == pytest.approx(3.7/.6)
    assert trace.carrier.average_power == pytest.approx(1e-3*10**(-.3))
    assert trace.optical.average_power < trace.carrier.average_power
    assert np.max(np.abs(trace.dac_i.samples)) <= dac.full_scale_voltage
    assert not np.array_equal(trace.optical.samples, trace.carrier.samples)


def test_custom_pulse_shaper_grid_validation():
    other = SimulationGrid(GRID.fs/2, GRID.N)
    with pytest.raises(ValueError, match='SimulationGrid'):
        configured_tx(pulse_shaper=PulseShaper(other))


def test_nyquist_clipping_diagnostic_and_scaling_solution():
    syms = SymbolSignal(np.ones(128)*(1+1j), symbol_rate=RS)
    shaper = PulseShaper(GRID, pulse='rrc', roll_off=.25, boundary='periodic')
    tx_bad = configured_tx(pulse_shaper=shaper, digital_scaler=DigitalScaler(mode="fixed", gain=1.0))
    i, q = shaper.shape(syms)
    assert max(abs(i.samples)) > 1.0
    with pytest.raises(ValueError, match='DigitalScaler'):
        tx_bad.transmit_symbols(syms)
    tx_good = configured_tx(pulse_shaper=shaper,
                            digital_scaler=DigitalScaler(mode='auto',backoff_db=1.0))
    stages = tx_good.transmit_symbols(syms, return_trace=True)
    assert max(abs(stages.scaled_i.samples)) == pytest.approx(10**(-1/20))
    assert np.max(abs(stages.predistorted_i.samples)) <= 1


def test_noninteger_periodic_frame_and_zero_boundary_frame():
    grid = SimulationGrid(256e9, 1024)
    tx = Transmitter(grid, 16, 33.1e9)
    with pytest.raises(ValueError, match='integer'):
        _ = tx.frame_symbols
    with pytest.raises(ValueError, match='integer'):
        tx.transmit()
    shaper = PulseShaper(grid, pulse='time_rc', roll_off=.4, boundary='zero')
    tx_zero = Transmitter(grid, 16, 33.1e9, pulse_shaper=shaper,
                          bit_generator=BitGenerator(11))
    assert tx_zero.frame_symbols == 133
    assert tx_zero.transmit().samples.size == grid.N


def test_two_wdm_channels_independent_rates_same_grid():
    # Both 32 and 40 GBd fit an integer number of symbols into 32 ns.
    grid = SimulationGrid(fs=256e9, N=8192)
    common = dict(predistortion=True, digital_scaler=DigitalScaler(mode='fixed', gain=.75))
    tx1 = Transmitter(grid, M=16, symbol_rate=32e9,
                      bit_generator=BitGenerator(101),
                      laser=Laser(power_dbm=0, frequency_offset_hz=-60e9), **common)
    tx2 = Transmitter(grid, M=64, symbol_rate=40e9,
                      bit_generator=BitGenerator(202),
                      laser=Laser(power_dbm=-1, frequency_offset_hz=60e9), **common)
    assert tx1.frame_symbols == 1024
    assert tx2.frame_symbols == 1280
    ch1, ch2 = tx1.transmit(), tx2.transmit()
    multiplexed = OpticalSignal(ch1.samples + ch2.samples, grid)
    np.testing.assert_array_equal(multiplexed.samples, ch1.samples+ch2.samples)
    assert multiplexed.samples.size == grid.N
    assert not np.array_equal(ch1.samples, ch2.samples)


@pytest.mark.parametrize('wrong_name,bad', [
    ('bit_generator', 'random'), ('pulse_shaper', object()),
    ('digital_scaler', 1), ('dac', '8bits'), ('driver_i', 4),
    ('driver_q', False), ('laser', []), ('iq_modulator', 2),
])
def test_reject_injected_component_type(wrong_name, bad):
    with pytest.raises(TypeError, match=wrong_name):
        configured_tx(**{wrong_name:bad})


def test_api_input_validations():
    tx = configured_tx()
    with pytest.raises(TypeError, match='grid'):
        Transmitter('not-grid', 16, RS)
    with pytest.raises(TypeError, match='predistortion'):
        configured_tx(predistortion='true')
    with pytest.raises(TypeError, match='bits'):
        tx.transmit(bits=np.zeros(512))
    with pytest.raises(TypeError, match='n_symbols'):
        tx.transmit(n_symbols=2.0)
    with pytest.raises(ValueError, match='positive'):
        tx.transmit(n_symbols=0)
    with pytest.raises(ValueError, match='n_symbols'):
        tx.transmit(BitGenerator(1).generate(8), n_symbols=3)
    with pytest.raises(ValueError, match='symbol_rate'):
        tx.transmit_symbols(SymbolSignal(np.ones(128), RS*1.1))
    with pytest.raises(TypeError, match='symbols'):
        tx.transmit_symbols([1+1j])
    with pytest.raises(TypeError, match='return_trace'):
        tx.transmit(return_trace=1)
    with pytest.raises(TypeError, match='return_trace'):
        tx.transmit_symbols(SymbolSignal(np.ones(128),RS), return_trace='yes')
    with pytest.raises(ValueError, match='divisible'):
        tx.transmit(BitSignal(np.array([1,0,1])))
