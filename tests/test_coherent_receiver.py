"""Compositional coherent receiver, known-reference calibration, and stage trace."""

import numpy as np
import pytest

from foc import (SimulationGrid, Transmitter, BitGenerator, DigitalScaler,
                 CoherentReceiver, ReceptionTrace, CoherentFrontend, TIA, ADC,
                 SymbolSampler, AmplitudeNormalizer, QAMDemapper, Laser, BitSignal,
                 ElectricalLowPassFilter)


def coherent_example(*, M=16, tx_gain=1, lo_phase=0, adc_bits=None):
    grid = SimulationGrid(256e9,8192)
    rs=32e9
    tx = Transmitter(grid, M, rs,
                     bit_generator=BitGenerator(seed=2026),
                     digital_scaler=DigitalScaler(mode="fixed",gain=tx_gain))
    trace = tx.transmit(return_trace=True)
    lo = Laser(power_dbm=10, initial_phase_rad=lo_phase).emit(grid)
    gain = 500 * .8 * np.sqrt(tx.laser.power_w * .01) / 2 * tx_gain
    rx = CoherentReceiver(M,rs,frontend=CoherentFrontend(.8),
                          adc_i=ADC(adc_bits,full_scale_voltage=.7),
                          adc_q=ADC(adc_bits,full_scale_voltage=.7))
    return trace,lo,rx,gain


@pytest.mark.parametrize("M", [4,16,64,256])
@pytest.mark.parametrize("gain", [1.0,.8])
def test_ideal_bits_recovered_for_modulation_orders_and_scales(M,gain):
    trace,lo,rx,reference=coherent_example(M=M,tx_gain=gain)
    recovered=rx.receive(trace.optical,lo,reference_gain=reference)
    assert isinstance(recovered,BitSignal)
    np.testing.assert_array_equal(recovered.bits,trace.bits.bits)
    assert recovered.bit_rate==pytest.approx(rx.bit_rate)


def test_aligned_receiver_and_all_trace_stages():
    trace,lo,rx,reference=coherent_example()
    result=rx.receive(trace.optical,lo,reference_gain=reference,return_trace=True)
    assert isinstance(result,ReceptionTrace)
    assert result.signal is trace.optical and result.lo is lo
    assert result.current_i.unit==result.current_q.unit=="A"
    assert result.voltage_i.unit==result.voltage_q.unit=="V"
    assert result.filtered_i is result.voltage_i
    assert result.filtered_q is result.voltage_q
    assert rx.lpf_i is rx.lpf_q is None
    assert result.adc_i.unit==result.adc_q.unit=="V"
    assert result.sampled.unit=="V" and result.normalized.unit=="normalized"
    assert result.decided.symbol_rate==rx.symbol_rate
    assert result.reference_gain==reference
    np.testing.assert_array_equal(result.bits.bits,trace.bits.bits)
    np.testing.assert_allclose(result.sampled.samples,reference*trace.symbols.symbols,atol=4e-15)
    np.testing.assert_allclose(result.normalized.samples,trace.symbols.symbols,atol=1e-14)
    np.testing.assert_array_equal(result.normalized.times_s,result.sampled.times_s)
    assert not result.normalized.samples.flags.writeable
    np.testing.assert_allclose(result.decided.symbols,trace.symbols.symbols,atol=1e-14)


def test_nonzero_lo_phase_is_not_implicitly_corrected():
    phase=.42
    trace,lo,rx,reference=coherent_example(lo_phase=phase)
    result=rx.receive(trace.optical,lo,reference_gain=reference,return_trace=True)
    np.testing.assert_allclose(result.normalized.samples,
                               np.exp(-1j*phase)*trace.symbols.symbols,atol=1e-14)
    assert np.count_nonzero(result.bits.bits != trace.bits.bits)>0


def test_same_as_explicit_public_component_chain():
    trace,lo,rx,reference=coherent_example()
    i,q=rx.frontend.detect(trace.optical,lo)
    vi,vq=rx.tia_i.amplify(i),rx.tia_q.amplify(q)
    ai,aq=rx.adc_i.convert(vi),rx.adc_q.convert(vq)
    s=rx.symbol_sampler.sample(ai,aq)
    z=rx.amplitude_normalizer.normalize(s,reference_gain=reference)
    direct=rx.qam_demapper.demap(z)
    wrapped=rx.receive(trace.optical,lo,reference_gain=reference)
    np.testing.assert_array_equal(direct.bits,wrapped.bits)


def test_optional_lpf_both_branches_preserves_bits_and_explicit_stages():
    trace, lo, _, reference = coherent_example()
    lpf_i = ElectricalLowPassFilter(25e9)
    lpf_q = ElectricalLowPassFilter(25e9)
    rx = CoherentReceiver(16, 32e9, frontend=CoherentFrontend(.8),
                          lpf_i=lpf_i, lpf_q=lpf_q)
    received = rx.receive(trace.optical, lo, reference_gain=reference, return_trace=True)
    assert rx.lpf_i is lpf_i and rx.lpf_q is lpf_q
    for before, after, adc, lpf in (
        (received.voltage_i, received.filtered_i, received.adc_i, lpf_i),
        (received.voltage_q, received.filtered_q, received.adc_q, lpf_q),
    ):
        assert after is not before
        assert after.unit == "V" and after.grid is before.grid
        assert not after.samples.flags.writeable
        np.testing.assert_allclose(after.samples, lpf.filter(before).samples, atol=1e-14)
        # Ideal ADC: its voltage-equivalent samples equal its *filtered* input.
        np.testing.assert_array_equal(adc.samples, after.samples)
    np.testing.assert_array_equal(received.bits.bits, trace.bits.bits)


def test_lpf_can_be_injected_for_one_branch_only():
    trace, lo, _, reference = coherent_example()
    rx = CoherentReceiver(16, 32e9, frontend=CoherentFrontend(.8),
                          lpf_i=ElectricalLowPassFilter(24e9))
    received = rx.receive(trace.optical, lo, reference_gain=reference, return_trace=True)
    assert received.filtered_i is not received.voltage_i
    assert received.filtered_q is received.voltage_q
    np.testing.assert_array_equal(received.adc_q.samples, received.voltage_q.samples)
    np.testing.assert_array_equal(received.bits.bits, trace.bits.bits)


def test_lpf_cutoff_must_be_below_grid_nyquist_at_receive_time():
    trace, lo, _, reference = coherent_example()
    rx = CoherentReceiver(16, 32e9, lpf_i=ElectricalLowPassFilter(128e9))
    with pytest.raises(ValueError, match="Nyquist"):
        rx.receive(trace.optical, lo, reference_gain=reference)


def test_max_symbols_and_finite_adc_preserve_stage_contract():
    trace,lo,rx,reference=coherent_example(adc_bits=3)
    result=rx.receive(trace.optical,lo,reference_gain=reference,return_trace=True,max_symbols=96)
    assert len(result.sampled.samples)==len(result.normalized.samples)==len(result.decided.symbols)==96
    assert len(result.bits.bits)==96*4
    assert np.any(result.adc_i.samples!=result.voltage_i.samples)
    assert not result.sampled.samples.flags.writeable
    assert result.normalized.unit=="normalized"


def test_no_hidden_gain_estimation():
    trace,lo,rx,reference=coherent_example(tx_gain=1)
    correct=rx.receive(trace.optical,lo,reference_gain=reference)
    wrong=rx.receive(trace.optical,lo,reference_gain=.5*reference)
    np.testing.assert_array_equal(correct.bits,trace.bits.bits)
    assert np.count_nonzero(wrong.bits!=trace.bits.bits)>0


def test_injected_component_contract_and_rate_matching():
    for name,bad in [("frontend",123),("tia_i",True),("adc_q",object()),
                     ("lpf_i",ADC()),("lpf_q",TIA()),
                     ("symbol_sampler",ADC()),("amplitude_normalizer",TIA()),
                     ("qam_demapper",TIA())]:
        with pytest.raises(TypeError,match=name):
            CoherentReceiver(16,32e9,**{name:bad})
    with pytest.raises(ValueError,match="symbol_sampler"):
        CoherentReceiver(16,32e9,symbol_sampler=SymbolSampler(16e9))
    with pytest.raises(ValueError,match="qam_demapper"):
        CoherentReceiver(16,32e9,qam_demapper=QAMDemapper(64,32e9))


def test_invalid_receive_parameters():
    trace,lo,rx,gain=coherent_example()
    with pytest.raises(TypeError,match="return_trace"):
        rx.receive(trace.optical,lo,reference_gain=gain,return_trace=1)
    with pytest.raises(ValueError,match="reference_gain"):
        rx.receive(trace.optical,lo,reference_gain=0)
    with pytest.raises(TypeError,match="reference_gain"):
        rx.receive(trace.optical,lo,reference_gain=complex(gain))
    with pytest.raises(TypeError,match="OpticalSignal"):
        rx.receive(trace.symbols,lo,reference_gain=gain)
