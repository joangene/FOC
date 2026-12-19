"""Independent field, voltage, timing and bit checks for aligned dual polarization."""

import numpy as np
import pytest

import foc
from foc import (AcquisitionTrace, BitGenerator, CDCompensator, ChromaticDispersion,
                 CoherentFrontend, CoherentReceiver,
                 DPCoherentReceiver, DPReceptionTrace, DPTransmissionTrace, DPTransmitter,
                 DigitalScaler, JonesOpticalSignal, Laser, MatchedFilter, PulseShaper,
                 ReceiverNoise, SimulationGrid, TIA, Transmitter)

RS = 32e9
GRID = SimulationGrid(4 * RS, 4096, optical_reference_frequency_hz=193.4e12)


def arm(seed, M=16, gain=0.5, **kwargs):
    return Transmitter(GRID, M, RS, bit_generator=BitGenerator(seed),
                       digital_scaler=DigitalScaler(gain=gain), **kwargs)


def test_exports():
    for obj in (DPTransmitter, DPTransmissionTrace, DPCoherentReceiver,
                DPReceptionTrace, AcquisitionTrace):
        assert getattr(foc.systems, obj.__name__) is obj
        assert obj.__name__ in foc.__all__ and obj.__name__ in foc.systems.__all__


def test_external_carrier_bypasses_sp_laser_and_preserves_rng():
    tx = arm(1, laser=Laser(linewidth_hz=2e6, seed=4))
    cw = Laser(power_dbm=3, frequency_offset_hz=4e9).emit(GRID)
    a = tx.transmit(carrier=cw, return_trace=True)
    b = tx.transmit_symbols(a.symbols, carrier=cw, return_trace=True)
    assert a.carrier is b.carrier is cw
    np.testing.assert_array_equal(a.optical.samples, b.optical.samples)
    fresh = Laser(linewidth_hz=2e6, seed=4).emit(GRID)
    np.testing.assert_array_equal(tx.transmit(a.bits, return_trace=True).carrier.samples, fresh.samples)


def test_carrier_rejected_before_bit_generation():
    tx = arm(3)
    with pytest.raises(TypeError):
        tx.transmit(carrier=Laser())
    with pytest.raises(ValueError):
        tx.transmit(carrier=Laser().emit(SimulationGrid(GRID.fs, GRID.N)))
    np.testing.assert_array_equal(tx.transmit().samples, arm(3).transmit().samples)


def test_common_laser_emitted_exactly_once_per_frame():
    def source():
        return Laser(power_dbm=3, linewidth_hz=2e6, frequency_offset_hz=3e9, seed=83)

    tx = DPTransmitter(arm(1), arm(2), laser=source())
    ref = source()
    for _ in range(2):
        t = tx.transmit(return_trace=True)
        assert isinstance(t, DPTransmissionTrace)
        assert not np.array_equal(t.x.bits.bits, t.y.bits.bits)
        np.testing.assert_array_equal(t.carrier.samples, ref.emit(GRID).samples)
        for port, field in ((t.x, t.optical.x), (t.y, t.optical.y)):
            assert field is port.optical
            np.testing.assert_allclose(port.carrier.samples, t.carrier.samples / np.sqrt(2))
            modulation = port.scaled_i.samples + 1j * port.scaled_q.samples
            np.testing.assert_allclose(field.samples, t.carrier.samples * modulation / np.sqrt(8),
                                       atol=1e-16)
        np.testing.assert_array_less(t.optical.power, t.carrier.power)


def test_explicit_and_mapped_data():
    tx = DPTransmitter(arm(1), arm(2))
    t = tx.transmit(n_symbols=1024, return_trace=True)
    fields = tx.transmit(t.x.bits, t.y.bits)
    mapped = tx.transmit_symbols(t.x.symbols, t.y.symbols, return_trace=True)
    direct = tx.transmit_symbols(t.x.symbols, t.y.symbols)
    assert mapped.x.bits is mapped.y.bits is None
    for other in (fields, mapped.optical, direct):
        assert isinstance(other, JonesOpticalSignal)
        for a, b in zip(t.optical.split(), other.split()):
            np.testing.assert_array_equal(a.samples, b.samples)


@pytest.mark.parametrize("M", [4, 16, 64, 256])
def test_known_gain_and_bits_both_axes(M):
    tx = DPTransmitter(arm(11, M), arm(12, M))
    rx = DPCoherentReceiver(CoherentReceiver(M, RS), CoherentReceiver(M, RS))
    assert tx.bit_rate == rx.bit_rate == 2 * RS * np.log2(M)
    assert tx.symbol_rate == rx.symbol_rate == RS
    t = tx.transmit(return_trace=True)
    lo = Laser(power_dbm=10).emit(GRID)
    gain = 500 * 0.5 * np.sqrt(1e-3 * 1e-2) / 4
    r = rx.receive(t.optical, lo, reference_gain=gain, return_trace=True)
    assert isinstance(r, DPReceptionTrace) and r.lo is lo and r.signal is t.optical
    short = rx.receive(t.optical, lo, reference_gain=gain, max_symbols=20)
    for sent, out, prefix in zip((t.x, t.y), (r.x, r.y), short):
        np.testing.assert_allclose(out.lo.power, 0.005)
        np.testing.assert_allclose(out.sampled.samples, gain * sent.symbols.symbols, atol=1e-14)
        np.testing.assert_array_equal(out.bits.bits, sent.bits.bits)
        np.testing.assert_array_equal(prefix.bits, sent.bits.bits[:20 * int(np.log2(M))])
        assert prefix.bit_rate == tx.bit_rate / 2


def test_independent_branch_calibrations_and_shared_lo_phase():
    tx = DPTransmitter(arm(7, gain=0.45), arm(9, gain=0.6))
    t = tx.transmit(return_trace=True)
    rx = DPCoherentReceiver(CoherentReceiver(16, RS, frontend=CoherentFrontend(0.7)),
                            CoherentReceiver(16, RS, tia_i=TIA(300), tia_q=TIA(300)))
    gains = (0.7 * 500 * 0.45e-3 / 4, 300 * 0.6e-3 / 4)
    lo = Laser(seed=12, linewidth_hz=2e6, initial_phase_rad=0.3).emit(GRID)
    r = rx.receive(t.optical, lo, reference_gain=gains, return_trace=True)
    for path, sent in ((r.x, t.x), (r.y, t.y)):
        np.testing.assert_allclose(path.lo.samples, lo.samples / np.sqrt(2))
        expected = sent.symbols.symbols * np.exp(-1j * np.angle(lo.samples[::4]))
        np.testing.assert_allclose(path.normalized.samples, expected, atol=1e-14)


def test_acquisition_rrc_filter_then_decisions():
    def branch(seed):
        return arm(seed, gain=0.32, pulse_shaper=PulseShaper(GRID, "rrc", 0.05, 96))
    t = DPTransmitter(branch(23), branch(24)).transmit(return_trace=True)
    rx = DPCoherentReceiver(CoherentReceiver(16, RS), CoherentReceiver(16, RS))
    acquisitions = rx.acquire(t.optical, Laser().emit(GRID))
    mf = MatchedFilter(RS, 0.05, 96)
    for acq, path, sent in zip(acquisitions, (rx.x, rx.y), (t.x, t.y)):
        assert type(acq) is AcquisitionTrace
        z = path.symbol_sampler.sample(*mf.filter(acq.adc_i, acq.adc_q))
        norm = path.amplitude_normalizer.normalize(z, reference_gain=500 * 0.32e-3 / 4)
        guard = slice(96, -96)
        np.testing.assert_allclose(norm.samples[guard], sent.symbols.symbols[guard], atol=0.03)
        bits = path.qam_demapper.demap(norm).bits
        np.testing.assert_array_equal(bits[384:-384], sent.bits.bits[384:-384])


def test_receiver_noise_on_two_dark_ports():
    def branch(seed):
        return CoherentReceiver(16, RS, receiver_noise=ReceiverNoise(seed=seed))
    receiver = DPCoherentReceiver(branch(7), branch(8))
    lo = Laser().emit(GRID)
    dark = JonesOpticalSignal.from_single(lo).transform(np.zeros((2, 2)))
    x, y = receiver.acquire(dark, lo)
    assert abs(np.corrcoef(x.current_i.samples, y.current_i.samples)[0, 1]) < 0.07
    for acq in (x, y):
        # One balanced pair gets half of the LO power incident on its hybrid.
        expected = 1.602176634e-19 * GRID.fs * 1e-3 / 4
        assert np.var(acq.current_i.samples) == pytest.approx(expected, rel=0.09)
    with pytest.raises(ValueError):
        DPCoherentReceiver(branch(7), branch(7))


def test_invalid_pairs_and_frames():
    tx = DPTransmitter(arm(1), arm(2))
    t = tx.transmit(return_trace=True)
    with pytest.raises(ValueError):
        DPTransmitter(arm(1), arm(1)).transmit()
    with pytest.raises(TypeError):
        tx.transmit(t.x.bits)
    with pytest.raises(ValueError):
        tx.transmit(t.x.bits, BitGenerator(22).generate(4))
    with pytest.raises(ValueError):
        tx.transmit_symbols(t.x.symbols, tx.y.mapper.map(BitGenerator(1).generate(4)))
    with pytest.raises(TypeError):
        tx.transmit_symbols(t.x.bits, t.y.bits)
    with pytest.raises(TypeError):
        tx.transmit(return_trace=1)
    with pytest.raises(ValueError):
        DPTransmitter(arm(1), Transmitter(SimulationGrid(GRID.fs, GRID.N), 16, RS))
    with pytest.raises(ValueError):
        DPTransmitter(arm(1), arm(2, 4))
    with pytest.raises(ValueError):
        DPCoherentReceiver(CoherentReceiver(16, RS), CoherentReceiver(16, RS/2))
    rx = DPCoherentReceiver(CoherentReceiver(16, RS), CoherentReceiver(16, RS))
    with pytest.raises(ValueError):
        rx.acquire(t.optical, Laser().emit(SimulationGrid(GRID.fs, GRID.N)))
    with pytest.raises(TypeError):
        rx.acquire(t.optical.x, t.carrier)
    for gain in ((1.0, -1.0), (1.0,), 0):
        with pytest.raises(ValueError):
            rx.receive(t.optical, t.carrier, reference_gain=gain)


def test_dispersive_jones_link_with_finite_fir():
    grid = SimulationGrid(4 * RS, 2**15)

    def branch(seed):
        return Transmitter(grid, 16, RS, bit_generator=BitGenerator(seed),
                           pulse_shaper=PulseShaper(grid, "rrc", 0.1, 64),
                           digital_scaler=DigitalScaler(gain=0.32))

    tx = DPTransmitter(branch(1), branch(2))
    t = tx.transmit(return_trace=True)
    field = ChromaticDispersion(800, -21.7).propagate(t.optical)
    rx = DPCoherentReceiver(CoherentReceiver(16, RS), CoherentReceiver(16, RS))
    raw = rx.acquire(field, Laser().emit(grid))
    fir = CDCompensator(800, -21.7)
    mf = MatchedFilter(RS, 0.1, 64)
    guard = int(np.ceil((len(fir.taps(grid)) - 1) / 8)) + 64
    for path, acq, sent in zip((rx.x, rx.y), raw, (t.x, t.y)):
        iq = fir.compensate(acq.adc_i, acq.adc_q)
        z = path.symbol_sampler.sample(*mf.filter(*iq))
        norm = path.amplitude_normalizer.normalize(z, reference_gain=500 * 0.32e-3 / 4)
        bits = path.qam_demapper.demap(norm).bits
        keep = slice(4 * guard, -4 * guard)
        assert len(bits[keep]) > 20000
        np.testing.assert_array_equal(bits[keep], sent.bits.bits[keep])
