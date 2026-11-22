"""Feed-forward fourth-power frequency estimator and I/Q derotation."""
import numpy as np
import pytest

from foc import (CoherentFrontend, ElectricalSignal, FrequencyOffsetRecovery,
                 FrequencyOffsetResult, Laser, OpticalSignal, SampledSymbols,
                 SimulationGrid)


def _sampled(M=16, n=8192, rate=32e9, df=0.9e9, phi=0.3, seed=5,
             noise_sigma=0.0, unit="normalized", t0=0.0):
    rng = np.random.default_rng(seed)
    l = int(np.sqrt(M))
    levels = np.arange(-(l-1), l, 2)/ (l-1)
    base = rng.choice(levels, n) + 1j*rng.choice(levels, n)
    t = t0 + np.arange(n)/rate
    received = base * np.exp(1j*(2*np.pi*df*t + phi))
    if noise_sigma:
        received += noise_sigma*(rng.normal(size=n)+1j*rng.normal(size=n))
    return SampledSymbols(received, rate, t, unit=unit), base


@pytest.mark.parametrize("M", [4, 16, 64])
@pytest.mark.parametrize("df", [-1.2e9, 0, 0.85e9, 2.1e9])
def test_blind_estimate_corrects_qam_and_qpsk(M, df):
    observed, ideal = _sampled(M=M, df=df, phi=0.27)
    result = FrequencyOffsetRecovery().recover(observed)
    assert isinstance(result, FrequencyOffsetResult)
    assert result.frequency_offset_hz == pytest.approx(df, abs=1.0e6)
    np.testing.assert_allclose(result.corrected.samples, ideal*np.exp(1j*0.27), atol=(0.04 if M == 64 else 0.01))
    assert result.corrected.symbol_rate == observed.symbol_rate
    assert result.corrected.unit == observed.unit
    np.testing.assert_array_equal(result.corrected.times_s, observed.times_s)


def test_16qam_with_awgn_and_unknown_initial_phase():
    observed, ideal = _sampled(noise_sigma=0.08, phi=-0.73, df=-0.61e9, seed=42)
    rec = FrequencyOffsetRecovery().recover(observed)
    assert rec.frequency_offset_hz == pytest.approx(-0.61e9, abs=3e6)
    evm = np.linalg.norm(rec.corrected.samples-ideal*np.exp(-0.73j))/np.linalg.norm(ideal)
    assert evm < 0.17


def test_preserves_physical_units_and_absolute_start_times():
    observed, _ = _sampled(unit="V", df=0.3e9, t0=1.23e-7)
    rec = FrequencyOffsetRecovery().recover(observed)
    assert rec.frequency_offset_hz == pytest.approx(0.3e9, abs=1e6)
    assert rec.corrected.unit == "V"
    assert rec.corrected.times_s[0] == observed.times_s[0]


def test_fft_alias_range_is_documented_not_silently_unwrapped():
    # At 1 sample/symbol the fourth-power tone is aliased modulo Rs.
    # df=+6 GHz -> 4df=24 GHz -> -8 GHz -> estimated df=-2 GHz.
    observed, _ = _sampled(df=6e9)
    estimated = FrequencyOffsetRecovery().estimate(observed)
    assert estimated == pytest.approx(-2e9, abs=2e6)


def test_known_compensation_is_exact_and_retains_phase_offset():
    received, ideal = _sampled(n=512, df=0.7e9, phi=0.48)
    fixed = FrequencyOffsetRecovery.compensate(received, 0.7e9)
    np.testing.assert_allclose(fixed.samples, ideal*np.exp(0.48j), atol=1e-11)
    assert fixed is not received
    assert not fixed.samples.flags.writeable


def test_waveform_correction_and_grid_preservation():
    grid = SimulationGrid(128e9, 2048)
    rng = np.random.default_rng(18)
    base = rng.normal(size=grid.N) + 1j*rng.normal(size=grid.N)
    df = -1.25e9
    rotated = base*np.exp(2j*np.pi*df*grid.t)
    i, q = ElectricalSignal(rotated.real, grid, "V"), ElectricalSignal(rotated.imag, grid, "V")
    ri, rq = FrequencyOffsetRecovery.compensate_waveform(i, q, df)
    np.testing.assert_allclose(ri.samples+1j*rq.samples, base, atol=2e-12)
    assert ri.grid is grid and rq.grid is grid
    assert ri.unit == rq.unit == 'V'


def test_physical_tx_lo_laser_beat_sign():
    grid = SimulationGrid(128e9, 8192)
    tx = Laser(power_dbm=0.0, frequency_offset_hz=0.65e9).emit(grid)
    lo = Laser(power_dbm=13.0, frequency_offset_hz=-0.35e9).emit(grid)
    i, q = CoherentFrontend().detect(tx, lo)
    sampled = SampledSymbols((i.samples + 1j*q.samples)[::4], 32e9,
                             grid.t[::4], 'A')
    estimate = FrequencyOffsetRecovery().estimate(sampled)
    assert estimate == pytest.approx(1.0e9, abs=1e5)
    ri, rq = FrequencyOffsetRecovery.compensate_waveform(i, q, estimate)
    beat = ri.samples + 1j*rq.samples
    assert np.std(beat)/np.mean(np.abs(beat)) < 2e-5


def test_short_and_all_zero_samples_are_rejected():
    rec = FrequencyOffsetRecovery()
    short, _ = _sampled(n=100)
    with pytest.raises(ValueError, match="At least 128"):
        rec.estimate(short)
    times = np.arange(128)/32e9
    empty = SampledSymbols(np.zeros(128), 32e9, times)
    with pytest.raises(ValueError, match="all-zero"):
        rec.estimate(empty)


def test_nonuniform_or_oversampled_timestamps_are_rejected():
    rec = FrequencyOffsetRecovery()
    good, _ = _sampled(n=512)
    times = good.times_s.copy()
    times[130] += 0.01 / good.symbol_rate
    warped = SampledSymbols(good.samples, good.symbol_rate, times)
    with pytest.raises(ValueError, match="uniformly spaced"):
        rec.estimate(warped)
    times = np.arange(512)/(2*good.symbol_rate)
    over = SampledSymbols(good.samples, good.symbol_rate, times)
    with pytest.raises(ValueError, match="uniformly spaced"):
        rec.estimate(over)


@pytest.mark.parametrize("parameter,error", [(-1,ValueError),(0,ValueError),(33,ValueError),(1.5,TypeError),(True,TypeError)])
def test_fft_oversampling_invalid(parameter,error):
    with pytest.raises(error):
        FrequencyOffsetRecovery(parameter)


@pytest.mark.parametrize("frequency,error", [(float('nan'),ValueError),(float('inf'),ValueError),(True,TypeError),('bad',TypeError)])
def test_invalid_compensating_frequency(frequency,error):
    observed, _ = _sampled(n=128)
    with pytest.raises(error):
        FrequencyOffsetRecovery.compensate(observed,frequency)


def test_wrong_types_mismatch_grid_and_units():
    rec = FrequencyOffsetRecovery()
    with pytest.raises(TypeError):
        rec.estimate([1,2,3])
    with pytest.raises(TypeError):
        rec.compensate(None,0)
    grid = SimulationGrid(128e9,1024)
    other = SimulationGrid(128e9,2048)
    i = ElectricalSignal(np.zeros(grid.N),grid,'V')
    q = ElectricalSignal(np.zeros(other.N),other,'V')
    with pytest.raises(ValueError, match="same SimulationGrid"):
        rec.compensate_waveform(i,q,0)
    q2 = ElectricalSignal(np.zeros(grid.N),grid,'A')
    with pytest.raises(ValueError, match="same unit"):
        rec.compensate_waveform(i,q2,0)
    with pytest.raises(TypeError):
        rec.compensate_waveform(i,None,0)


def test_physical_16qam_with_rrc_and_matched_filter():
    from foc import (BitSignal, IQModulator, MatchedFilter, PulseShaper,
                     QAMMapper, SymbolSampler)
    rate = 32e9
    grid = SimulationGrid(256e9, 16384)
    rng = np.random.default_rng(55)
    reference = QAMMapper(16, rate).map(BitSignal(rng.integers(0, 2, 8192, dtype=np.uint8)))
    shaped_i, shaped_q = PulseShaper(grid, pulse='rrc', roll_off=0.2).shape(reference)
    drive = 0.06
    i_v = ElectricalSignal(drive*shaped_i.samples, grid, 'V')
    q_v = ElectricalSignal(drive*shaped_q.samples, grid, 'V')
    tx = IQModulator(vpi=1).modulate(
        Laser(power_dbm=0.0).emit(grid), i_v, q_v)
    lo = Laser(power_dbm=13, frequency_offset_hz=-0.9e9).emit(grid)
    ci, cq = CoherentFrontend().detect(tx, lo)
    mi, mq = MatchedFilter(rate, 0.2).filter(ci, cq)
    measured = SymbolSampler(rate).sample(mi, mq)
    result = FrequencyOffsetRecovery().recover(measured)
    assert result.frequency_offset_hz == pytest.approx(0.9e9, abs=1e6)
    # A known gain and a zero-starting phase suffice here: neither is
    # inferred by the frequency estimator. The small residual is pulse/
    # modulator distortion, not an offset remaining after compensation.
    known_gain = 0.5*np.sqrt(1e-3*(1e-3*10**(13/10)))*np.pi*drive/2
    sl = slice(20, -20)
    evm = np.linalg.norm(result.corrected.samples[sl]/known_gain - reference.symbols[sl]) / np.linalg.norm(reference.symbols[sl])
    assert evm < 0.04
