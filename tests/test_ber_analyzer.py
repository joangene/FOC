"""Independent high-level BER references for uniform Gray square QAM."""

import math

import numpy as np
import pytest

from foc import (
    BERAnalyzer, BitSignal, CoherentFrontend, CoherentReceiver,
    ElectricalLowPassFilter, OpticalSignal, QAMMapper, ReceiverNoise,
    SampledSymbols, SimulationGrid, SymbolSampler, TIA,
)


def measured(symbols, rate):
    return SampledSymbols(
        symbols, symbol_rate=rate,
        times_s=np.arange(len(symbols)) / rate, unit="normalized"
    )


def q_function(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


@pytest.mark.parametrize("esn0_db", [-4, 0, 8, 14, 23])
def test_qpsk_analytical_matches_independent_exact_formula(esn0_db):
    analyzer = BERAnalyzer(4, 10e9)
    esn0 = 10 ** (esn0_db / 10)
    exact = q_function(math.sqrt(esn0))
    estimate = analyzer.estimate("analytical", esn0_db=esn0_db)
    assert estimate.ber == pytest.approx(exact, rel=2e-14, abs=1e-25)
    assert estimate.bit_errors is None and estimate.n_bits is None


@pytest.mark.parametrize("esn0_db", [-2, 5, 12, 20])
def test_16qam_matches_independent_exact_gray_formula(esn0_db):
    # Exact 4-PAM Gray-labelled bit error probability, including all tails:
    # 3/4 Q(a) + 1/2 Q(3a) - 1/4 Q(5a), a=sqrt(Es/N0/5).
    analyzer = BERAnalyzer(16, 12e9)
    a = math.sqrt(10 ** (esn0_db / 10) / 5)
    exact = 0.75*q_function(a) + 0.5*q_function(3*a) - 0.25*q_function(5*a)
    assert analyzer.analytical(esn0_db=esn0_db).ber == pytest.approx(
        exact, rel=2e-13, abs=1e-25
    )


@pytest.mark.parametrize("M,esn0_db", [(4, 8), (16, 12), (64, 15)])
def test_analytical_semi_and_mc_agree_in_controlled_awgn(M, esn0_db):
    rate = 20e9
    instrument = BERAnalyzer(M, rate)
    rng = np.random.default_rng(1998 + M)
    n_symbols = 100_000
    bits = BitSignal(
        rng.integers(0, 2, n_symbols * instrument.bits_per_symbol, dtype=np.uint8),
        bit_rate=rate * instrument.bits_per_symbol,
    )
    ideal = QAMMapper(M, rate).map(bits).symbols
    v = instrument.mapper.mean_symbol_energy / (2 * 10**(esn0_db / 10))
    noisy = ideal + np.sqrt(v) * (
        rng.standard_normal(n_symbols) + 1j*rng.standard_normal(n_symbols)
    )

    exact = instrument.analytical(esn0_db=esn0_db).ber
    semi = instrument.estimate(
        "semi_analytical", noiseless=measured(ideal, rate),
        transmitted_bits=bits, variance_i=v, variance_q=v,
    ).ber
    monte_carlo = instrument.estimate(
        "monte_carlo", received=measured(noisy, rate), transmitted_bits=bits
    )

    # Random finite source words cause some conditional Monte Carlo spread.
    n_bits = len(bits.bits)
    statistical_margin = 5 * math.sqrt(max(exact*(1-exact), 1e-9)/n_bits)
    assert abs(semi - exact) < statistical_margin
    assert abs(monte_carlo.ber - semi) < statistical_margin
    assert monte_carlo.bit_errors == round(monte_carlo.ber * n_bits)
    assert monte_carlo.n_bits == n_bits


@pytest.mark.parametrize("M,esn0_db", [(4, 8), (16, 12), (64, 15)])
def test_analytical_measured_recovers_ideal_awgn_from_noisy_samples(M, esn0_db):
    rate = 20e9
    analyzer = BERAnalyzer(M, rate)
    rng = np.random.default_rng(3240 + M)
    n = 100_000
    bits = BitSignal(rng.integers(0, 2, n*analyzer.bits_per_symbol, dtype=np.uint8))
    ideal = QAMMapper(M, rate).map(bits).symbols
    variance = analyzer.mapper.mean_symbol_energy / (2 * 10**(esn0_db / 10))
    noisy = ideal + np.sqrt(variance) * (
        rng.standard_normal(n) + 1j*rng.standard_normal(n)
    )
    result = analyzer.estimate(
        "analytical_measured", received=measured(noisy, rate),
        transmitted_bits=bits,
    )
    reference = analyzer.analytical(esn0_db=esn0_db)
    margin = 8 * math.sqrt(reference.ber*(1-reference.ber) / bits.bits.size)
    assert abs(result.ber - reference.ber) < margin
    assert result.method == "analytical_measured"
    assert result.bit_errors is None and result.n_bits == len(bits.bits)


def test_analytical_measured_includes_deterministic_distortion_and_gray_errors():
    rate = 10e9
    analyzer = BERAnalyzer(16, rate)
    all_words = ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1)
    bits = BitSignal(np.tile(all_words, (16, 1)).astype(np.uint8).ravel())
    original = QAMMapper(16, rate).map(bits).symbols
    distorted = original + 0.75 + 0.2j
    samples = measured(distorted, rate)
    measured_result = analyzer.analytical_measured(
        received=samples, transmitted_bits=bits
    )
    direct = analyzer.monte_carlo(received=samples, transmitted_bits=bits)
    assert measured_result.ber == pytest.approx(direct.ber, abs=1e-14)
    assert direct.ber > 0


def test_analytical_measured_is_only_a_gaussian_approximation_for_isi_mixtures():
    rate, n = 10e9, 80_000
    analyzer = BERAnalyzer(16, rate)
    rng = np.random.default_rng(8312)
    bits = BitSignal(rng.integers(0, 2, n*4, dtype=np.uint8))
    ideal = QAMMapper(16, rate).map(bits).symbols
    noiseless = ideal + 0.45*np.roll(ideal, 1)  # Two-symbol memory, not AWGN.
    variance = 0.012
    received = noiseless + np.sqrt(variance)*(
        rng.standard_normal(n) + 1j*rng.standard_normal(n)
    )
    measured_ber = analyzer.analytical_measured(
        received=measured(received, rate), transmitted_bits=bits,
    ).ber
    conditional_ber = analyzer.semi_analytical(
        noiseless=measured(noiseless, rate), transmitted_bits=bits,
        variance_i=variance, variance_q=variance,
    ).ber
    mc_ber = analyzer.monte_carlo(
        received=measured(received, rate), transmitted_bits=bits,
    ).ber
    # The exact Gaussian mixture is resolved by the per-instant conditional
    # estimator, while class-wise moment matching loses the mixture tails.
    statistical_margin = 5*math.sqrt(
        conditional_ber*(1-conditional_ber) / bits.bits.size
    )
    assert abs(conditional_ber - mc_ber) < statistical_margin
    assert abs(measured_ber - mc_ber) > 0.02


def test_analytical_measured_rejects_insufficient_class_data_and_future_laws():
    rate = 10e9
    analyzer = BERAnalyzer(4, rate)
    bits = BitSignal(np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.uint8))
    symbols = QAMMapper(4, rate).map(bits).symbols
    samples = measured(symbols, rate)
    with pytest.raises(ValueError, match="at least two received samples"):
        analyzer.analytical_measured(received=samples, transmitted_bits=bits)
    with pytest.raises(NotImplementedError, match="Gaussian"):
        analyzer.analytical_measured(
            received=samples, transmitted_bits=bits, distribution="chi2"
        )


def test_semi_analytical_handles_deterministic_distortion_and_heteroscedastic_noise():
    M, rate = 16, 16e9
    analyzer = BERAnalyzer(M, rate)
    rng = np.random.default_rng(261107)
    n = 140_000
    bits = BitSignal(rng.integers(0, 2, n*4, dtype=np.uint8))
    ideal = QAMMapper(M, rate).map(bits).symbols
    # Mean constellation distortion is deterministic, not assumed Gaussian.
    noiseless = ideal + 0.15 + 1j * (-0.09 + 0.06*ideal.real)
    indices = np.arange(n)
    vi = 0.045 + 0.012*(indices % 3)
    vq = 0.038 + 0.020*(indices % 5)/4
    noisy = noiseless + np.sqrt(vi)*rng.standard_normal(n) + (
        1j*np.sqrt(vq)*rng.standard_normal(n)
    )
    semi = analyzer.semi_analytical(
        noiseless=measured(noiseless, rate), transmitted_bits=bits,
        variance_i=vi, variance_q=vq,
    )
    mc = analyzer.monte_carlo(received=measured(noisy, rate), transmitted_bits=bits)
    margin = 5 * math.sqrt(max(semi.ber*(1-semi.ber), 1e-10)/len(bits.bits))
    assert abs(mc.ber - semi.ber) < margin


def test_zero_variance_matches_the_existing_demapper_exactly():
    rate = 10e9
    analyzer = BERAnalyzer(16, rate)
    bits = BitSignal(np.tile([0, 1, 1, 0], 25).astype(np.uint8))
    ideal = QAMMapper(16, rate).map(bits).symbols
    distorted = ideal.copy()
    distorted[::4] += 1.1 + 0.6j
    s = measured(distorted, rate)
    semi = analyzer.semi_analytical(
        noiseless=s, transmitted_bits=bits, variance_i=0.0, variance_q=0.0
    )
    mc = analyzer.monte_carlo(received=s, transmitted_bits=bits)
    assert semi.ber == mc.ber
    assert mc.bit_errors > 0


def test_full_optical_receiver_noise_filter_and_exact_symbol_grid():
    # Independent physical pipeline: ideal balanced hybrid, shot + thermal
    # currents, TIA, LPF, ideal ADC, symbol sampling and Gray decisions.
    # At 8 exact samples/UI and 0.5-UI sampling the selected positions are
    # ORIGINAL grid samples. No fractional interpolation covariance is hidden.
    n, sps, rate = 2**15, 8, 10e9
    grid = SimulationGrid(fs=rate*sps, N=n*sps)
    rng = np.random.default_rng(7733)
    bits = BitSignal(rng.integers(0, 2, 4*n, dtype=np.uint8))
    alphabet = QAMMapper(16, rate).map(bits).symbols
    p_signal_per_unit, p_lo = 7e-8, 10e-3
    responsivity, gain_tia = 0.8, 500.0
    signal = OpticalSignal(
        np.repeat(np.sqrt(p_signal_per_unit)*alphabet, sps), grid
    )
    lo = OpticalSignal(np.full(grid.N, np.sqrt(p_lo), dtype=complex), grid)
    gain = responsivity*gain_tia*np.sqrt(p_signal_per_unit*p_lo)
    filt = ElectricalLowPassFilter(14e9)
    source = ReceiverNoise(
        shot_noise=True, thermal_noise_density_a_per_sqrt_hz=20e-12,
        seed=2026,
    )
    kwargs = dict(
        frontend=CoherentFrontend(responsivity),
        tia_i=TIA(gain_tia), tia_q=TIA(gain_tia),
        lpf_i=filt, lpf_q=filt,
        symbol_sampler=SymbolSampler(rate, sampling_phase=0.5),
    )
    ideal_rx = CoherentReceiver(16, rate, **kwargs).receive(
        signal, lo, reference_gain=gain, return_trace=True
    )
    noisy_rx = CoherentReceiver(16, rate, receiver_noise=source, **kwargs).receive(
        signal, lo, reference_gain=gain, return_trace=True
    )
    assert len(ideal_rx.normalized.samples) == len(alphabet)
    positions = ideal_rx.normalized.times_s * grid.fs
    np.testing.assert_allclose(positions, np.rint(positions), atol=1e-9)
    indexes = np.rint(positions).astype(int)
    # Noise variance propagated through the electrical LPF and the known
    # real amplitude normalizer, evaluated at EXACT decision-grid samples.
    physical_stats = source.statistics(signal, lo, responsivity=responsivity)
    normalized_var = (
        physical_stats.voltage_variance(
            transimpedance_ohm=gain_tia, lpf=filt
        )[indexes] / gain**2
    )
    analyzer = BERAnalyzer(16, rate)
    semianalytical = analyzer.semi_analytical(
        noiseless=ideal_rx.normalized, transmitted_bits=bits,
        variance_i=normalized_var, variance_q=normalized_var,
    )
    monte_carlo = analyzer.monte_carlo(
        received=noisy_rx.normalized, transmitted_bits=bits
    )
    margin = 5 * math.sqrt(
        semianalytical.ber*(1-semianalytical.ber) / len(bits.bits)
    )
    assert 0.001 < semianalytical.ber < 0.2
    assert abs(monte_carlo.ber - semianalytical.ber) < margin


def test_rejects_wrong_units_misaligned_bits_noise_law_and_variance():
    analyzer = BERAnalyzer(16, 8e9)
    samples = measured(np.array([1+1j, -1-1j]), 8e9)
    bits = BitSignal(np.zeros(8, dtype=np.uint8))
    assert analyzer.estimate("semi_analytical", noiseless=samples,
                             transmitted_bits=bits, variance_i=0, variance_q=0).ber >= 0
    with pytest.raises(ValueError, match="method"):
        analyzer.estimate("not_a_method")
    with pytest.raises(NotImplementedError, match="Gaussian"):
        analyzer.semi_analytical(
            noiseless=samples, transmitted_bits=bits,
            variance_i=1, variance_q=1, distribution="chi2",
        )
    with pytest.raises(ValueError, match="variance_i"):
        analyzer.semi_analytical(
            noiseless=samples, transmitted_bits=bits,
            variance_i=[0.1], variance_q=0.1,
        )
    with pytest.raises(ValueError, match="Gray word"):
        analyzer.monte_carlo(
            received=samples, transmitted_bits=BitSignal(np.zeros(7, dtype=np.uint8))
        )
    with pytest.raises(ValueError, match="normalized"):
        analyzer.monte_carlo(
            received=SampledSymbols(samples.samples, samples.symbol_rate,
                                    samples.times_s, unit="V"),
            transmitted_bits=bits,
        )
