"""End-to-end LPF bandwidth: filtered noise, deterministic ISI and BER.

This is a FOC regression test, not an OFT teaching assignment.
The symbol sampling instants are exact grid samples; otherwise the filtered
noise-variance prediction would also need interpolation covariance.
"""

import math

import numpy as np

from foc import (
    BERAnalyzer, BitSignal, CoherentFrontend, CoherentReceiver,
    ElectricalLowPassFilter, OpticalSignal, PulseShaper, QAMMapper,
    ReceiverNoise, SimulationGrid, SymbolSampler, TIA,
)


def test_raised_cosine_lpf_sweep_exhibits_isi_noise_tradeoff():
    M, rate, samples_per_symbol, n_symbols = 16, 10e9, 8, 2**13
    grid = SimulationGrid(fs=rate * samples_per_symbol,
                          N=n_symbols * samples_per_symbol)
    rng = np.random.default_rng(1707)
    bits = BitSignal(rng.integers(0, 2, 4*n_symbols, dtype=np.uint8))
    mapper = QAMMapper(M, rate)
    transmitted = mapper.map(bits)
    pulse_i, pulse_q = PulseShaper(
        grid, pulse="rc", roll_off=0.3, span_symbols=14, boundary="periodic"
    ).shape(transmitted)

    signal_scale, lo_power = 1e-7, 10e-3
    responsivity, transimpedance, thermal_density = 0.8, 500.0, 20e-12
    signal = OpticalSignal(
        math.sqrt(signal_scale) * (pulse_i.samples + 1j*pulse_q.samples), grid
    )
    lo = OpticalSignal(
        np.full(grid.N, math.sqrt(lo_power), dtype=np.complex128), grid
    )
    reference_gain = responsivity * transimpedance * math.sqrt(signal_scale * lo_power)
    analyzer = BERAnalyzer(M, rate)
    outcomes = []

    for cutoff_ghz in (4.0, 5.75, 17.0):
        filt = ElectricalLowPassFilter(cutoff_ghz * 1e9)
        components = dict(
            frontend=CoherentFrontend(responsivity),
            tia_i=TIA(transimpedance), tia_q=TIA(transimpedance),
            lpf_i=filt, lpf_q=filt,
            symbol_sampler=SymbolSampler(rate, sampling_phase=0.0),
        )
        clean = CoherentReceiver(M, rate, **components).receive(
            signal, lo, reference_gain=reference_gain, return_trace=True
        )
        noise = ReceiverNoise(
            shot_noise=True,
            thermal_noise_density_a_per_sqrt_hz=thermal_density,
            seed=2026,
        )
        noisy = CoherentReceiver(M, rate, receiver_noise=noise, **components).receive(
            signal, lo, reference_gain=reference_gain, return_trace=True
        )
        positions = clean.normalized.times_s * grid.fs
        np.testing.assert_allclose(positions, np.rint(positions), atol=1e-8)
        indexes = np.rint(positions).astype(int)
        theory_variance = noise.statistics(
            signal, lo, responsivity=responsivity
        ).voltage_variance(
            transimpedance_ohm=transimpedance, lpf=filt
        )[indexes] / reference_gain**2
        realized_noise = noisy.normalized.samples - clean.normalized.samples
        measured_variance = np.mean(np.abs(realized_noise)**2) / 2.0
        assert np.isclose(measured_variance, theory_variance.mean(), rtol=0.10)

        semi_ber = analyzer.semi_analytical(
            noiseless=clean.normalized, transmitted_bits=bits,
            variance_i=theory_variance, variance_q=theory_variance,
        ).ber
        mc_ber = analyzer.monte_carlo(
            received=noisy.normalized, transmitted_bits=bits,
        ).ber
        # Conditional Gaussian prediction vs independent sampled bit decisions.
        stderr = math.sqrt(semi_ber * (1 - semi_ber) / bits.bits.size)
        assert abs(mc_ber - semi_ber) < 6 * stderr + 1 / bits.bits.size

        evm = math.sqrt(
            np.mean(abs(clean.normalized.samples - transmitted.symbols)**2)
            / np.mean(abs(transmitted.symbols)**2)
        )
        outcomes.append((semi_ber, evm, theory_variance.mean()))

    (narrow_ber, narrow_evm, narrow_noise), (
        optimal_ber, optimal_evm, optimal_noise
    ), (wide_ber, wide_evm, wide_noise) = outcomes
    # Narrow receiver: deterministic ISI dominates despite low noise.
    # Wide receiver: noise dominates despite practically zero ISI.
    assert narrow_ber > 10 * optimal_ber
    assert wide_ber > 5 * optimal_ber
    assert narrow_evm > optimal_evm > wide_evm
    assert narrow_noise < optimal_noise < wide_noise
