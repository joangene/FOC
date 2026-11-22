"""A high-level physical sanity check for BER vs coherent LO optical power."""

import math

import numpy as np

from foc import (
    BERAnalyzer, BitSignal, CoherentFrontend, CoherentReceiver,
    ElectricalLowPassFilter, OpticalSignal, PulseShaper, QAMMapper,
    ReceiverNoise, SimulationGrid, SymbolSampler, TIA,
)


def test_receiver_ber_vs_lo_matches_gaussian_physics_and_monte_carlo():
    """Thermal falls with LO; shot tends to a floor; conditional BER tracks MC.

    All samples fall exactly on the numerical grid, so the receiver-noise
    voltage-variance prediction is usable at the symbol decisions without
    an unimplemented fractional-interpolation covariance calculation.
    """
    M, rate, sps, n_symbols = 16, 10e9, 8, 2**14
    grid = SimulationGrid(fs=rate*sps, N=n_symbols*sps)
    mapper, analyzer = QAMMapper(M, rate), BERAnalyzer(M, rate)
    rng = np.random.default_rng(1707)
    bits = BitSignal(rng.integers(0, 2, n_symbols*4, dtype=np.uint8))
    symbols = mapper.map(bits)
    pulse_i, pulse_q = PulseShaper(
        grid, pulse="time_rc", roll_off=0.5, boundary="periodic"
    ).shape(symbols)

    p0, r, z, ith = 4e-7, 0.8, 500.0, 20e-12
    q = 1.602176634e-19
    signal = OpticalSignal(
        np.sqrt(p0)*(pulse_i.samples + 1j*pulse_q.samples), grid
    )
    filt = ElectricalLowPassFilter(20e9)
    components = dict(
        frontend=CoherentFrontend(r), tia_i=TIA(z), tia_q=TIA(z),
        lpf_i=filt, lpf_q=filt,
        symbol_sampler=SymbolSampler(rate, sampling_phase=0.0),
    )
    H = filt.frequency_response(grid)
    B = (grid.fs/(2*grid.N)) * (
        abs(H[0])**2 + abs(H[-1])**2 + 2*np.sum(abs(H[1:-1])**2)
    )
    seen = []
    reference_clean = None

    for j, p_lo in enumerate((1e-3, 20e-3)):
        lo = OpticalSignal(np.full(grid.N, math.sqrt(p_lo), dtype=complex), grid)
        gain = r*z*math.sqrt(p0*p_lo)
        noise = ReceiverNoise(
            shot_noise=True,
            thermal_noise_density_a_per_sqrt_hz=ith,
            seed=2026+j,
        )
        clean = CoherentReceiver(M, rate, **components).receive(
            signal, lo, reference_gain=gain, return_trace=True
        )
        noisy = CoherentReceiver(M, rate, receiver_noise=noise, **components).receive(
            signal, lo, reference_gain=gain, return_trace=True
        )
        if reference_clean is None:
            reference_clean = clean.normalized.samples
        else:
            np.testing.assert_allclose(clean.normalized.samples, reference_clean,
                                       atol=1e-11, rtol=1e-10)
        grid_pos = clean.normalized.times_s * grid.fs
        np.testing.assert_allclose(grid_pos, np.rint(grid_pos), atol=1e-8)
        indexes = np.rint(grid_pos).astype(int)
        variance = noise.statistics(
            signal, lo, responsivity=r
        ).voltage_variance(transimpedance_ohm=z, lpf=filt)[indexes] / gain**2
        shot_var = q*r*(p_lo+np.mean(signal.power))*B/(r**2*p0*p_lo)
        thermal_var = ith**2*B/(r**2*p0*p_lo)
        assert abs(np.mean(variance)/(shot_var+thermal_var)-1) < 0.001

        semi = analyzer.semi_analytical(
            noiseless=clean.normalized, transmitted_bits=bits,
            variance_i=variance, variance_q=variance,
        ).ber
        mc = analyzer.monte_carlo(
            received=noisy.normalized, transmitted_bits=bits
        )
        approximate_standard_error = math.sqrt(semi*(1-semi)/len(bits.bits))
        assert abs(mc.ber-semi) < 6*approximate_standard_error
        assert mc.bit_errors > 0
        seen.append((semi, shot_var, thermal_var))

    (low_ber, low_shot, low_thermal), (high_ber, high_shot, high_thermal) = seen
    assert high_ber < low_ber
    np.testing.assert_allclose(high_shot, low_shot, rtol=1e-3)
    np.testing.assert_allclose(low_thermal/high_thermal, 20, rtol=1e-12)
