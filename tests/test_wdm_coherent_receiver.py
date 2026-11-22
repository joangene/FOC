"""Two real optical WDM channels, LO tuning, and pre-ADC electrical selection."""

import numpy as np
import pytest

from foc import (BitGenerator, CoherentFrontend, CoherentReceiver, DigitalScaler,
                 ElectricalLowPassFilter, Laser, OpticalSignal, PulseShaper,
                 SimulationGrid, Transmitter)


@pytest.fixture(scope="module")
def two_channel_wdm():
    grid = SimulationGrid(fs=256e9, N=4096)
    configs = (("A", 16, 32e9, -40e9, 0., 101),
               ("B", 64, 40e9, +40e9, -1., 202))
    traces = {}
    for name, order, symbol_rate, frequency, power_dbm, seed in configs:
        tx = Transmitter(
            grid, order, symbol_rate,
            bit_generator=BitGenerator(seed=seed),
            pulse_shaper=PulseShaper(grid, pulse="rc", roll_off=0.2,
                                     boundary="periodic"),
            digital_scaler=DigitalScaler(mode="fixed", gain=0.5),
            laser=Laser(power_dbm=power_dbm, frequency_offset_hz=frequency),
        )
        traces[name] = tx.transmit(return_trace=True)
    wdm = OpticalSignal(traces["A"].optical.samples + traces["B"].optical.samples,
                        grid)
    return grid, configs, traces, wdm


@pytest.mark.parametrize("selected", ["A", "B"])
def test_wdm_lo_tuning_and_lpf_selects_either_channel(two_channel_wdm, selected):
    grid, configs, traces, wdm = two_channel_wdm
    _, order, symbol_rate, center, power_dbm, _ = next(
        cfg for cfg in configs if cfg[0] == selected)
    lo_power_w = 0.01
    tx_power_w = 1e-3 * 10**(power_dbm/10)
    # Physics-based known real voltage gain, not a fitted constellation gain.
    reference_gain = (500 * 0.8 / 2) * np.sqrt(tx_power_w * lo_power_w) * 0.5
    lo = Laser(power_dbm=10, frequency_offset_hz=center).emit(grid)
    n = len(traces[selected].symbols.symbols)
    ideal = traces[selected].symbols.symbols

    no_filter = CoherentReceiver(order, symbol_rate,
                                 frontend=CoherentFrontend(0.8))
    filtered = CoherentReceiver(order, symbol_rate,
                                frontend=CoherentFrontend(0.8),
                                lpf_i=ElectricalLowPassFilter(28e9),
                                lpf_q=ElectricalLowPassFilter(28e9))
    raw = no_filter.receive(wdm, lo, reference_gain=reference_gain,
                            return_trace=True, max_symbols=n)
    clean = filtered.receive(wdm, lo, reference_gain=reference_gain,
                             return_trace=True, max_symbols=n)

    def evm(samples):
        return np.sqrt(np.sum(np.abs(samples-ideal)**2) /
                       np.sum(np.abs(ideal)**2))

    assert evm(raw.normalized.samples) > 0.2
    assert evm(clean.normalized.samples) < 0.02
    assert clean.filtered_i.unit == clean.filtered_q.unit == "V"
    assert clean.filtered_i is not clean.voltage_i
    assert clean.filtered_q is not clean.voltage_q
    np.testing.assert_array_equal(clean.bits.bits, traces[selected].bits.bits)

