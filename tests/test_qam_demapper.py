"""Unit-normalized hard decisions and exact inverse Gray labels."""

import itertools

import numpy as np
import pytest

from foc import BitSignal, QAMMapper, QAMDemapper, SampledSymbols, SymbolSignal


def normalized(symbols, *, unit="normalized", symbol_rate=32e9):
    return SampledSymbols(np.asarray(symbols, dtype=complex), symbol_rate,
                          np.arange(len(symbols)) / symbol_rate, unit=unit)


@pytest.mark.parametrize("M", [4, 16, 64, 256, 1024, 4096])
def test_all_constellation_words_round_trip_gray(M):
    bps = M.bit_length() - 1
    words = np.asarray(list(itertools.product((0, 1), repeat=bps)), dtype=np.uint8)
    source = BitSignal(words.ravel(), 32e9 * bps)
    symbols = QAMMapper(M, 32e9).map(source)
    demapper = QAMDemapper(M, 32e9)
    recovered = demapper.demap(normalized(symbols.symbols))
    decided = demapper.decide(normalized(symbols.symbols))
    np.testing.assert_array_equal(recovered.bits, source.bits)
    np.testing.assert_allclose(decided.symbols, symbols.symbols, atol=1e-14)
    assert recovered.bit_rate == 32e9 * bps
    assert decided.symbol_rate == 32e9
    assert not recovered.bits.flags.writeable and not decided.symbols.flags.writeable


def test_known_16qam_gray_labels_and_axis_order():
    dm = QAMDemapper(16, 32e9)
    points = [-1-1j, (-1/3)+(-1/3)*1j, (1/3)+(1/3)*1j, 1+1j]
    expected = np.array([0,0,0,0, 0,1,0,1, 1,1,1,1, 1,0,1,0], dtype=np.uint8)
    np.testing.assert_array_equal(dm.demap(normalized(points)).bits, expected)


def test_nearest_decisions_and_saturation_without_modifying_samples():
    reference = np.array([-1-1j, -1/3+1j/3, 1/3-1j/3, 1+1j])
    observed = reference + np.array([-.1-.1j, .04-.04j, .02+.02j, .1+.1j])
    received = normalized(observed)
    decided = QAMDemapper(16,32e9).decide(received)
    np.testing.assert_allclose(decided.symbols, reference)
    np.testing.assert_array_equal(received.samples, observed)


def test_decision_midpoint_uses_round_to_even_index():
    received = normalized([-2/3-1j])
    decided = QAMDemapper(16,32e9).decide(received)
    np.testing.assert_allclose(decided.symbols, [-1-1j])


def test_input_must_be_explicitly_normalized_and_correct_baud_rate():
    dm = QAMDemapper(16, 32e9)
    with pytest.raises(ValueError, match="normalized"):
        dm.demap(normalized([1+1j], unit="V"))
    with pytest.raises(ValueError, match="normalized"):
        dm.decide(normalized([1+1j], unit="A"))
    with pytest.raises(ValueError, match="symbol_rate"):
        dm.demap(normalized([1+1j], symbol_rate=16e9))
    with pytest.raises(TypeError, match="SampledSymbols"):
        dm.demap(SymbolSignal([1+1j], 32e9))


def test_demapper_rejects_gain_or_phase_correction_arguments():
    dm = QAMDemapper(16, 32e9)
    with pytest.raises(TypeError, match="reference_gain"):
        dm.demap(normalized([1+1j]), reference_gain=0.5)
    with pytest.raises(TypeError, match="reference_gain"):
        dm.decide(normalized([1+1j]), reference_gain=1j)
