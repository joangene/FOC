"""QAM mapping, Gray-label, physical range and metadata validation."""

import itertools

import numpy as np
import pytest

from foc import BitGenerator, BitSignal, QAMMapper, SymbolSignal


def all_bit_words(m):
    return np.asarray(list(itertools.product([0, 1], repeat=m)), dtype=np.uint8)


@pytest.mark.parametrize("M", [4, 16, 64, 256, 1024, 4096])
def test_generic_constellation_range_uniqueness_and_energy(M):
    mapper = QAMMapper(M=M, symbol_rate=32e9)
    output = mapper.map(BitSignal(all_bit_words(mapper.bits_per_symbol).flatten()))
    assert isinstance(output, SymbolSignal)
    assert output.symbols.size == M
    assert output.symbol_rate == 32e9
    assert len(np.unique(output.symbols)) == M
    np.testing.assert_allclose(np.max(np.abs(output.symbols.real)), 1, atol=1e-14)
    np.testing.assert_allclose(np.max(np.abs(output.symbols.imag)), 1, atol=1e-14)
    assert np.isclose(np.mean(output.symbols), 0, atol=1e-14)
    np.testing.assert_allclose(np.mean(np.abs(output.symbols)**2),
                               mapper.mean_symbol_energy, atol=1e-13)
    np.testing.assert_allclose(mapper.mean_symbol_energy,
                               2*(mapper.levels_per_axis+1)/(3*(mapper.levels_per_axis-1)))


@pytest.mark.parametrize("M", [4, 16, 64, 256, 1024])
def test_nearest_neighbours_differ_by_one_gray_bit(M):
    mapper = QAMMapper(M, 32e9)
    words = all_bit_words(mapper.bits_per_symbol)
    symbols = mapper.map(BitSignal(words.flatten())).symbols
    separation = 2 / mapper.normalization
    distances = np.abs(symbols[:, None] - symbols[None, :])
    mask = np.triu(np.isclose(distances, separation, atol=1e-12), 1)
    pairs = np.argwhere(mask)
    assert len(pairs) == 2*mapper.levels_per_axis*(mapper.levels_per_axis-1)
    for i, j in pairs:
        assert np.count_nonzero(words[i] != words[j]) == 1


def test_16qam_known_gray_axis_labelling():
    mapper = QAMMapper(M=16, symbol_rate=32e9)
    codes = ["00", "01", "11", "10"]
    for i, ibits in enumerate(codes):
        for j, qbits in enumerate(codes):
            b = BitSignal(np.array(list(map(int, ibits + qbits)), dtype=np.uint8))
            sym = mapper.map(b).symbols[0]
            np.testing.assert_allclose(sym, (2*i-3)/3 + 1j*(2*j-3)/3)


def test_qpsk_bits_explicit_and_energy_not_normalized_to_one():
    bits = BitSignal([0, 0, 0, 1, 1, 1, 1, 0])
    mapper = QAMMapper(M=4, symbol_rate=10e9)
    actual = mapper.map(bits).symbols
    np.testing.assert_allclose(actual, [-1-1j, -1+1j, 1+1j, 1-1j])
    assert mapper.mean_symbol_energy == 2


def test_256qam_step_and_endpoints():
    mapper = QAMMapper(256, 32e9)
    # All I values with constant Q label, in ascending amplitude order.
    all_words = all_bit_words(mapper.bits_per_symbol)
    mapped = mapper.map(BitSignal(all_words.ravel())).symbols
    i_levels = np.sort(np.unique(mapped.real))
    np.testing.assert_allclose(i_levels, np.linspace(-1, 1, 16), atol=1e-14)


def test_integration_with_generator_and_bit_rate():
    M, Rs = 256, 32e9
    bits = BitGenerator(seed=12).generate(8000, bit_rate=Rs*8)
    syms = QAMMapper(M, Rs).map(bits)
    assert syms.symbols.size == 1000
    assert np.max(np.abs(syms.symbols.real)) <= 1
    assert np.max(np.abs(syms.symbols.imag)) <= 1


def test_rate_and_grid_independence():
    mapper = QAMMapper(256, 64e9)
    syms = mapper.map(BitSignal([0]*8))
    assert len(syms.symbols) == 1
    assert not hasattr(mapper, "grid")


@pytest.mark.parametrize("M", [1, 2, 8, 32, 36, 256.0, 3, True, 4**32, -16])
def test_invalid_M(M):
    with pytest.raises((TypeError, ValueError)):
        QAMMapper(M=M, symbol_rate=32e9)


@pytest.mark.parametrize("rate", [0, -1, np.nan, np.inf, "32e9", True])
def test_invalid_symbol_rate(rate):
    with pytest.raises((TypeError, ValueError)):
        QAMMapper(M=16, symbol_rate=rate)


def test_reject_incomplete_last_symbol():
    with pytest.raises(ValueError, match="divisible"):
        QAMMapper(16, 32e9).map(BitSignal([0, 1, 0, 1, 1]))


def test_reject_inconsistent_bit_rate():
    with pytest.raises(ValueError, match="bit_rate"):
        QAMMapper(16, 32e9).map(BitSignal([0, 1, 1, 0], bit_rate=32e9))


def test_reject_wrong_input_type():
    with pytest.raises(TypeError):
        QAMMapper(16, 32e9).map(np.array([0, 0, 0, 0]))


def test_symbol_energy_is_not_forced_to_one():
    mapper = QAMMapper(16, 32e9)
    one = mapper.map(BitSignal([0, 0, 0, 0])).symbols
    np.testing.assert_allclose(one, [-1-1j])
    np.testing.assert_allclose(np.abs(one)**2, [2])
    assert mapper.mean_symbol_energy == pytest.approx(10/9)


def test_sample_stream_partition_invariant():
    mapper = QAMMapper(64, 32e9)
    source = BitGenerator(seed=113)
    a = mapper.map(source.generate(6*40))
    b = mapper.map(source.generate(6*60))
    one = mapper.map(BitGenerator(seed=113).generate(6*100))
    np.testing.assert_array_equal(np.r_[a.symbols, b.symbols], one.symbols)
