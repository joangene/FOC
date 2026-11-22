"""Tests for random, PRBS, binary and QAM-label De Bruijn sources."""

import numpy as np
import pytest

from foc import BitGenerator, BitSignal, QAMMapper


def test_output_type_length_values_and_dtype():
    signal = BitGenerator(seed=19).generate(4096)
    assert isinstance(signal, BitSignal)
    assert signal.bits.shape == (4096,)
    assert signal.bits.dtype == np.uint8
    assert set(np.unique(signal.bits)) == {0, 1}
    assert signal.bit_rate is None


def test_identical_seed_reproduces_stream():
    x = BitGenerator(seed=2026).generate(8192)
    y = BitGenerator(seed=2026).generate(8192)
    np.testing.assert_array_equal(x.bits, y.bits)


def test_distinct_seeds_not_equal_for_long_sequences():
    x = BitGenerator(seed=5).generate(4096)
    y = BitGenerator(seed=6).generate(4096)
    assert not np.array_equal(x.bits, y.bits)


def test_consecutive_calls_advance_rng_state():
    g = BitGenerator(seed=12)
    a = g.generate(123)
    b = g.generate(456)
    single = BitGenerator(seed=12).generate(579)
    np.testing.assert_array_equal(np.concatenate([a.bits, b.bits]), single.bits)


def test_optional_bit_rate_is_metadata():
    a = BitGenerator(seed=0).generate(512, bit_rate=128e9)
    b = BitGenerator(seed=0).generate(512)
    np.testing.assert_array_equal(a.bits, b.bits)
    assert a.bit_rate == 128e9
    assert b.bit_rate is None


def test_local_rng_does_not_advance_legacy_global_state():
    np.random.seed(123)
    control = np.random.randint(0, 1000, 10)
    np.random.seed(123)
    BitGenerator(seed=99).generate(1_000)
    actual = np.random.randint(0, 1000, 10)
    np.testing.assert_array_equal(actual, control)


@pytest.mark.parametrize('n_bits', [0, -1, 1.5, '100', True])
def test_invalid_length(n_bits):
    with pytest.raises((TypeError, ValueError)):
        BitGenerator(seed=0).generate(n_bits)


@pytest.mark.parametrize('seed', [-1, 2.5, '42', True])
def test_invalid_seed(seed):
    with pytest.raises((TypeError, ValueError)):
        BitGenerator(seed=seed)


@pytest.mark.parametrize('rate', [0, -3e9, np.inf, '40e9'])
def test_invalid_optional_bit_rate(rate):
    with pytest.raises((TypeError, ValueError)):
        BitGenerator(seed=0).generate(32, bit_rate=rate)


def test_balance_in_large_sequence():
    bits = BitGenerator(seed=2026).generate(1 << 16).bits
    fraction_ones = np.mean(bits)
    assert abs(fraction_ones - 0.5) < 0.02


@pytest.mark.parametrize('order', list(range(1, 13)))
def test_prbs_full_period_and_missing_zero_word(order):
    source = BitGenerator(mode='prbs', order=order, seed=1)
    assert source.period == (1 << order) - 1
    cycle = source.generate(source.period).bits
    np.testing.assert_array_equal(cycle, source.generate(source.period).bits)
    patterns = {
        tuple(cycle[(i + j) % len(cycle)] for j in range(order))
        for i in range(len(cycle))
    }
    assert len(patterns) == source.period
    assert (0,) * order not in patterns


@pytest.mark.parametrize('order', list(range(1, 11)))
@pytest.mark.parametrize('seed_index', [1, 2, 3])
def test_debruijn_cyclic_coverage_and_period(order, seed_index):
    seed = min(seed_index, (1 << order) - 1)
    source = BitGenerator(mode='debruijn', order=order, seed=seed)
    assert source.period == 1 << order
    cycle = source.generate(source.period).bits
    np.testing.assert_array_equal(cycle, source.generate(source.period).bits)
    patterns = {
        tuple(cycle[(i + j) % len(cycle)] for j in range(order))
        for i in range(len(cycle))
    }
    assert len(patterns) == source.period
    assert (0,) * order in patterns


@pytest.mark.parametrize('mode', ['prbs', 'debruijn'])
def test_periodic_modes_reproduce_and_preserve_chunk_boundaries(mode):
    g = BitGenerator(mode=mode, order=9, seed=111)
    a = g.generate(17, bit_rate=42e9)
    b = g.generate(1101)
    entire = BitGenerator(mode=mode, order=9, seed=111).generate(1118)
    np.testing.assert_array_equal(np.r_[a.bits, b.bits], entire.bits)
    assert a.bit_rate == 42e9


@pytest.mark.parametrize('mode', ['prbs', 'debruijn'])
@pytest.mark.parametrize('invalid_seed', [0, 128, 1000])
def test_periodic_modes_reject_invalid_seed(mode, invalid_seed):
    with pytest.raises(ValueError):
        BitGenerator(mode=mode, order=7, seed=invalid_seed)


@pytest.mark.parametrize('bad_mode', ['PRBS', 'DB_KN', '', 3, None])
def test_invalid_mode(bad_mode):
    with pytest.raises(ValueError):
        BitGenerator(mode=bad_mode)


@pytest.mark.parametrize('bad_order', [0, 31, True, 4.5, '7'])
def test_invalid_order(bad_order):
    with pytest.raises((TypeError, ValueError)):
        BitGenerator(mode='debruijn', order=bad_order)


def test_legacy_default_remains_random():
    a = BitGenerator(seed=31).generate(2048)
    b = BitGenerator(seed=31, mode='random', order=12).generate(2048)
    np.testing.assert_array_equal(a.bits, b.bits)


@pytest.mark.parametrize(
    'bits_per_symbol,order',
    [(2, 1), (2, 2), (2, 3), (2, 4),
     (4, 1), (4, 2), (4, 3), (6, 1), (6, 2), (8, 1), (8, 2)]
)
def test_multialphabet_debruijn_complete_symbol_contexts(bits_per_symbol, order):
    alphabet_size = 1 << bits_per_symbol
    period_symbols = alphabet_size**order
    g = BitGenerator(mode='debruijn', order=order, bits_per_symbol=bits_per_symbol)
    assert g.period_symbols == period_symbols
    assert g.period == period_symbols * bits_per_symbol
    cycle = g.generate(g.period).bits
    np.testing.assert_array_equal(cycle, g.generate(g.period).bits)
    words = cycle.reshape(-1, bits_per_symbol)
    symbols = words @ (1 << np.arange(bits_per_symbol - 1, -1, -1))
    windows = np.stack([np.roll(symbols, -i) for i in range(order)], axis=1)
    encoding = windows @ (alphabet_size ** np.arange(order))
    np.testing.assert_array_equal(np.sort(encoding), np.arange(period_symbols))
    values, counts = np.unique(symbols, return_counts=True)
    np.testing.assert_array_equal(values, np.arange(alphabet_size))
    np.testing.assert_array_equal(counts, np.full(alphabet_size, alphabet_size**(order - 1)))


def test_multialphabet_symbol_seed_sets_cyclic_phase():
    g0 = BitGenerator(mode='debruijn', order=3, bits_per_symbol=4, seed=0)
    a = g0.generate(g0.period).bits
    g3 = BitGenerator(mode='debruijn', order=3, bits_per_symbol=4, seed=3)
    b = g3.generate(g3.period).bits
    np.testing.assert_array_equal(b, np.roll(a, -12))
    g_over = BitGenerator(mode='debruijn', order=3, bits_per_symbol=4, seed=3 + 16**3)
    np.testing.assert_array_equal(b, g_over.generate(g_over.period).bits)


def test_multialphabet_generate_can_split_inside_symbol_word():
    a = BitGenerator(mode='debruijn', order=3, bits_per_symbol=4, seed=2)
    chunks = [a.generate(length).bits for length in (1, 17, 5, 220, 31)]
    b = BitGenerator(mode='debruijn', order=3, bits_per_symbol=4, seed=2)
    np.testing.assert_array_equal(np.concatenate(chunks), b.generate(sum(map(len, chunks))).bits)


def test_multialphabet_preserves_metadata_and_qam_mapper_gray_labels():
    g = BitGenerator(mode='debruijn', order=3, bits_per_symbol=4)
    bits = g.generate(g.period, bit_rate=40e9)
    mapped = QAMMapper(16, 10e9).map(bits)
    assert mapped.symbols.size == 16**3
    assert len(set(mapped.symbols)) == 16
    triples = set(zip(mapped.symbols, np.roll(mapped.symbols, 1), np.roll(mapped.symbols, 2)))
    assert len(triples) == 16**3


@pytest.mark.parametrize('bits_per_symbol', [0, 17, 2.5, '4', True])
def test_invalid_bits_per_symbol(bits_per_symbol):
    with pytest.raises((TypeError, ValueError)):
        BitGenerator(mode='debruijn', order=3, bits_per_symbol=bits_per_symbol)


def test_nonbinary_prbs_rejected_explicitly():
    with pytest.raises(ValueError, match='binary only'):
        BitGenerator(mode='prbs', bits_per_symbol=4, order=3)


def test_nonbinary_period_guard_before_allocation():
    with pytest.raises(ValueError, match=r'2\*\*20-symbol'):
        BitGenerator(mode='debruijn', bits_per_symbol=4, order=6)


def test_nonbinary_debruijn_phase_seed_cannot_be_negative():
    with pytest.raises(ValueError):
        BitGenerator(mode='debruijn', bits_per_symbol=4, order=3, seed=-1)
