"""Known scalar receiver amplitude correction, with no hidden phase recovery."""

import numpy as np
import pytest

from foc import AmplitudeNormalizer, BitSignal, QAMMapper, QAMDemapper, SampledSymbols


def measured(values, *, unit="V", rate=32e9):
    return SampledSymbols(values, rate, np.arange(len(values)) / rate, unit=unit)


@pytest.mark.parametrize("unit,gain", [("V", 0.55), ("A", 0.0005), ("normalized", 0.82)])
def test_preserves_samples_and_metadata_while_normalizing(unit, gain):
    symbols = np.array([-1-1j, -1/3+1j, 1/3-1j/3, 1+1j])
    incoming = measured(gain * symbols, unit=unit)
    output = AmplitudeNormalizer().normalize(incoming, reference_gain=gain)
    np.testing.assert_allclose(output.samples, symbols, atol=1e-14)
    np.testing.assert_array_equal(output.times_s, incoming.times_s)
    assert output.symbol_rate == incoming.symbol_rate
    assert output.unit == "normalized" and incoming.unit == unit
    np.testing.assert_array_equal(incoming.samples, gain * symbols)
    assert not output.samples.flags.writeable and not output.times_s.flags.writeable


def test_full_chain_gray_mapping_recovered_with_known_real_gain():
    source = BitSignal([0,0,0,0, 0,1,1,0, 1,1,0,1, 1,0,1,1], 128e9)
    original = QAMMapper(16, 32e9).map(source)
    output = AmplitudeNormalizer().normalize(measured(0.55 * original.symbols),
                                             reference_gain=0.55)
    np.testing.assert_array_equal(QAMDemapper(16,32e9).demap(output).bits, source.bits)


def test_normalization_cannot_remove_constant_carrier_phase():
    symbols = np.array([1+1j, -1+1j, -1-1j, 1-1j])
    phase = 0.35
    received = measured(0.55 * np.exp(1j * phase) * symbols)
    output = AmplitudeNormalizer().normalize(received, reference_gain=0.55)
    np.testing.assert_allclose(output.samples, np.exp(1j * phase) * symbols)
    assert not np.allclose(output.samples, symbols)


def test_wrong_reference_gain_is_not_estimated_or_auto_corrected():
    original = np.array([1+1j, -1-1j, 1/3-1j/3])
    incoming = measured(0.6 * original)
    output = AmplitudeNormalizer().normalize(incoming, reference_gain=0.3)
    np.testing.assert_allclose(output.samples, 2.0 * original)


@pytest.mark.parametrize("bad", [0, -1.0, np.nan, np.inf, -np.inf])
def test_bad_reference_gain_value(bad):
    with pytest.raises(ValueError, match="reference_gain"):
        AmplitudeNormalizer().normalize(measured([1+1j]), reference_gain=bad)


@pytest.mark.parametrize("bad", [None, True, False, "0.5", [0.5], 0.5j, 0.5+0j])
def test_bad_reference_gain_type(bad):
    with pytest.raises(TypeError, match="reference_gain"):
        AmplitudeNormalizer().normalize(measured([1+1j]), reference_gain=bad)


def test_missing_gain_and_wrong_input_are_rejected():
    normalizer = AmplitudeNormalizer()
    with pytest.raises(TypeError, match="reference_gain"):
        normalizer.normalize(measured([1+1j]))
    with pytest.raises(TypeError, match="SampledSymbols"):
        normalizer.normalize([1+1j], reference_gain=1)


def test_overflow_to_nonfinite_normalized_sample_is_rejected():
    with pytest.raises(ValueError, match="nonfinite"):
        AmplitudeNormalizer().normalize(measured([1+1j]), reference_gain=1e-320)
