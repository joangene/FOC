"""Ensure reorganised public imports resolve to the original implementations."""
import foc
from foc.core import SimulationGrid, OpticalSignal, SampledSymbols
from foc.components import PulseShaper, IQModulator, ADC, ElectricalLowPassFilter, SymbolSampler, AmplitudeNormalizer, QAMDemapper
from foc.systems import Transmitter, CoherentReceiver, ReceptionTrace
from foc.instruments import OSA, ConstellationAnalyzer, EyeDiagram, BERAnalyzer, BERResult

def test_public_exports():
    assert foc.SimulationGrid is SimulationGrid
    assert foc.OpticalSignal is OpticalSignal
    assert foc.PulseShaper is PulseShaper
    assert foc.IQModulator is IQModulator
    assert foc.ADC is ADC
    assert foc.ElectricalLowPassFilter is ElectricalLowPassFilter
    assert foc.SymbolSampler is SymbolSampler
    assert foc.AmplitudeNormalizer is AmplitudeNormalizer
    assert foc.QAMDemapper is QAMDemapper
    assert foc.SampledSymbols is SampledSymbols
    assert foc.Transmitter is Transmitter
    assert foc.CoherentReceiver is CoherentReceiver
    assert foc.ReceptionTrace is ReceptionTrace
    assert foc.OSA is OSA
    assert foc.ConstellationAnalyzer is ConstellationAnalyzer
    assert foc.EyeDiagram is EyeDiagram
    assert foc.BERAnalyzer is BERAnalyzer
    assert foc.BERResult is BERResult
