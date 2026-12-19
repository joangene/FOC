"""FOC — Fiber-Optic Communications Simulator.

Single-polarization models with a compatible dual-polarization signal type.

All public types are also accessible from `foc.core`, `foc.components`,
`foc.systems`, and `foc.instruments`.
"""
from .core import SimulationGrid, BitSignal, SymbolSignal, SampledSymbols, ElectricalSignal, OpticalSignal, JonesOpticalSignal, OpticalNoise, SpectralOpticalNoise, OpticalTransfer
from .components import (BitGenerator, QAMMapper, PulseShaper, DigitalScaler,
                         Predistorter, DAC, ADC, RFDriver, Laser, EDFA, EDFAOutput, FiberSpan, FiberSpanOutput, ChromaticDispersion, NonlinearFiber, CDCompensator, MatchedFilter, FrequencyOffsetRecovery, FrequencyOffsetResult, CarrierPhaseRecovery, CarrierPhaseResult, IQModulator, CoherentFrontend, ReceiverNoise, ReceiverNoiseStatistics, TIA, ElectricalLowPassFilter, OpticalFilter, OpticalFilterOutput, SymbolSampler, AmplitudeNormalizer, QAMDemapper)
from .components import OpticalSplitter, PolarizationBeamCombiner, PolarizationBeamSplitter
from .systems import Transmitter, TransmissionTrace, CoherentReceiver, ReceptionTrace, AmplifiedLink, AmplifiedLinkResult, LinkPoint
from .instruments import (OSA, OpticalSpectrum, ConstellationAnalyzer,
                          ConstellationResult, EyeDiagram, EyeResult, IQEyeResult,
                          BERAnalyzer, BERResult, DecisionOptimizer, DecisionOptimizationResult, NoiseBudgetAnalyzer, NoiseBudget, GNModel, GNLinkAnalyzer, GNLinkResult)

__all__ = [
    "OpticalSplitter", "PolarizationBeamCombiner", "PolarizationBeamSplitter",
    "SimulationGrid", "BitSignal", "SymbolSignal", "ElectricalSignal", "OpticalSignal", "JonesOpticalSignal", "OpticalNoise", "SpectralOpticalNoise", "OpticalTransfer",
    "SampledSymbols", "BitGenerator", "QAMMapper", "PulseShaper", "DigitalScaler", "Predistorter",
    "DAC", "ADC", "RFDriver", "Laser", "EDFA", "EDFAOutput", "FiberSpan", "FiberSpanOutput", "ChromaticDispersion", "NonlinearFiber", "CDCompensator", "MatchedFilter", "FrequencyOffsetRecovery", "FrequencyOffsetResult", "CarrierPhaseRecovery", "CarrierPhaseResult", "IQModulator", "CoherentFrontend", "ReceiverNoise", "ReceiverNoiseStatistics", "TIA", "ElectricalLowPassFilter", "OpticalFilter", "OpticalFilterOutput", "SymbolSampler", "AmplitudeNormalizer", "QAMDemapper", "Transmitter", "TransmissionTrace", "CoherentReceiver", "ReceptionTrace", "AmplifiedLink", "AmplifiedLinkResult", "LinkPoint",
    "OSA", "OpticalSpectrum", "ConstellationAnalyzer", "ConstellationResult",
    "EyeDiagram", "EyeResult", "IQEyeResult", "BERAnalyzer", "BERResult", "DecisionOptimizer", "DecisionOptimizationResult", "NoiseBudgetAnalyzer", "NoiseBudget", "GNModel", "GNLinkAnalyzer", "GNLinkResult",
]
