"""Simple single-polarization coherent receiver composed of public blocks.

This system has no implicit noise source, matched filter, carrier recovery,
clock recovery, equalization or gain estimation. Optional receiver shot/thermal
noise can be injected after balanced photodetection and before the TIA.
An optional *electrical*
low-pass filter can be placed on each branch before its ADC. Its parameters describe
an ideal *known-reference* receiver; a later digital coherent receiver will
add the corresponding estimation and filtering components explicitly.
"""

from dataclasses import dataclass
import math

from ..core.signals import BitSignal, ElectricalSignal, OpticalSignal, SampledSymbols, SymbolSignal
from ..components.coherent_frontend import CoherentFrontend
from ..components.receiver_noise import ReceiverNoise
from ..components.tia import TIA
from ..components.electrical_low_pass_filter import ElectricalLowPassFilter
from ..components.adc import ADC
from ..components.symbol_sampler import SymbolSampler
from ..components.amplitude_normalizer import AmplitudeNormalizer
from ..components.qam_demapper import QAMDemapper


@dataclass(frozen=True, eq=False)
class AcquisitionTrace:
    """Physical receiver snapshots through the ADC, before DSP and sampling."""

    signal: OpticalSignal
    lo: OpticalSignal
    current_i: ElectricalSignal
    current_q: ElectricalSignal
    voltage_i: ElectricalSignal
    voltage_q: ElectricalSignal
    filtered_i: ElectricalSignal
    filtered_q: ElectricalSignal
    adc_i: ElectricalSignal
    adc_q: ElectricalSignal


@dataclass(frozen=True, eq=False)
class ReceptionTrace(AcquisitionTrace):
    """Immutable snapshots of the receiver's stage outputs.

    Optical inputs and all intermediate signals are immutable signal objects.
    `reference_gain` is the explicitly supplied positive, real amplitude gain.
    """

    sampled: SampledSymbols
    normalized: SampledSymbols
    decided: SymbolSignal
    bits: BitSignal
    reference_gain: float


class CoherentReceiver:
    """End-to-end known-reference coherent receiver.

    Parameters
    ----------
    M, symbol_rate
        Square QAM order and baud rate, shared with the transmitter.
    frontend, receiver_noise, tia_i, tia_q, lpf_i, lpf_q, adc_i, adc_q, symbol_sampler,
    amplitude_normalizer, qam_demapper
        Optional public component instances; defaults are ideal/noiseless
        CoherentFrontend(), TIA(500), ideal ADC and zero-phase SymbolSampler.
        Separate I/Q objects allow controlled physical asymmetries.
        Receiver noise defaults to None, preserving the original noiseless
        behavior. When supplied, independent I/Q shot and thermal current
        noise is added after balanced photodetection, before TIA and LPF.
        ``lpf_i`` and ``lpf_q`` default to None (no filtering), preserving
        the original receiver. When supplied, they act on the TIA voltage
        before the ADC. They implement an ideal zero-phase sampled low-pass,
        not a causal analog anti-alias filter; choose a simulation grid
        that resolves any unwanted electrical beat before filtering.

    Trace stages
        ``voltage_i/q`` are raw TIA outputs, ``filtered_i/q`` are signals
        after the optional LPF (the very same objects when the filter is
        absent), and ``adc_i/q`` are the ADC voltage-equivalent outputs.

    receive(signal, lo, *, reference_gain, return_trace=False, max_symbols=None)
        `signal` and `lo` must be optical fields on equivalent grids.
        `reference_gain` is **required**: positive real volts per unit
        normalized QAM coordinate. For an ideal phase-aligned link, derive it
        from the known transmitter scaling, received field amplitude, LO
        power, responsivity and TIA gain.  No optical/bit reference is read
        from the transmitted data and no implicit normalization is applied.

    No carrier phase correction is performed: the simple model assumes TX and
    LO are aligned in phase and frequency. A nonzero offset must be handled
    by separate phase/frequency recovery components in the advanced receiver.
    """

    def __init__(
        self, M: int, symbol_rate: float, *,
        frontend: CoherentFrontend | None = None,
        receiver_noise: ReceiverNoise | None = None,
        tia_i: TIA | None = None,
        tia_q: TIA | None = None,
        lpf_i: ElectricalLowPassFilter | None = None,
        lpf_q: ElectricalLowPassFilter | None = None,
        adc_i: ADC | None = None,
        adc_q: ADC | None = None,
        symbol_sampler: SymbolSampler | None = None,
        amplitude_normalizer: AmplitudeNormalizer | None = None,
        qam_demapper: QAMDemapper | None = None,
    ) -> None:
        self.qam_demapper = self._component(
            qam_demapper, QAMDemapper, "qam_demapper", QAMDemapper(M, symbol_rate)
        )
        if self.qam_demapper.M != M or not math.isclose(
            self.qam_demapper.symbol_rate, symbol_rate, rel_tol=1e-10
        ):
            raise ValueError("qam_demapper M and symbol_rate must match the receiver.")
        self.symbol_sampler = self._component(
            symbol_sampler, SymbolSampler, "symbol_sampler", SymbolSampler(symbol_rate)
        )
        if not math.isclose(self.symbol_sampler.symbol_rate, symbol_rate, rel_tol=1e-10):
            raise ValueError("symbol_sampler symbol_rate must match the receiver.")
        self.amplitude_normalizer = self._component(
            amplitude_normalizer, AmplitudeNormalizer, "amplitude_normalizer", AmplitudeNormalizer()
        )
        self.frontend = self._component(frontend, CoherentFrontend, "frontend", CoherentFrontend())
        self.receiver_noise = self._component(
            receiver_noise, ReceiverNoise, "receiver_noise", None
        )
        self.tia_i = self._component(tia_i, TIA, "tia_i", TIA())
        self.tia_q = self._component(tia_q, TIA, "tia_q", TIA())
        self.lpf_i = self._component(lpf_i, ElectricalLowPassFilter, "lpf_i", None)
        self.lpf_q = self._component(lpf_q, ElectricalLowPassFilter, "lpf_q", None)
        self.adc_i = self._component(adc_i, ADC, "adc_i", ADC())
        self.adc_q = self._component(adc_q, ADC, "adc_q", ADC())

    @staticmethod
    def _component(value, type_, name, default):
        if value is None:
            return default
        if not isinstance(value, type_):
            raise TypeError(f"{name} must be a {type_.__name__} or None.")
        return value

    @property
    def M(self) -> int:
        return self.qam_demapper.M

    @property
    def symbol_rate(self) -> float:
        return self.qam_demapper.symbol_rate

    @property
    def bit_rate(self) -> float:
        return self.symbol_rate * self.qam_demapper.bits_per_symbol

    def acquire(self, signal: OpticalSignal, lo: OpticalSignal) -> AcquisitionTrace:
        """Stop after the ADC for external CD compensation and matched filtering."""
        current_i, current_q = self.frontend.detect(signal, lo)
        if self.receiver_noise is not None:
            noise_i, noise_q = self.receiver_noise.generate(
                signal, lo, responsivity=self.frontend.responsivity
            )
            current_i = ElectricalSignal(current_i.samples + noise_i.samples, signal.grid, unit="A")
            current_q = ElectricalSignal(current_q.samples + noise_q.samples, signal.grid, unit="A")
        voltage_i = self.tia_i.amplify(current_i)
        voltage_q = self.tia_q.amplify(current_q)
        filtered_i = voltage_i if self.lpf_i is None else self.lpf_i.filter(voltage_i)
        filtered_q = voltage_q if self.lpf_q is None else self.lpf_q.filter(voltage_q)
        adc_i = self.adc_i.convert(filtered_i)
        adc_q = self.adc_q.convert(filtered_q)
        return AcquisitionTrace(
            signal=signal, lo=lo, current_i=current_i, current_q=current_q,
            voltage_i=voltage_i, voltage_q=voltage_q,
            filtered_i=filtered_i, filtered_q=filtered_q,
            adc_i=adc_i, adc_q=adc_q,
        )

    def receive(self, signal: OpticalSignal, lo: OpticalSignal, *, reference_gain: float,
                return_trace: bool = False, max_symbols: int | None = None) -> BitSignal | ReceptionTrace:
        """Return recovered Gray bits, or a complete trace for inspection."""
        if not isinstance(return_trace, bool):
            raise TypeError("return_trace must be a bool.")
        # Validate the physical calibration before running any components.
        gain = self.amplitude_normalizer._gain(reference_gain)
        acq = self.acquire(signal, lo)
        sampled = self.symbol_sampler.sample(acq.adc_i, acq.adc_q, max_symbols=max_symbols)
        normalized = self.amplitude_normalizer.normalize(sampled, reference_gain=gain)
        recovered_bits = self.qam_demapper.demap(normalized)
        if not return_trace:
            return recovered_bits
        decided = self.qam_demapper.decide(normalized)
        return ReceptionTrace(
            signal=signal, lo=lo, current_i=acq.current_i, current_q=acq.current_q,
            voltage_i=acq.voltage_i, voltage_q=acq.voltage_q,
            filtered_i=acq.filtered_i, filtered_q=acq.filtered_q,
            adc_i=acq.adc_i, adc_q=acq.adc_q,
            sampled=sampled, normalized=normalized, decided=decided,
            bits=recovered_bits, reference_gain=gain,
        )
