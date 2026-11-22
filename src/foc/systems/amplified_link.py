"""Composition of passive fiber spans and lumped EDFAs for linear link studies.

The system manages *two different* optical-noise representations:
- statistical: an independent flat-band ASE PSD is propagated and accumulated;
- sampled: the complex field already contains the sampled ASE realizations.

No nonlinear signal-ASE interactions, fiber dispersion or spectral filtering
are present in this first link model. Amplifiers are attached to *span ends*.
"""

from dataclasses import dataclass
import math
from typing import Literal, Sequence

from ..components.edfa import EDFA, EDFAOutput
from ..components.fiber_span import FiberSpan
from ..core.jones import JonesOpticalSignal
from ..core.optical_noise import OpticalNoise
from ..core.spectral_noise import SpectralOpticalNoise, OpticalNoiseLike
from ..core.signals import OpticalSignal


@dataclass(frozen=True)
class LinkPoint:
    """Summary at a launch, fiber output or amplifier output.

    ``field_power_w`` is **signal-only** in statistical mode, and includes
    sampled in-band ASE in sampled mode. OSNR is available only in the
    statistical representation; it uses both ASE polarizations in 12.5 GHz.
    """

    distance_km: float
    span_index: int  # zero only at launch
    location: Literal["launch", "fiber_output", "edfa_output"]
    field_power_w: float
    ase_psd_per_pol_w_per_hz: float | None
    osnr_db: float | None


@dataclass(frozen=True, eq=False)
class AmplifiedLinkResult:
    """Final amplified field/noise and compact, waveform-free link trace."""

    output: EDFAOutput
    points: tuple[LinkPoint, ...]
    total_length_km: float

    @property
    def signal(self) -> OpticalSignal | JonesOpticalSignal:
        return self.output.signal

    @property
    def noise(self) -> OpticalNoise | None:
        return self.output.noise


class AmplifiedLink:
    """A sequence of ``FiberSpan -> EDFA`` stages.

    Every span has an EDFA at its *output*. For the usual loss-compensated
    chain set ``edfa.gain_db = span.loss_db``. Alternatively, non-compensated
    spans and different per-stage NF/gain can be studied.

    All EDFAs must use compatible flat ASE bands. In statistical mode an
    optional upstream ``noise`` is allowed. In sampled mode any upstream
    optical noise must already be in ``signal``; giving separate PSD noise is
    rejected to prevent an ambiguous double representation.
    """

    def __init__(self, spans: Sequence[FiberSpan], amplifiers: Sequence[EDFA]) -> None:
        self.spans = tuple(spans)
        self.amplifiers = tuple(amplifiers)
        if not self.spans or len(self.spans) != len(self.amplifiers):
            raise ValueError("spans and amplifiers must have equal nonzero length.")
        if any(not isinstance(span, FiberSpan) for span in self.spans):
            raise TypeError("Every span must be FiberSpan.")
        if any(not isinstance(amp, EDFA) for amp in self.amplifiers):
            raise TypeError("Every amplifier must be EDFA.")

    @property
    def total_length_km(self) -> float:
        return sum(span.length_km for span in self.spans)

    def run(
        self, signal: OpticalSignal | JonesOpticalSignal, *,
        noise: OpticalNoiseLike | None = None,
        mode: Literal["statistical", "sampled"] = "statistical",
    ) -> AmplifiedLinkResult:
        """Run the chain and retain compact launch/pre-EDFA/post-EDFA summaries."""
        if not isinstance(signal, (OpticalSignal, JonesOpticalSignal)):
            raise TypeError("signal must be OpticalSignal or JonesOpticalSignal.")
        if mode not in ("statistical", "sampled"):
            raise ValueError("mode must be 'statistical' or 'sampled'.")
        if noise is not None and not isinstance(noise, (OpticalNoise, SpectralOpticalNoise)):
            raise TypeError("noise must be OpticalNoise, SpectralOpticalNoise or None.")
        if mode == "sampled" and noise is not None:
            raise ValueError("Sampled mode requires upstream ASE in the sampled field, not a separate PSD.")

        def point(
            distance: float, index: int, where: Literal["launch", "fiber_output", "edfa_output"],
            field: OpticalSignal | JonesOpticalSignal, spectrum: OpticalNoiseLike | None,
        ) -> LinkPoint:
            psd = None if spectrum is None else (spectrum.psd_per_pol_w_per_hz
                if isinstance(spectrum, OpticalNoise) else float(spectrum.psd_per_pol([0.0])[0]))
            osnr = None
            if mode == "statistical" and spectrum is not None and field.average_power > 0:
                linear = spectrum.osnr(field.average_power)
                osnr = 10.0 * math.log10(linear) if linear > 0 else -math.inf
            return LinkPoint(distance, index, where, field.average_power, psd, osnr)

        current_field = signal
        current_noise = noise
        traveled = 0.0
        trace = [point(0.0, 0, "launch", current_field, current_noise)]
        last: EDFAOutput | None = None
        for index, (span, amplifier) in enumerate(zip(self.spans, self.amplifiers), start=1):
            fiber_out = span.propagate(current_field, noise=current_noise)
            traveled += span.length_km
            trace.append(point(traveled, index, "fiber_output", fiber_out.signal, fiber_out.noise))
            last = amplifier.amplify(fiber_out.signal, noise=fiber_out.noise, mode=mode)
            trace.append(point(traveled, index, "edfa_output", last.signal, last.noise))
            current_field, current_noise = last.signal, last.noise
        assert last is not None
        return AmplifiedLinkResult(last, tuple(trace), traveled)
