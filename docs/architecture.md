# FOC architecture

FOC is a **Python library for academic optical-communication simulations**, not a graphical block-diagram engine. Models accept explicit signals and parameters; systems compose several models; instruments inspect signals **without changing them**. The user may also connect components manually.

## Four namespaces

| Python namespace | Role | Models | Notebook documentation |
|---|---|---|---|
| `foc.core` | Numerical infrastructure | `SimulationGrid`, signal classes | `notebooks/00_foundations.ipynb` |
| `foc.components` | Individual physical/DSP operations | QAMMapper, PulseShaper, DAC, Driver, Laser, IQModulator, CoherentFrontend, etc. | `notebooks/components/` |
| `foc.systems` | Compositions of components | Transmitter, CoherentReceiver, DPTransmitter, DPCoherentReceiver | `notebooks/systems/` |
| `foc.instruments` | Inspect signals, not process them | OSA, ConstellationAnalyzer, EyeDiagram, BERAnalyzer | `notebooks/instruments/` |

**Examples** live in `notebooks/examples/` when they are reusable simulator experiments, or in an independent research project when they have their own outputs and results. They are **not** part of the FOC engine.

## Transmitter data flow

```text
BitGenerator → QAMMapper → PulseShaper → DigitalScaler → Predistorter
                                     I/Q waveforms ↓
                                  DAC → RFDriver ─────┐
                                                      ↓
Laser ─────────────────────────────────────────→ IQModulator → OpticalSignal
```

A single `Transmitter` instance composes these same public objects; no additional physical transfer function is embedded in the wrapper. `return_trace=True` exposes intermediate signals. This is a **functional model**, not a graphical circuit simulator.

## Coherent receiver: analog detection, symbol sampling and decisions

```text
Transmitter → OpticalSignal ───────┐
                                   ├─→ CoherentFrontend → I/Q photocurrents [A]
Laser (LO) → OpticalSignal ────────┘                              │
                                                                 ↓
                                                     ReceiverNoise (optional)
                                                                 ↓
                                                           TIA → voltages [V]
                                                                 │
                                                                 ↓
                                                       LPF (optional) → filtered V
                                                                 │
                                                                 ↓
                                                           ADC → digital voltages [V]
                                                                 │
                                                                 ↓
                                                     SymbolSampler → SampledSymbols [V]
                                                                 │
                                                                 ↓
                                                  AmplitudeNormalizer → normalized symbols
                                                                 │
                                                                 ↓
                                                         QAMDemapper → Gray bits
```

The ideal 90° hybrid and balanced photodiodes are represented by `CoherentFrontend`. Optional **`ReceiverNoise`** adds independent Gaussian shot and thermal-noise currents to I and Q after ideal detection, before the `TIA`. Each branch then passes through an independent `TIA`, optional **`ElectricalLowPassFilter`**, and `ADC`. The LPF selects an ideal zero-phase rectangular response (default) or a complex fourth-order Bessel response that retains analog group delay. Both use FFT circular convolution on the periodic frame; neither substitutes for analog anti-alias hardware, and the simulation grid must already resolve the beats before filtering. `SymbolSampler` extracts a complex measured sample at each **known** symbol time; for Bessel filtering, callers must explicitly account for its delay in the sampling phase/alignment. The returned `SampledSymbols` retains timestamps and source units; no QAM decisions are performed. ASE, independent ADC sampling-rate conversion, receive matched filtering and carrier/timing recovery are not included. Refer to the component notebooks for physical conventions.

AmplitudeNormalizer divides both I/Q symbol coordinates by the same
**known positive real gain**, changing physical units to normalized
coordinates without rotating the constellation. QAMDemapper then converts
normalized `SampledSymbols` into Gray-labelled bits using nearest-neighbour
decisions and **no further calibration**. CoherentReceiver composes these
receiver blocks and can expose the photocurrent, analog voltage, filtered voltage, ADC samples,
symbol-spaced voltage samples, normalized samples, hard decisions and recovered bits.
It does not add hidden physical or DSP transformations.

The receiver is a **known-reference**, phase-aligned system for its selected
optical carrier: no gain/phase estimation,
carrier recovery, timing recovery, matched filtering or equalization.
For a transmitted RRC waveform, include a matching receive filter in
a later receiver chain before expecting zero-ISI Nyquist sampling.

## Optical WDM reception

Two independent `Transmitter` instances with different carrier offsets can
share a `SimulationGrid`; summing their **optical fields** forms a WDM input.
The `CoherentFrontend` multiplies that sum by the conjugate of the LO field.
Tuning the LO to a selected channel shifts it to electrical baseband and
places the other channel at the signed difference frequency. Independent
I/Q electrical LPFs reject that out-of-band beat before the ADC. No selective
optical filter is needed for this *ideal noiseless example*; optical filtering
may become relevant when studying amplification, ASE and ROADMs. See
`notebooks/examples/wdm_coherent_receiver.ipynb`.

## Separate the model from its measurements

- Components/systems return typed data and perform the simulation.
- `OSA` measures optical power passed by a resolution filter; `ConstellationAnalyzer` samples symbol-spaced I/Q coordinates; `EyeDiagram` overlays waveforms; `BERAnalyzer` evaluates ideal AWGN probabilities, Gaussian probabilities estimated from received per-symbol distributions, conditional Gaussian probabilities or actually counted bit errors.
- `BERAnalyzer` uses normalized samples and independently supplied transmitted bits. It does not silently run a receiver, estimate decision-time noise variance or alter hard decisions.
- Instruments do not add optical noise, bandwidth penalties, DSP recovery, or unrequested normalization.
- Users can implement different signal-processing chains, select physical effects, and inspect intermediate data without using `Transmitter`.

## Naming and imports

`from foc import Transmitter, SimulationGrid, OSA` is the shortest public interface. For browsing source, the corresponding implementations are under `src/foc/systems/transmitter.py`, `src/foc/core/grid.py`, and `src/foc/instruments/osa.py`. Each has a corresponding notebook with the same basename and section name.

## Extensibility and limits

The [aligned DP systems](reference.md#aligned-dual-polarization-systems)
compose SP transmitter and receiver paths. One split source supplies both
IQ modulators. A separate split LO supplies the two coherent front-ends.
Use `acquire()` for external DSP or `receive()` for direct known-gain decisions.
Additional link, fiber, amplifier, noise and advanced DSP models belong
in their matching namespaces; no generic block-connection engine is assumed.

See [signal conventions](signals.md) and the [detailed model reference](reference.md) before comparing optical power, quadrature normalization, or phase conventions.

## Architecture audit and proposed roadmap

- [Polarization, ASE and fiber forensics (2026-11-14)](architecture_forensics_261114.md)
- [Proposed architecture roadmap (2026-11-15)](architecture_roadmap_261115.md)

These are design references, not implemented features.

## First migration milestone (2026-11-15)

The first backward-compatible foundation is implemented: an optional absolute
reference optical frequency in `SimulationGrid` and a new
`foc.core.JonesOpticalSignal` container with elementary Jones operations.
All existing SP signal and receiver interfaces remain unchanged. See
[signal conventions](signals.md) and [release notes](release_notes_261115.md).

## EDFA and optical ASE (2026-11-15)

`OpticalNoise` stores one flat-band ASE PSD per polarization independently of sampled optical fields. `EDFA` returns `EDFAOutput(signal, noise, mode)`; `noise` is non-None only when ASE has **not** been materialized in the field. See [EDFA and ASE](edfa_ase.md) and the [EDFA milestone release notes](release_notes_261115_edfa.md). The existing four-layer architecture and SP APIs are unchanged.

## Linear amplified link (2026-11-15)

`FiberSpan` provides loss-only propagation of both the sampled optical field and the *separate* ASE PSD; `AmplifiedLink` composes fiber/EDFA pairs and collects per-stage signal power and OSNR. Both statistical and sampled ASE are supported. No changes to earlier signal/receptor interfaces. See [amplified link](amplified_link.md) and [link milestone](release_notes_261115_link.md).


## Coherent noise budget (2026-11-15)

`NoiseBudgetAnalyzer` is an **instrument** which interprets existing EDFA/OpticalNoise statistics, ReceiverNoise shot/thermal noise, CoherentFrontend and the electrical LPF. It does not silently modify the optical field or any receiver component. Its waveform SNR and conventional OSNR are distinct; see [noise budget](noise_budget.md) and [release notes](release_notes_261115_noise_budget.md).
