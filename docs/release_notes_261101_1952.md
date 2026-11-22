# FOC Simulator — Release 261101_1952

## Purpose

This release completes the **simple, single-polarization, known-reference
coherent receiver** for optical communications teaching. The transmitter
and all previous component models remain compatible and available.

## New public interfaces

- QAMDemapper(M, symbol_rate).demap(received, reference_gain=...)
  converts measured SampledSymbols into BitSignal using nearest-level
  hard decisions, inverse binary-reflected Gray labels, I bits before Q bits.
  Its decide() method returns normalized hard-decision constellation symbols.
- CoherentReceiver(M, symbol_rate, ...) composes CoherentFrontend,
  independent I/Q TIA and ADC instances, SymbolSampler and QAMDemapper.
  receive(signal, lo, reference_gain=..., return_trace=True) produces a
  ReceptionTrace with stage-by-stage signals.
- No implicit normalization, gain estimation, frequency correction or
  hidden processing is performed by the receiver system.

## Calibration

QAMMapper uses peak-axis normalization $I,Q\in[-1,1]$, **not**
unit-average-symbol energy. QAMDemapper requires the complex scalar
reference gain from this constellation to measured physical units.
For an ideal predistorted nested IQ transmitter, identical TIAs
and a constant aligned frequency reference:

$$
g=\frac{Z_T\mathcal R}{2}\sqrt{P_TP_{LO}}\,
   a\,10^{-IL/20}\exp(j\Delta\phi).
$$

Here $Z_T$ is transimpedance [V/A], $\mathcal R$ is responsivity [A/W],
$P_T$ and $P_{LO}$ are transmitter-laser and LO powers [W], $a$ is known
transmitter drive scaling, $IL$ is additional optical insertion loss [dB],
and $\Delta\phi$ is known relative carrier phase. This formula assumes
no channel attenuation; include any known channel complex response
in the gain for other ideal experiments.

## New executable notebooks

- notebooks/components/qam_demapper.ipynb — gain, decision mapping,
  Gray round-trip and sensitivity to incorrect calibration.
- notebooks/systems/coherent_receiver.ipynb — physical I/Q signals,
  integrated reception, hard decisions and ADC distortion.
- notebooks/simulations/analog_coherent_receiver.ipynb — experiments:
  - A: photocurrents, TIA voltages and constellation;
  - B: LO power and square-root photocurrent/voltage scaling;
  - C: static LO phase and known calibration;
  - D: ADC quantization versus clipping;
  - E: known sampling phase and intersymbol mixing.
- docs/analog_coherent_receiver_practical.md — standalone student-facing
  problem statement with five tasks; no solution code.

## Validation completed

- **456 pytest cases passed** (421 original + 35 new).
- **21 executable notebooks**, **122 code cells**, all executed from
  the packaged source without reported errors.
- All original component/system notebooks were reexecuted for compatibility.
- Notebook Markdown uses dollar-delimited math only.
- Full-frame 16-QAM ideal reception: 4096 bits with zero errors.
- 0.5 UI timing error produces substantial bit errors, as expected.

## Deliberate model limits

- Known symbol times, constant complex physical gain and phase are assumed.
  Nonzero carrier frequency difference requires a separate correction stage.
- The ADC output is a sampled numerical voltage-equivalent stream on the
  common SimulationGrid; no independent hardware ADC clock exists yet.
- An RRC transmitter requires a receive matched filter before the
  zero-ISI Nyquist condition can be assumed.
- Frontend shot/thermal noise, finite photodiode/TIA bandwidth,
  timing/carrier estimation, equalization, fiber and EDFA physics
  remain out of scope for this release.

## Teaching roadmap

1. Digital Transmitter — previous class.
2. **Simple Analog Coherent Receiver + minimum digital decisions** — 2 Nov 2026.
3. Noise and Performance.
4. Amplified Optical Link.
5. Advanced Digital Coherent Receiver: matched filtering, timing
   recovery, frequency and carrier-phase recovery, equalization.

The simulator is the professor's reference implementation; students
develop and interpret the corresponding mathematical/numerical models.
Component notebooks are standalone executable technical documentation,
not a history of development.

## Installation (VS Code, Windows)

1. Extract the complete ZIP into a new dated folder.
2. Open the inner FOC directory with VS Code.
3. Execute in the terminal: python -m pip install -e ".[notebooks,dev]"
4. Restart the Jupyter kernel.

This is a full version, not a patch. Do not replace individual components
without retaining their matching tests and notebooks.
