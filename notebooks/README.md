# FOC notebooks

**These are executable model explanations, not assignments.** Read the model, inspect the equations and limitations, then run cells and vary parameters. Install FOC first from the repository root with `python -m pip install -e ".[notebooks,dev]"`.

### Run the DP guides in Colab

Open [passive optics](https://colab.research.google.com/github/joangene/FOC/blob/dp-development/notebooks/components/passive_optics.ipynb), [DP transmission](https://colab.research.google.com/github/joangene/FOC/blob/dp-development/notebooks/systems/dp_transmitter.ipynb) or [DP reception](https://colab.research.google.com/github/joangene/FOC/blob/dp-development/notebooks/systems/dp_coherent_receiver.ipynb) and select **Run all** in a fresh runtime. Each guide installs the same pinned FOC revision in Colab. Local notebooks use your installed package.

## Foundations

- [Grid, signal types and numeric conventions](00_foundations.ipynb)

## Components

- [BitGenerator](components/bit_generator.ipynb) — random bits, binary PRBS and
  binary or QAM-symbol-alphabet De Bruijn cycles.
- [QAMMapper](components/qam_mapper.ipynb)
- [AmplitudeNormalizer](components/amplitude_normalizer.ipynb) — positive real known-gain scaling
- [QAMDemapper](components/qam_demapper.ipynb) — hard decisions and Gray bit recovery
- [PulseShaper](components/pulse_shaper.ipynb)
- [MatchedFilter](components/matched_filter.ipynb) — RRC matched filtering, noise bandwidth, timing and truncation
- [CDCompensator](components/cd_compensator.ipynb) — Savory FIR, finite-tap response, EVM/BER and windowing
- [FrequencyOffsetRecovery](components/frequency_offset_recovery.ipynb) — blind fourth-power FFT estimator, Tx–LO beat, frequency correction and aliasing
- [CarrierPhaseRecovery](components/carrier_phase_recovery.ipynb) — QPSK Viterbi–Viterbi, square-QAM Blind Phase Search, laser phase noise, window tradeoffs and quadrant ambiguity
- [DigitalScaler](components/digital_scaler.ipynb)
- [Predistorter](components/predistorter.ipynb)
- [DAC](components/dac.ipynb)
- [ADC](components/adc.ipynb)
- [SymbolSampler](components/symbol_sampler.ipynb) — known-time symbol extraction
- [RFDriver](components/rf_driver.ipynb)
- [Laser](components/laser.ipynb)
- [Passive optics](components/passive_optics.ipynb) — shared laser phase, power splitting, polarization combining and analysis
- [FiberSpan](components/fiber_span.ipynb) — power attenuation of SP/DP optical fields and separate ASE statistics
- [IQModulator](components/iq_modulator.ipynb)
- [CoherentFrontend](components/coherent_frontend.ipynb) — analog coherent receiver
- [TIA](components/tia.ipynb) — current-to-voltage conversion
- [ElectricalLowPassFilter](components/electrical_low_pass_filter.ipynb) — rectangular and Bessel-4 low-pass models in volts; phase/group delay, ISI and filtered noise
- [ReceiverNoise](components/receiver_noise.ipynb) — Gaussian shot and input-referred thermal noise; stochastic and analytical statistics

## Systems

- [Transmitter](systems/transmitter.ipynb)
- [CoherentReceiver](systems/coherent_receiver.ipynb) — known-reference coherent reception
- [DPTransmitter](systems/dp_transmitter.ipynb) — independent QAM streams, shared laser, IQ power budget and a common EDFA after the PBC
- [DPCoherentReceiver](systems/dp_coherent_receiver.ipynb) — LO splitting, gain calibration, EVM and finite-FIR dispersion compensation

## Instruments

- [GN model validation](instruments/gn_model_validation.ipynb) — single-span and ten-span Manakov SSFM versus IGN, with and without pre-dispersion; NLI power sweep, accumulation and numerical/statistical checks.

- [OSA](instruments/osa.ipynb)
- [ConstellationAnalyzer](instruments/constellation.ipynb)
- [EyeDiagram](instruments/eye_diagram.ipynb)
- [NoiseBudgetAnalyzer](instruments/noise_budget.ipynb) — coherent receiver OSNR vs SNR; LO/EDFA gain sweeps; thermal, shot and LO–ASE budgets; Monte Carlo validation (CW baseline before modulation/filter studies).
- [BERAnalyzer](instruments/ber_analyzer.ipynb) — four BER estimators: ideal AWGN, measured analytical, per-symbol semi-analytical and Monte Carlo. Includes a four-method ISI figure with precomputed results.
- [DecisionOptimizer](instruments/decision_optimizer.ipynb) — ideal sampling-phase and 16-QAM threshold optimization under ISI from electrical low-pass filtering.

## Examples

Curated, reusable simulator experiments are kept in [examples/](examples/README.md). User-generated figures and data should be kept outside the FOC package.

- [Amplified Optical Link](examples/amplified_optical_link.ipynb) — fiber loss + cascaded EDFAs, ASE accumulation, OSNR and Monte Carlo
- [Analog Coherent Receiver](examples/analog_coherent_receiver.ipynb) — physical I/Q,
  LO power/phase, ADC and symbol timing experiments.
- [WDM Coherent Receiver](examples/wdm_coherent_receiver.ipynb) — two optical QAM
  channels, LO-tuned selection, electrical LPF, constellations, eyes and EVM.
- [Coherent Receiver BER vs LO](examples/coherent_receiver_ber.ipynb) — physical
  shot/thermal noise, TIA/LPF, normalized noise floor and three BER methods.
- [Coherent Receiver LPF Bandwidth](examples/coherent_receiver_lpf_bandwidth.ipynb) —
  physical electrical cutoff sweep: noise bandwidth versus ISI, deterministic
  EVM, and four BER estimators (including measured analytical).
- [BER Estimation: Accuracy and Limitations](examples/ber_estimation_accuracy.ipynb) —
  ideal AWGN agreement, Gaussian-fit failure under ISI, and Monte Carlo
  convergence, confidence intervals and required bit counts.
- [Bit Patterns and ISI-aware BER](examples/bit_patterns_isi_ber.ipynb) —
  symbol-aware De Bruijn for QPSK conditional BER and a binary alignment diagnostic.

**Finding code:** for any notebook `notebooks/components/<name>.ipynb`, see `src/foc/components/<name>.py`. The same one-to-one naming holds for systems and instruments.

### Coherent receiver chain

- [CoherentFrontend](components/coherent_frontend.ipynb) — 90° hybrid, balanced photocurrent (A).
- [ReceiverNoise](components/receiver_noise.ipynb) — optional noise added to both balanced-current branches (A).
- [TIA](components/tia.ipynb) — current-to-voltage conversion (V).
- [ElectricalLowPassFilter](components/electrical_low_pass_filter.ipynb) — optional independent I/Q filter (V).
- [ADC](components/adc.ipynb) — ideal/finite-resolution conversion and digital voltage samples.
- [SymbolSampler](components/symbol_sampler.ipynb) — known-time symbol extraction, with physical units preserved.
- [AmplitudeNormalizer](components/amplitude_normalizer.ipynb) — real known-gain scaling; no phase correction.
- [QAMDemapper](components/qam_demapper.ipynb) — normalized hard decisions and Gray bits.
- [CoherentReceiver](systems/coherent_receiver.ipynb) — integration and recovered bits.

- [EDFA and ASE](components/edfa.ipynb): gain, finite-G NF, optical noise bandwidth, OSNR and LO–ASE/BER validation.

- [OpticalFilter component and spectral ASE](components/optical_filter.ipynb)
- [QPSK through 256-QAM optical/electrical filter tradeoffs](examples/optical_filter_tradeoffs.ipynb)
