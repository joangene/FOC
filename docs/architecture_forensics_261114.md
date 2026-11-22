# FOC — Architecture Forensics for Polarization, ASE and Fiber

**Audited version:** `FOC_261108_1933` (archive supplied by the user)  
**Audit date:** 2026-11-14  
**Scope:** read-only architectural review and exploratory proof of concept. No FOC source, tests or notebooks were modified.

## Executive conclusion

**Do not replace `OpticalSignal.samples` by an unconditional two-dimensional `(2, N)` array now.** This would break several explicit scalar contracts. **Do not defer polarization design until after implementing the nonlinear fiber, either.** The lowest-risk architectural path is to preserve `OpticalSignal` as the existing single-polarization primitive, and introduce a composite Jones-vector signal for new polarization-aware optical blocks. Keep optical noise statistical metadata separate from sampled optical fields; let each EDFA originate a noise contribution. Materialize its statistical noise into samples only when required, ensuring no double counting. This decision should be validated with a real small DP transmitter/receiver prototype before becoming a fixed public interface.

## Evidence: baseline

- 612 tests passed using `PYTHONPATH=src python -m pytest -q --disable-warnings --maxfail=1` (6.30 seconds in the audit environment).
- Code layout: 3 core modules, 17 component modules, 2 system modules and 4 instrument modules (excluding `__init__.py`); 30 Python test files and 30 Jupyter notebooks.
- Core is not a generic schematic/block execution engine: `Transmitter` and `CoherentReceiver` compose explicit public components. This modularity is an advantage for an additive architecture.
- The test result validates the **existing** single-polarization implementation; it does not validate ASE/DP/fiber functionality, which is not in this archive. All notebooks were **not** executed end-to-end in this audit.

## Existing contracts and impact

### Fundamental signal model

`src/foc/core/signals.py` defines `OpticalSignal(samples, grid)`, with a read-only, independently copied, **one-dimensional** `complex128` array of **exactly** `grid.N` samples. The envelope is in sqrt(W), instantaneous power is `abs(samples)**2`, and its relative carrier offset is encoded in the samples rather than metadata. There is no absolute optical carrier frequency/wavelength in `OpticalSignal` or `SimulationGrid`.

`SimulationGrid` (`src/foc/core/grid.py`) supplies the common sampled time/frequency axis. `ElectricalSignal` is one **real-valued** branch; `SampledSymbols` is a **one-dimensional** symbol sequence. There are no DP signal containers today.

### Code touched by a naive 2-D replacement

Nine existing production modules directly reference the optical type:

- Physical components: `components/laser.py`, `iq_modulator.py`, `coherent_frontend.py`, `receiver_noise.py`.
- Systems: `systems/transmitter.py`, `coherent_receiver.py`.
- Instruments: `instruments/osa.py`, `constellation.py`, `eye_diagram.py`.

This is not merely an array validation change:

- The `Laser` constructor returns a scalar field. `IQModulator` multiplies the scalar laser field by a one-dimensional modulation waveform, and its broadcast rules need an explicit polarization choice.
- `CoherentFrontend` multiplies two scalar optical envelopes and returns **two real** `ElectricalSignal` branches. A 2-D result cannot be sent to these outputs without polarization projection/diversity handling.
- `ReceiverNoise.statistics()` relies on a one-dimensional `signal.power + lo.power` and represents the shot PSD of a **single** balanced I/Q receiver.
- `OSA` FFT handling uses one-dimensional samples. `ConstellationAnalyzer` and `EyeDiagram` currently expose single-polarization optical measurements.
- Several tests construct `OpticalSignal` directly, and WDM demonstrations sum one-dimensional fields. Many existing notebooks work directly with the scalar contract; the impact would extend beyond the nine production files.

**Consequently, a global `(2, N)` migration is a substantial regression risk.** It is possible, but is not needed to provide a DP-capable extension.

## Exploration: Jones composite without source edits

A small standalone, in-memory `JonesOpticalSignal` prototype was created during the audit with two `OpticalSignal` fields, `x` and `y`, requiring equal grids. It applied a real orthogonal Jones rotation, then its inverse; numerical tests confirmed conservation of `|Ex|² + |Ey|²`, restoration of the original x-polarized field, and unchanged results from the existing `CoherentFrontend` after extracting the x component. **No FOC file was changed.**

This is a feasibility check, **not** a complete DP link test. A true DP transmitter must use the **same laser field realization** for both polarizations, especially with linewidth noise. Calling `Transmitter.transmit()` twice with an independent `Laser.emit()` process does **not** guarantee that property. A true polarization-diversity receiver will require explicit LO splitting, four electrical I/Q branches and subsequently polarization demultiplexing/equalization. Avoid inadvertently using full LO power in each branch.

## Noise / ASE architecture

The existing `ReceiverNoise` (`components/receiver_noise.py`) already separates `generate(...)` (Monte Carlo realization) from `statistics(...)` (one-sided electrical shot/thermal PSDs), and `ReceiverNoiseStatistics.voltage_variance(...)` analytically propagates variances through the TIA and an electrical LPF. This is a valuable reusable architectural pattern.

`BERAnalyzer.semi_analytical(...)` (`instruments/ber_analyzer.py`) already accepts **noiseless decision samples** plus `variance_i` and `variance_q` **in normalized squared symbol units**, and integrates Gaussian decision probabilities. The BER instrument does not need to parse a noise PSD or know which EDFA produced it. A receiver-side bridge should translate optical ASE PSD plus receiver filtering/LO and current shot/thermal statistics into those normalized variances.

**Missing bridge:** the current variance method handles electrical LPF marginal variances but does **not** propagate the covariance created by time-domain interpolation in `SymbolSampler`. The documented `BERAnalyzer` contract specifically leaves that responsibility to its caller. It must be addressed for physically exact semi-analytical curves, especially with filtering and non-integer samples per symbol. For ordinary uncoded square-QAM hard slicing, marginal I/Q Gaussian means and variances are sufficient to calculate expected bit errors, even when I/Q themselves are correlated; richer joint covariance is needed for other receivers/metrics.

For ASE, define a statistical noise spectrum using **per-polarization** optical-field PSD, with an explicitly declared frequency/bandwidth convention. Each EDFA contributes a source term, while downstream linear elements transform the accumulated PSD. A full-field Monte Carlo mode instead generates independent complex Gaussian samples at the appropriate EDFA locations. **Do not keep a statistical contribution marked as undrawn after its samples have already been incorporated:** otherwise the same ASE is counted twice.

When noise is retained as a separate statistical process, the receiver's shot PSD may still need the **total** incident optical power, including ASE within its optical passband; the present `ReceiverNoise.statistics()` obtains optical power solely from the supplied sampled `OpticalSignal`. In LO-dominated regimes the missing ASE-shot term may be negligible, but this limitation must be explicit and tested rather than silently overlooked.

For future nonlinear propagation, the SSFM should accept a complex vector optical field and can propagate a **sampled** total field (signal plus ASE) when noise–nonlinearity interactions matter. The lower-cost decoupled approximation may propagate deterministic signal under Kerr and noise statistics under the linear transfer, but the omitted nonlinear signal–noise interactions must be clearly stated.

## VPI Noise Bins: inspiration, not a prerequisite

The supplied VPItransmissionMaker Optical Systems manual, pages 117–122, describes Noise Bins as an economical representation of **wideband statistical** ASE, rather than waveform samples over THz of bandwidth. Noise is originated locally, updated by filtering/attenuation/amplification, and can be converted to sampled noise when needed. It also uses adaptive subdivision in spectrally structured filters.

Start with a simpler optical noise PSD model, possibly piecewise-flat or one band, that carries an **explicit optical frequency reference** and polarized/unpolarized conventions. Do **not** build adaptive splitting, Stokes-vector bookkeeping or a VPI-like simulation engine until a real scenario needs it. A single per-channel PSD alone cannot account for out-of-band ASE power that affects EDFA saturation if that mode is later implemented.

## The three options

| Path | Engineering impact | Evaluation |
|---|---|---|
| Replace `OpticalSignal.samples` with `(2,N)` everywhere | Modifies core contracts, multiple components, systems, instruments, tests and notebooks | **High risk; reject for now** |
| Add a Jones composite plus a separate statistical noise model at the optical link boundary | Preserves all existing scalar components; add DP-aware adapters/models where required | **Recommended**, after small system prototype |
| Keep entirely scalar now, postpone polarization and the optical-noise representation | Short-term easiest | Risks architectural debt before the SSFM / DP link; not preferred |

## Proposed implementation sequence (not performed in this audit)

1. Freeze this version as the baseline; write design contracts before changing production code.
2. Prototype composite Jones signal with `x/y` (each an existing `OpticalSignal`), shared optical frequency reference, well-defined total power, Jones transformations and strict equal-grid validation. Test SP reduction, unitary power conservation and no accidental broadcast.
3. Prototype DP transmitter and diversity front end using a **shared** laser realization and correct LO splitting; compare an x-only input to the existing scalar coherent chain. Only after that decide whether the composite is the stable public API.
4. Introduce an optical-noise statistical type and a one-EDFA linear ASE model, with explicit per-polarization PSD, gain/NF conventions, optical bandwidth and sample/metadata accounting. Test PSD power, OSNR and LO–ASE variance in the exact FOC hybrid convention.
5. Implement the variance bridge to receiver decision samples (TIA, electrical filter, sampler/interpolation, normalization), so that existing `BERAnalyzer.semi_analytical` works without editing its estimation engine.
6. Build scalar and eventually vector fiber operators with the same waveform and grid conventions; expose decoupled and sampled ASE modes, stating the physics of each.
7. Run existing regression tests (612 baseline) **plus** new polarization, ASE and end-to-end checks before a tagged FOC ZIP release.

## Acceptance criteria / invariants

- Existing scalar `OpticalSignal` creation and receiver chain keep the same numerical outputs and public interfaces.
- Total Jones power is `|Ex|²+|Ey|²`; unitary rotations conserve this power exactly within numerical tolerance.
- Absolute wavelength/reference frequency for ASE is explicit, not silently guessed from a relative laser frequency offset.
- Physical ASE is described per polarization; OSNR conventions can deliberately include both polarization noise contributions, without implicit factors of two.
- Statistical ASE and sampled ASE produce consistent linear-channel variances and BER; their powers are never counted twice.
- Coherent receiver LO–ASE and shot-noise variances are derived in the **implemented** hybrid/LO power normalization, not copied uncritically from a source with different split factors.
- DP path shares a realistic source laser and correct LO splitting; simplifications are explicitly identified.
- Current 612 tests continue to pass; separate new tests cover the new physics.

## Bottom line

The correct move is **not a disruptive global migration and not endless postponement**. Keep the proven single-polarization primitives; add a deliberately small polarization-aware optical layer and a separate noise-statistics capability, validating their boundaries before implementing the EDFA and non-linear fiber. This is a bounded architectural extension, not a rewrite.
