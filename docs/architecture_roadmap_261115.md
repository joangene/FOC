# FOC — Optical architecture roadmap (design discussion)

**Date:** 2026-11-15  
**Base simulator:** FOC_261108_1933  
**Status:** proposed design, **not implemented**. See `architecture_forensics_261114.md` for the technical audit.

## 1. Simulation-wide parameters

The existing immutable `SimulationGrid(fs, N)` already provides `dt`, time
window `T=N/fs`, FFT frequency grid and frequency resolution `df=fs/N`.
A proposed backwards-compatible extension adds an **optional absolute
optical reference frequency** `optical_reference_frequency_hz`.

Keep per-laser `frequency_offset_hz` relative to this reference. Thus
`f_optical = f_reference + f_offset`; WDM channels have different offsets.
Do not introduce a mutable Python module-global frequency. For ASE calculations,
require an explicitly defined reference rather than silently guessing it.
A wider `SimulationConfig` can later wrap grid and settings if useful; it
does not need to replace current component interfaces immediately.

## 2. Jones field representation (first implementation milestone)

Keep the existing 1-D `OpticalSignal` API unchanged. Introduce
`JonesOpticalSignal(x: OpticalSignal, y: OpticalSignal)` with identical
simulation grids, with total power `|Ex|^2 + |Ey|^2`.

Candidate basic operations:
- `from_single(signal, axis='x')`: promote SP to DP with zero orthogonal field.
- `combine(x, y)`: combine **two physical components**, not copy the same
  power into both.
- `split()`: recover SP components without altering amplitudes.
- `transform(J)`: apply a Jones matrix, checking orientation and conventions.

An equal-power splitting of a single optical field E into orthogonal
components must use Ex=Ey=E/sqrt(2) (for a unitary 45-degree rotation),
not Ex=Ey=E.

Decide whether any deeper unification of public signal types is warranted
**after** a working DP link demonstrates a concrete need. The composite
may itself be the stable vector API.

## 3. Dual-polarization Tx/Rx by composition

- TX: emit **one laser field realization**, physically split its power,
  feed two IQ modulation paths, and combine as a Jones field.
- RX: polarization diversity maps Jones input into two SP optical fields.
  Reuse two existing `CoherentFrontend` objects and the existing
  branch-level TIA/LPF/ADC/sampling components.
- LO: use **one common LO realization**, with physically consistent power
  division (e.g. P_LO/2 per branch for a 50:50 splitter). Recalculate
  per-branch reference-gain calibrations and shot-noise levels.
- When polarizations are aligned, two complete existing SP
  `CoherentReceiver` instances can form a DP proof of concept.
- With arbitrary Jones mixing, **do not independently hard-demap** each
  SP branch before compensation. Introduce a joint complex 2x2
  polarization demultiplexing/equalization step before symbol decisions.
  A `DPCoherentReceiver` can compose reusable SP physical components
  while coordinating common LO, joint DSP and DP output.

SP↔DP software adapters are distinct from optional physical PBS/PBC or
polarization rotator components, which can be introduced for teaching.

## 4. ASE and future nonlinear fiber

- Every EDFA **originates its own ASE**; for a linear path, propagate a
  separate PSD/statistical representation without needing sampled noise.
- Preserve per-polarization ASE PSD conventions and explicit optical
  bandwidth/frequency support.
- Convert statistical ASE to complex field samples where required;
  accounting must prevent double counting.
- A future scalar/vector SSFM can accept a total sampled field. Materialize
  ASE at each EDFA when nonlinear signal-noise interactions matter, and
  propagate it with the signal. A decoupled statistical ASE model is an
  explicit approximation, not a physical equivalence for nonlinear links.
- Do not implement VPI adaptive Noise Bins until an actual bandwidth or
  filtering requirement warrants them.

## 5. Validation gates

1. Existing 612 regression tests pass without changes to SP interfaces.
2. Jones unitary transformations conserve power; conversion/split roundtrips
   restore original complex samples and grid metadata.
3. DP transmitter shares source phase noise and conserves optical power.
4. DP coherent receiver uses a shared, correctly split LO; aligned-DP
   results agree with calibrated SP reference paths.
5. A nontrivial Jones rotation can be recovered **before** symbol decisions.
6. ASE sampled/statistical propagation agrees for linear links; LO-ASE
   variance and BER match the implemented frontend normalization.
7. Tests for components of the forthcoming fiber and EDFA models are added
   **before** expanding complexity.

## Decision record

At this date this is an architectural **proposal**: first implement the
Jones composite and optional global optical frequency reference, then a
small DP Tx/Rx prototype; only afterwards commit to a public API. The
original audited simulator remains unchanged in this documentation-only
archive.

## Implementation status (2026-11-15)

The optical reference frequency, Jones composite, flat-band EDFA and ASE representation have been implemented. A **loss-only** `FiberSpan` and `AmplifiedLink` can now simulate cascades of EDFAs with statistical or sampled ASE. Dispersion, nonlinear fiber and polarization-DSP remain future work. See `amplified_link.md` for current interface and limitations.
