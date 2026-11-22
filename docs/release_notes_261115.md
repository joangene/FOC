# FOC — first optical architecture milestone (2026-11-15)

- **Nonbreaking addition** of optional `SimulationGrid.optical_reference_frequency_hz`;
  default `None` retains all existing time-grid behavior.
- New `JonesOpticalSignal(x, y)` with `from_single`, `combine`, `split`,
  `transform`, and total optical power properties. Publicly available
  from both `foc` and `foc.core`.
- Regression tests for Jones power conservation, roundtrip rotations,
  nonunitary transformations, grid matching, and frequency-reference input.
- No changes to existing transmitter, coherent receiver, optical signal
  container, BER estimators or notebooks.
- No EDFA, ASE, noise bins, SSFM, PMD or DP receiver in this milestone.

**Design constraints:** A Jones component is a sampled complex envelope in
sqrt(W); the global optical reference does **not** enter the samples. For a
50:50 unitary polarization split, each component field amplitude acquires
1/sqrt(2), not 1. An EDFA will need a defined absolute optical frequency
for the ASE photon energy `h*nu`.
