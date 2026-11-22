# FOC — EDFA / ASE milestone (2026-11-15)

## Added

- `foc.core.OpticalNoise` (also available as `foc.OpticalNoise`): independent, unpolarized, flat-band Gaussian ASE PSD, optical bandwidth, band power, OSNR, linear gain and accumulation, reproducible sampling and ideal LO–ASE current variance.
- `foc.components.EDFA` (also `foc.EDFA`): power gain and **finite-gain** ASE / noise-figure model. Both `OpticalSignal` and `JonesOpticalSignal` are supported, including independent X/Y ASE.
- `EDFAOutput`: gain-scaled optical field and *unrealized* ASE. `materialize(seed=...)` safely converts statistical ASE to sampled in-band noise exactly once.
- `tests/test_edfa.py`: unit, statistical, Monte Carlo, cascade, LPF and QPSK BER checks.
- `docs/edfa_ase.md` and `notebooks/components/edfa.ipynb`: derivations, conventions, examples and explicitly documented limits.

## Not changed

All previous component interfaces, optical signal classes, CoherentFrontend normalization, ReceiverNoise and BER estimators remain unchanged. The original baseline tests remain in place.

## Regression validation

**646 tests passed**, including all 626 previous tests plus 20 new EDFA/ASE tests. The EDFA notebook was executed successfully.

## Deliberate limitations

One flat ASE band (not VPI adaptive Noise Bins), frequency-flat EDFA, no saturation, no ASE–Kerr interaction in statistical mode. Sampled-mode optical noise contains only frequencies represented by the chosen grid and does not retain unsampled broadband ASE. The initial coherent noise-variance helper assumes a zero-offset CW LO and direct grid sampling; other receiver impairments retain their own models.
