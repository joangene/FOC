# Release notes — FOC_261115_2100: optical filtering

- `components/optical_filter.py`: `OpticalFilter` and `OpticalFilterOutput` for rectangular, Gaussian and super-Gaussian **optical** bandpasses. Scalar and Jones fields supported; zero phase and optional insertion loss.
- `core/spectral_noise.py`: statistically exact *frequency shaping* of independent flat ASE bands without flattening or dropping optical power outside the numerical sampling band; integration, OSNR/reference-window ratio, Monte Carlo sampling, and subsequent flat gain/loss/ASE addition.
- `NoiseBudgetAnalyzer` now supports both flat and frequency-shaped ASE, calculating LO–ASE from the detected band and shot noise from total physical power of **two polarizations**.
- Backward-compatible updates to `EDFA`, `EDFAOutput`, `FiberSpan`, and `AmplifiedLink` allow frequency-shaped ASE to propagate through subsequent passive/active stages.
- New component and end-to-end QAM notebooks with saved, executed figure outputs and detailed theory/interpretation.
- `tests/test_optical_filter.py`: 29 specific tests. Previous regression set of 678 tests preserved; total 707 tests.

See [optical-filter physics, usage and limitations](optical_filter.md).
