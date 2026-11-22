# FOC — linear amplified-link milestone (2026-11-15)

## Added

- `FiberSpan`: passive loss-only fiber stage with field attenuation `sqrt(A)` and independent ASE PSD attenuation `A`. Supports SP and Jones SP/DP fields.
- `FiberSpanOutput`: attenuated field and optional unrealized flat-band ASE.
- `AmplifiedLink`: ordered `FiberSpan -> EDFA` stages, statistical and sampled ASE modes.
- `AmplifiedLinkResult`, `LinkPoint`: lightweight link-end field/noise state and per-stage signal-power/OSNR trace without copying entire waveforms.
- `tests/test_amplified_link.py`: 16 physics, interface, Monte Carlo and regression tests.
- `notebooks/components/fiber_span.ipynb` and `notebooks/examples/amplified_optical_link.ipynb`: component validation and 960-km link example; both notebooks executed and saved with figures.
- `docs/amplified_link.md`: equations, assumptions, usage, tradeoffs and known limitations.

## Regression

**662 tests passed** (the 646 tests of `FOC_261115_1159` plus 16 new tests).

## Not changed

No changes to previously implemented `OpticalSignal`, `JonesOpticalSignal`, `OpticalNoise`, `EDFA`, coherent receiver, or BER estimators. The new link deliberately models **fiber loss only**; chromatic dispersion, Kerr, PMD, filtering and amplifier saturation are not implemented by `FiberSpan`.

## Link-specific limitations

The assembled link currently requires one EDFA at each fiber-span output. The statistical representation is one frequency-flat ASE band with per-pol PSD and ignores ASE–Kerr interactions. The sampled path includes only in-band sampled ASE. OSNR in the stage trace is calculated from separated statistical signal/noise powers and uses a 12.5-GHz, two-polarization optical reference.
