# Linear amplified optical link: loss-only fiber and EDFAs

**Milestone:** 2026-11-15 — fiber attenuation + EDFA cascade.

The implementation extends the existing flat-band, unsaturated `EDFA`
model without altering `OpticalSignal`, `JonesOpticalSignal`, `OpticalNoise`,
`CoherentFrontend` or any BER estimator.

## Components and units

`FiberSpan(length_km, attenuation_db_per_km=0.2)` models **passive
power attenuation**. Its `loss_db` is `length_km * attenuation_db_per_km`,
and its power transmission is

$$
A = 10^{-\alpha_{\mathrm{dB}} L/10}.
$$

Since `OpticalSignal.samples` are in sqrt(W), `FiberSpan` multiplies field
amplitudes by `sqrt(A)`. For a `JonesOpticalSignal`, both Jones components
are attenuated by the same amount; there is no PMD/PDL. For any supplied
independent, *unrealized* `OpticalNoise`, it multiplies the **per-polarization
PSD** [W/Hz] by `A`, not by `sqrt(A)`.

```python
from foc import SimulationGrid, Laser, FiberSpan, OpticalNoise

grid = SimulationGrid(64e9, 2**14, optical_reference_frequency_hz=193.4e12)
field = Laser(power_dbm=0).emit(grid)
noise = OpticalNoise(psd_per_pol_w_per_hz=2e-17, bandwidth_hz=5e12)
span = FiberSpan(length_km=80, attenuation_db_per_km=0.2)  # 16 dB loss
out = span.propagate(field, noise=noise)
# out.signal: attenuated field
# out.noise:  attenuated (still statistical) ASE, if supplied
```

This is deliberately **not yet** a fiber model for chromatic dispersion,
Kerr nonlinearity or distributed Raman amplification.

## AmplifiedLink: ordered fiber/EDFA stages

`AmplifiedLink(spans, amplifiers)` requires an equal nonzero number of
`FiberSpan` and `EDFA` instances. Stage `k` applies its span first, then
its EDFA at the output of the span. A different amplifier gain, NF, or
span length is allowed for each stage.

```python
from foc import AmplifiedLink, EDFA, FiberSpan

count = 10
spans = [FiberSpan(80, 0.2) for _ in range(count)]
inline_edfas = [EDFA(gain_db=16, noise_figure_db=5) for _ in range(count)]
link = AmplifiedLink(spans, inline_edfas)
result = link.run(field, mode="statistical")

assert result.noise is not None
osnr_db = result.points[-1].osnr_db  # conventional 0.1-nm OSNR
sampled_receiver_input = result.output.materialize(seed=2026).signal
```

Output `AmplifiedLinkResult` provides `.output` (an `EDFAOutput`),
`.signal`, `.noise`, `.points` and `.total_length_km`. The compact
`LinkPoint`s represent launch, fiber output and EDFA output, and provide
`distance_km`, `span_index`, `location`, `field_power_w`, per-pol ASE PSD
and `osnr_db` when the latter can be meaningfully calculated.

**Power-trace convention:** in statistical mode, the sample field contains
only the signal, so `field_power_w` is *signal power*. In sampled mode the
field contains ASE realizations and `field_power_w` is **signal plus in-band
sampled ASE**. Since sampled mode does not retain the separate noise
statistics, `LinkPoint.osnr_db` is `None` (never inferred from total
sampled field power).

## Physics of an ideal compensated chain

For power transmission `A_k`, power gain `G_k`, and EDFA-generated
per-polarization ASE PSD `N_new,k`:

$$
P_{s,k}=G_k A_k P_{s,k-1},\qquad
N_k=G_k A_k N_{k-1}+N_{\mathrm{new},k}.
$$

A passive span affects `P_s` and `N` identically, so it does not change
OSNR. The EDFA adds new noise and reduces OSNR. The noise spectra are
assumed mutually independent and have the same flat optical support;
`OpticalNoise` explicitly rejects incompatible bands rather than merging
them incorrectly.

For `M` identical span-end EDFAs that each exactly compensate preceding
loss (`G*A=1`), and zero initial ASE:

$$
P_{s,M}=P_{s,0},\qquad N_M=M N_{\mathrm{new}},\qquad
\mathrm{OSNR}_M=\frac{P_{s,0}}{2M N_{\mathrm{new}}B_{\mathrm{ref}}},\quad
B_{\mathrm{ref}}=12.5\ \mathrm{GHz}.
$$

The conventional OSNR includes the **two ASE polarizations** in the
denominator even for a single-polarization transmitted signal. The
`P_s` numerator excludes optical ASE power.

## Statistical versus sampled link simulations

- `link.run(..., mode='statistical')` propagates independent ASE PSD
  through all spans and EDFAs, then `result.output.materialize(seed=...)`
  can generate a **single end-of-link Gaussian realization**. This is
  valid for the linear flat-loss model, because linear propagation
  preserves the Gaussian statistics.
- `link.run(..., mode='sampled')` adds fresh ASE complex field samples at
  each EDFA. Existing samples traverse subsequent fiber spans. The seed
  belongs to each `EDFA` and its RNG progresses on each call. Give
  different seeds to distinct amplifier instances for independent
  reproducible realizations.
- In sampled mode, noise outside the numerical complex-envelope Nyquist
  bandwidth is **not represented**, as in the existing EDFA model.
  Statistical mode retains the wide physical optical ASE bandwidth.
- An upstream `OpticalNoise` can be supplied **only in statistical mode**.
  Sampled mode rejects a separate PSD because that would mix two
  representations ambiguously. A caller can instead materialize that ASE
  explicitly *before* the desired simulated span.

When nonlinear propagation is introduced, materializing all accumulated
ASE only at the receiver will generally fail to reproduce signal–ASE
nonlinear interactions. Sampled field noise must be present inside the
nonlinear fiber propagation at its correct longitudinal locations.

## Validations and worked examples

- `tests/test_amplified_link.py`: attenuations in field and PSD, Jones
  compatibility, ideal and nonideal compensation, analytic OSNR,
  accumulated ASE, stage trace, sampled/statistical equivalence and
  errors on invalid inputs.
- [`notebooks/components/fiber_span.ipynb`](../notebooks/components/fiber_span.ipynb):
  component-level attenuation, PSD and Jones validation.
- [`notebooks/examples/amplified_optical_link.ipynb`](../notebooks/examples/amplified_optical_link.ipynb):
  signal-power sawtooth, ASE accumulation, OSNR versus spans, amplifier
  spacing and Monte Carlo validation.

**References:** Course Optical Amplifiers slides; Essiambre *et al.*,
“Capacity Limits of Optical Fiber Networks,” *JLT* 28(4), 662–701
(2010), especially Eq. (33) (OSNR) and the EDFA cascade/noise discussion.
