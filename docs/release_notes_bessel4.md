# FOC 261108_1933 — fourth-order Bessel electrical LPF

This distribution adds a fourth-order Bessel–Thomson low-pass response to the
existing `ElectricalLowPassFilter` and expands its component notebook into a
worked, documented study. **The original rectangular LPF remains the default.**
No previous transmitter, receiver, or bit-pattern interface needs to change.

## New option

```python
from foc import ElectricalLowPassFilter

rectangular = ElectricalLowPassFilter(28e9)  # original default, zero phase
bessel = ElectricalLowPassFilter(28e9, response="bessel4")
```

The Bessel response is a complex analog transfer function with unity DC gain:

\[
H_B(f)=\frac{105}{z^4+10z^3+45z^2+105z+105},\qquad
z=j\,2.1139176749\,\frac{f}{f_c}.
\]

The scale factor sets the amplitude to \(1/\sqrt 2\) at \(f_c\). Consequently,
\(f_c\) represents the **-3.0103 dB power cutoff**, while the approximate
low-frequency group delay is

\[
\tau_g(0)=\frac{2.1139176749}{2\pi f_c}.
\]

Both models have unit DC gain, accept voltage-valued `ElectricalSignal` objects
and preserve the incoming `SimulationGrid`. The Bessel retains its phase
response: **the software does not remove the group delay or shift the
`SymbolSampler` sampling instants**. A simulation comparing BER or EVM across
filters must use a consistent, explicitly documented timing convention.

## Numerical interpretation

- The implementations use FFT filtering of an entire periodic simulation
  frame. For Bessel this is a **periodic steady-state** response, not the
  zero-initial-condition start-up transient of an actual analog circuit.
- The exact Nyquist FFT bin is self-conjugate for real-valued signals; its
  transfer coefficient is restricted to a real value.
- Input signals must be sampled sufficiently fast to prevent prior aliasing.
  Filtering cannot correct aliasing that has already taken place.
- Bessel magnitude and phase jointly affect deterministic waveform distortion
  and intersymbol interference (ISI). Filtered shot and thermal-noise
  variances depend on \(|H(f)|^2\), including the equivalent noise bandwidth.
- This optional **analog-front-end bandwidth model** is distinct from a DSP
  matched root-raised-cosine (RRC) filter. The latter is not implemented here.

## New notebook experiments

The notebook `notebooks/components/electrical_low_pass_filter.ipynb` preserves
its original rectangular-reference experiments and adds:

1. Bessel frequency-response magnitude, phase and group delay.
2. Rectangular versus Bessel step responses and transition ringing.
3. Noise-variance predictions as the electrical cutoff changes.
4. A 16-QAM comparison of old symbol timing and Bessel-delay-adjusted timing,
   with explicit EVM reporting.

The notebook contains explanatory Markdown, units, equations, limits and
interpretation alongside the figures.

## Verification

The full regression suite passed: **612 tests passed**. New coverage includes
transfer-function cutoff and delay, frequency/phase behavior for sinusoidal
inputs, step ringing, white-noise filtering, variance prediction and backward
compatibility with the original default rectangular filter.

## What is not included

This release does **not** add optical amplifier ASE, matched filtering,
automated timing recovery, a general digital-filter design interface or
fractional symbol-delay tracking inside `CoherentReceiver`. These can be
addressed separately in the corresponding future educational studies.
