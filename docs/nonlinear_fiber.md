# NonlinearFiber: scalar NLSE and Manakov SSFM

**Status:** scalar and dual-polarization propagation component; `nonlinear-fiber-development` branch.

`NonlinearFiber` applies the **fixed-step symmetric split-step Fourier method (SSFM)** to an `OpticalSignal` (scalar NLSE) or a `JonesOpticalSignal` (Manakov). The input type selects the model and the output preserves that type. Its implementation derives from *OFT Week 3 — Nonlinear Fiber Propagation and Solution* (19 October 2026), Section 6 and Worked Solution Task 1, and uses the same physical and sign conventions as FOC's `ChromaticDispersion`.

## Scope and public interface

```python
from foc import NonlinearFiber, OpticalSignal, JonesOpticalSignal

fiber = NonlinearFiber(
    length_km=20.0,
    attenuation_db_per_km=0.2,
    beta2_ps2_per_km=-21.7,
    beta3_ps3_per_km=0.0,
    gamma_per_w_km=1.3,
    step_km=0.05,
)
output = fiber.propagate(input_signal)  # OpticalSignal or JonesOpticalSignal
```

`output` is a new signal of the same type on the same `SimulationGrid`. The input is never mutated. All sample amplitudes have units of sqrt(W), and instantaneous power is `abs(samples)**2` in W per polarization; Jones power is the sum. `n_steps` and `actual_step_km` expose the number and uniform length of the steps actually taken: `n_steps = ceil(length_km / step_km)`, `actual_step_km = length_km / n_steps`.

| Parameter | Unit | Meaning |
|---|---|---|
| `length_km` | km | Propagation length, positive |
| `attenuation_db_per_km` | dB/km | **Power** attenuation, nonnegative |
| `beta2_ps2_per_km` | ps²/km | Signed group-velocity dispersion |
| `beta3_ps3_per_km` | ps³/km | Signed third-order dispersion |
| `gamma_per_w_km` | W⁻¹ km⁻¹ | Kerr coefficient, nonnegative; 0 disables Kerr |
| `step_km` | km | Maximum requested **fixed** longitudinal step, positive |

## Propagation equation and sign conventions

The scalar equation is

\[
\frac{\partial A}{\partial z}=-\frac{\alpha_p}{2}A
+j\frac{\beta_2}{2}\frac{\partial^2 A}{\partial T^2}
+\frac{\beta_3}{6}\frac{\partial^3 A}{\partial T^3}
-j\gamma|A|^2A,
\qquad \alpha_p=\frac{\ln 10}{10}\alpha_{\mathrm{dB}}.
\]

The linear propagator over distance `h` multiplies the FFT of the sampled field by

\[
H(\omega,h)=\exp\!\left[h\left(-\alpha_p/2-j\beta_2\omega^2/2-j\beta_3\omega^3/6\right)\right].
\]

Within the nonlinear substep, the field undergoes a phase-only rotation

\[
A\longmapsto A\exp[-j\gamma|A|^2h].
\]

Both dispersion terms are converted to SI time powers internally (`1 ps² = 1e-24 s²`; `1 ps³ = 1e-36 s³`); fiber lengths remain in km. The **negative** Kerr phase sign is intentional and matches the OFT Week-3 source convention.

The SSFM uses **Strang splitting**: linear half-step, Kerr full-step, linear half-step, repeated along the fiber. Adjacent linear half-steps are combined for speed. If `gamma_per_w_km=0`, the code applies the exact sampled linear transfer over the whole length, without longitudinal stepping.

For **co-polarized WDM**, use *one* `OpticalSignal` containing the sum of all complex carrier fields. The Kerr term then produces SPM, XPM and FWM without implementing separate effects. Propagating each channel independently would omit interchannel nonlinear coupling.

For dual polarization the same linear operator acts on both Jones components. The nonlinear term is the Manakov term

\[
\frac{\partial\mathbf{A}}{\partial z}\bigg|_{\mathrm{NL}}
=-j\frac89\gamma (|A_x|^2+|A_y|^2)\mathbf{A}.
\]

The nonlinear substep applies the same phase factor to both fields, using the instantaneous total power. The factor 8/9 represents averaged random birefringence; PMD and explicit birefringence are not modeled. Supply the physical Kerr coefficient, not a prescaled value. A Jones field with one zero component still follows Manakov, not the scalar NLSE with the same gamma. For DP-WDM, combine the complete WDM comb on each axis into a Jones field.

## Validation and numerical limits

Automated tests in `tests/test_nonlinear_fiber.py` cover:

1. The exact linear transfer with loss, second- and third-order dispersion.
2. The exact pure-Kerr phase in the absence of loss and dispersion.
3. The exact **attenuated** Kerr solution based on `L_eff=(1-exp(-alpha_p*L))/alpha_p` and second-order convergence.
4. Integrated power/energy attenuation and preservation of the input field.
5. Second-order refinement in dispersive three-channel WDM (100/50/25 m).
6. Generation of FWM idlers by a scalar two-carrier input; validation errors and input types.

Additional Manakov tests cover both exact limits, attenuated Kerr convergence, both one-axis limits, unitary Jones rotation equivariance, per-axis power balance, immutability, dispersive WDM convergence, and cross-polarization nonlinear coupling. The companion notebook `notebooks/components/nonlinear_fiber.ipynb` illustrates scalar and Manakov checks, including common Kerr phase, loss and dispersion, rotation equivariance, one-axis reduction, and DP-WDM convergence. The Manakov examples use deterministic pulses, not random-data GN calibration signals. The FFT treats the time window as **periodic**; avoid temporal wrap-around and spectral aliasing by choosing a sufficiently large sampling rate and window. A step criterion based on nonlinear phase is not a substitute for a field-level convergence check. No adaptive-step algorithm is part of this initial component.

## Scope boundaries (do not silently conflate with the GN model)

- `NonlinearFiber` supports scalar NLSE and averaged Manakov propagation. It does **not** implement DP-QAM transceivers, PMD or explicit random birefringence.
- The GN analytical instruments (`GNModel` / `GNLinkAnalyzer`) use **dual-polarization Manakov** normalization and include analytical approximations that are absent from a deterministic SSFM. In particular, **absolute NLI must not be compared** between scalar SSFM and dual-polarization GN without a separate, properly normalized model.
- This component does **not** generate ASE noise (noise already sampled in the input field participates in Kerr propagation), nor does it model discrete amplifiers. It is not automatically inserted into existing `AmplifiedLink` systems, whose `FiberSpan` stages remain attenuation-only. `ChromaticDispersion` and `FiberSpan` remain unchanged.
- The SSFM is a **waveform propagator** and is not a GN model, noise-variance estimator, or BER estimator. It outputs an optical field; evaluating nonlinear distortion after coherent reception requires additional well-defined processing.

A quantitative Manakov SSFM versus GN comparison requires consistent power, bandwidth, receiver processing and NLI estimation. It remains a separate validation milestone.
