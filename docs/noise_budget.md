# Coherent-receiver noise budget (one EDFA)

**Introduced in FOC 2026.11.15.2000.** Diagnostic instrument, not a modification of the existing `CoherentReceiver` signal chain.

## Interface

```python
from foc import (SimulationGrid, Laser, EDFA, ReceiverNoise,
                 ElectricalLowPassFilter, NoiseBudgetAnalyzer)

grid = SimulationGrid(64e9, 2**12, optical_reference_frequency_hz=193.4e12)
signal = Laser(power_dbm=-43).emit(grid)
amplified = EDFA(gain_db=16, noise_figure_db=5).amplify(signal)
lo = Laser(power_dbm=4).emit(grid)

analyzer = NoiseBudgetAnalyzer(
    responsivity_a_per_w=0.8,
    receiver_noise=ReceiverNoise(thermal_noise_density_a_per_sqrt_hz=30e-12),
    lpf=ElectricalLowPassFilter(9e9, response="bessel4"),
    transimpedance_ohm=500,
)
b = analyzer.analyze(amplified.signal, lo, optical_noise=amplified.noise)

print(b.contributions)          # 5 variance contributions [A^2] in each I/Q branch
print(b.regime_contributions)  # thermal, aggregate shot, LO-ASE
print(b.osnr_linear)          # conventional 0.1-nm OSNR, both ASE pols
print(b.waveform_snr_linear)  # electrical waveform SNR, NOT symbol-decision SNR
```

`signal` must be an `OpticalSignal` *without materialized ASE*. The paired
`optical_noise` is the **unrealized** `OpticalNoise` statistic returned by the
statistical EDFA/cascade. `OpticalNoise` is unpolarized: **both** ASE
polarizations enter the *total optical shot power*, but only the
LO-copolarized component generates a LO–ASE beat in the SP coherent branch.
The optical input is assumed to have no polarization-selective rejection of
orthogonal ASE before its hybrid photodiodes.

Use `sample_voltages(signal, lo, optical_noise=..., seed=...)` to simulate
sampled LO–ASE current plus independently generated electrical shot and
thermal fluctuations. It returns two `ElectricalSignal(unit='V')` objects
AFTER the configured TIA and LPF. The statistical ASE must not already have
been materialized into `signal`; otherwise it would be counted twice.
The receiver model used for this method treats shot intensity due to ASE by
its **mean** optical power. It is a Gaussian high-photon-number approximation,
not a full quantum photodetection simulation.

## Units and exact FOC coherent hybrid normalization

The ideal SP coherent receiver has

`i_I + 1j*i_Q = R * E_s * conj(E_LO)`.

For **each** balanced electrical I/Q current branch, the one-sided PSD
(A^2/Hz) of shot noise is

`S_shot = q R (P_LO + P_signal(t) + P_ASE,2pol)`.

Therefore, split shot into LO, signal and ASE terms without introducing
extraneous factors of two. ReceiverNoise's thermal/electronic input-referred
noise density is `i_th [A/sqrt(Hz)]` for each differential I/Q branch,
so its PSD is `i_th^2`.

Let `N_ASE,pol [W/Hz]` be the ASE PSD in the polarization beating with the LO,
and `H_e[k]` the *actual sampled FFT response of the electrical filter*.
Then the variance of either I or Q current from the LO–ASE beat is exactly

`var(I_LO-ASE) = (R^2 * P_LO / 2) * N_ASE,pol * df * sum_{ASE-occupied FFT bins} |H_e[k]|^2`.

`NoiseBudgetAnalyzer` calls the existing
`OpticalNoise.coherent_current_variance` and
`ReceiverNoiseStatistics.voltage_variance` methods. These are the same
normalizations already validated against the FOC `CoherentFrontend`.
All five reported variances are input-referred current^2 in **one** branch,
AFTER the same electrical filter. Multiply by `transimpedance_ohm**2` for
each physical voltage variance; the TIA gain does not change SNR.

The full **physical** ASE power is `P_ASE,2pol = 2*N_ASE,pol*B_optical_ase`.
This is used in the shot term, including ASE outside the numerical grid and
outside the electrical LPF. LO–ASE instead sees only occupied sampled optical
frequencies *and* frequencies passed by `H_e`. No out-of-band ASE is aliased.

`NoiseBudget.dominant_source` compares three **grouped** families:
`thermal`, `shot` (shot_LO + shot_signal + shot_ASE), and `lo_ase`. The more
detailed `contributions` and `source_fractions` distinguish five origins.
A regime map **does not** indicate the BER or ADC feasibility by itself.

## Distinction between OSNR, electrical waveform SNR and BER

Conventional optical OSNR uses signal power divided by ASE power in **two**
polarizations within a 12.5 GHz (about 0.1 nm) reference band:

`OSNR = P_signal / (2 * N_ASE,pol * B_ref)`.

There is no LO, shot or thermal noise in the OSNR definition. A model with
no ASE and a nonzero signal has infinite OSNR even when thermal/shot noise
cause a finite electrical SNR.

The reported electrical **waveform** SNR is

`mean(i_I,signal^2 + i_Q,signal^2) / (var(noise_I) + var(noise_Q))`,

where deterministic desired signal is filtered by the same LPF. This measure
is appropriate for examining receiver noise regimes; **it is not the
post-matched-filter, symbol-spaced, equalized decision SNR**, and it does not
account for deterministic ISI as noise. There is no direct automatic
`BERAnalyzer` integration for the complete filtered, possibly interpolated
symbol receiver yet. Users must calculate decision-time noise statistics and
ISI consistently before making BER predictions.

## Physical and numerical boundaries

- The present LO–ASE variance requires **constant complex CW LO at the grid
  reference frequency**, with no frequency offset or phase noise. The method
  raises for an incompatible LO with nonzero ASE. General LO offset requires
  shifting ASE frequency support relative to the LO before filtering.
- The receiver assumes an ideal balanced I/Q hybrid and identical electrical
  filters on I and Q. All desired signal samples are SP.
- ASE modeled in `OpticalNoise` must cover the *whole* OSNR reference band
  to report conventional OSNR. `OpticalNoise` currently represents one flat
  ASE band only. Optical filters, nonflat ASE, noise bins and filter cascades
  are future components.
- The shot model includes all ASE power at the physical optical input.
  It does **not** yet include photodiode saturation, TIA saturation,
  signal-dependent detection efficiency, ADC clipping or correlated quantum
  noise. The high-LO Gaussian shot approximation is not valid in every
  extreme low-photon or highly amplified regime.
- `ReceiverNoiseStatistics` models the shot signal as locally white even if
  its intensity is time-varying. The scalar budget reports *time-averaged*
  variances, not cyclostationary decision-time variances or cross-sample
  covariances.
- A sampled LPF cannot undo aliasing introduced by an insufficient sample
  frequency. The optical sample rate must resolve all beat terms relevant
  to the considered electrical filter. The Bessel4 impulse response has
  a numerical Nyquist truncation; predictions converge with increasing fs.
- No optical filter is included. One should not assume it improves a
  properly filtered, ideal balanced coherent receiver: its usefulness will
  depend on ASE shot contribution, adjacent WDM channels, physical optical
  demultiplexing and signal distortion.

## Validation

- `tests/test_noise_budget.py`: finite closed forms, 2-pol ASE shot, same
  OSNR/different SNR under LO sweep, thermal/shot/LO–ASE regimes,
  rectangular and Bessel LPF, 64 versus 128 GSa/s convergence,
  broad-band ASE shot vs restricted LO beat, reproducibility,
  and Monte Carlo filtered I/Q variance.
- `notebooks/instruments/noise_budget.ipynb`: executable diagnostics, two
  complementary regime maps and analytic-versus-Monte-Carlo validation.

See also [EDFA and ASE](edfa_ase.md),
[amplified link](amplified_link.md), and Essiambre *et al.*,
*JLT* **28**, 662–701 (2010), Appendix B and Section IX-A.
