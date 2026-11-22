# EDFA and amplified spontaneous emission (ASE)

**Implemented in FOC version 2026-11-15; first-generation flat-gain model.**

## Scope, power units, and assumptions

- `OpticalSignal.samples` and each component of `JonesOpticalSignal` are complex envelopes [sqrt(W)]. `EDFA` has a frequency-flat **power gain** `G=10**(gain_db/10)`, so it multiplies the electric field by `sqrt(G)`.
- `noise_figure_db` specifies the input-referred physical **noise factor** `F=10**(NF_dB/10)` for an ideal phase-insensitive optical amplifier. The model includes the finite-gain `1/G` term:

  \[ F=\frac{1+2n_{\mathrm{sp}}(G-1)}{G}, \qquad
     n_{\mathrm{sp}}=\frac{FG-1}{2(G-1)}. \]

  The code enforces `n_sp >= 1`; the ideal high-gain NF tends to 3.0103 dB, but at finite gain the exact limit is `10*log10(2-1/G)` dB.
- For a **single polarization** the ASE spectral density is

  \[ N_{\mathrm{ASE,pol}} = n_{\mathrm{sp}}h\nu(G-1)
     =\tfrac12 h\nu(FG-1) \quad [\mathrm{W/Hz}]. \]

  **There is no extra factor of 2 here.** An ideal unpolarized EDFA emits the same independent circular complex ASE in both orthogonal polarizations. Total optical ASE across bandwidth `B` is `P_ASE,2pol=2*N_ASE,pol*B`.
- `nu` is `SimulationGrid.optical_reference_frequency_hz`, which is **required**. The carrier is not sampled. The model approximates `h*nu`, gain, and NF as constant over the full modeled ASE spectrum; small laser/WDM offsets do not change the ASE density in this version.
- `ase_bandwidth_hz=5e12` is a **deliberate broadband, flat-spectrum idealization**, not the numerical sampling rate. No amplifier population dynamics, pump, saturation, Raman, gain tilt, polarization-dependent gain, or non-Gaussian ASE are modeled. This model is appropriate for linear chains and as the starting point for sampled-field nonlinear propagation.

## Two representations without touching `OpticalSignal`

### Statistical mode (default)

```python
from foc import EDFA, Laser, SimulationGrid

grid = SimulationGrid(64e9, 2**14, optical_reference_frequency_hz=193.4e12)
signal = Laser(power_dbm=-20).emit(grid)
edfa = EDFA(gain_db=20, noise_figure_db=5, seed=101)
output = edfa.amplify(signal, mode="statistical")

assert output.noise is not None  # OpticalNoise
# output.signal contains the *amplified deterministic field* only.
psd = output.noise.psd_per_pol_w_per_hz
osnr_db = 10 * __import__("math").log10(output.noise.osnr(output.signal.average_power))
```

`OpticalNoise` holds (1) per-polarization PSD [W/Hz], (2) physical optical bandwidth [Hz], and (3) band-center offset from the absolute optical reference [Hz]. It computes band-limited noise power, standard OSNR with **two** ASE polarizations and **one** signal-power numerator, and supports linear gain/loss and addition of independent contributions with the **same** frequency support.

For a linear chain of EDFAs:

```python
stage_1 = EDFA(gain_db=15, noise_figure_db=5).amplify(signal)
stage_2 = EDFA(gain_db=12, noise_figure_db=5).amplify(
    stage_1.signal, noise=stage_1.noise
)
# N_out = G2 * N1 + N_ASE,2  (per polarization)
```

The **signal power** is available from `stage_2.signal.average_power`; the separate ASE power is in `stage_2.noise`. Do not confuse total signal-plus-ASE power with the optical signal power used in conventional OSNR.

### Sampled mode (Monte Carlo)

```python
sampled = edfa.amplify(signal, mode="sampled")
assert sampled.noise is None  # no duplicate statistical contribution
received_field = sampled.signal  # now contains sampled ASE
```

Noise samples represent the ASE **only inside the `SimulationGrid` Nyquist bandwidth**, excluding all out-of-band ASE instead of aliasing it. For every included frequency bin, the FFT coefficient is independent and circular complex Gaussian. A fully occupied complex Nyquist band with sample rate `fs` gives

\[ \mathbb E[|n[k]|^2]=N_{\mathrm{ASE,pol}}f_s,\qquad
   \mathrm{var}(\Re n[k])=\mathrm{var}(\Im n[k])=\frac{N_{\mathrm{ASE,pol}}f_s}{2}. \]

`OpticalNoise.sampled_power_w(grid, polarizations=1|2)` calculates the expected sample power, accounting for bin discretization. For Jones fields `EDFA` independently creates ASE for **both** components; for SP fields only the copolarized field is sampled. Unmodeled out-of-band ASE cannot be used for downstream saturation in sampled-only mode.

To switch from an accumulated **statistical** chain to receiver Monte Carlo:

```python
sampled_output = stage_2.materialize(seed=2026)
assert sampled_output.noise is None
```

`materialize()` refuses a second conversion. When **nonlinear signal–ASE interaction** matters, samples must instead be introduced at **each relevant EDFA** *before* the nonlinear span; adding everything just before the receiver is not equivalent. There is no statistical/sampled hybrid (or VPI-style Noise Bins) in this first version.

## Connection with `CoherentFrontend` and BER

The actual FOC optical hybrid uses

\[ i_I+j i_Q = \mathcal R (E_s+n_{\mathrm{ASE}})E_{LO}^*. \]

For a constant LO at the *simulation reference frequency* and an electrical filter `H[k]` in FFT order:

\[ \sigma^2_{I,\mathrm{ASE}}=\sigma^2_{Q,\mathrm{ASE}}
  = \frac{\mathcal R^2P_{LO}}{2}N_{\mathrm{ASE,pol}}\,\Delta f
    \sum_{k\ \mathrm{in\ ASE\ band}}|H[k]|^2 . \]

The factor `1/2` is the split of **one complex polarization's** noise power between I and Q. There is no second ASE polarization entering the SP frontend. **Do not copy factors from other optical-hybrid normalizations** (including published formulas that use a different LO/hybrid convention).

`OpticalNoise.coherent_current_variance(grid, lo_power_w=..., responsivity_a_per_w=..., electrical_response=...)` implements this expression, returning a per-branch **current variance in A²**. `electrical_response` may use the real FOC `ElectricalLowPassFilter.frequency_response(grid)` (`N/2+1` rFFT bins) or all `N` FFT bins. A subsequent TIA scales this variance by its **power gain** (transimpedance squared), and the amplitude normalizer by the inverse squared reference gain. Only after these steps should the variance be supplied to `BERAnalyzer.semi_analytical()` in **normalized symbol² units**.

As currently implemented, the method assumes a **constant LO at zero frequency offset**, a time-invariant real electrical filter, no shot or thermal noise, and **sampling directly at modeled grid instants**. Noninteger symbol sampling requires propagating sample covariance through `SymbolSampler` interpolation; it is not modeled automatically here. Additional shot/thermal noise remains the responsibility of `ReceiverNoise` and **must not** be added twice.

## Validation

`tests/test_edfa.py` checks: finite-gain NF conversion; theoretical PSD; scalar and Jones power; 2-pol independence; broadband/sampled bandwidth distinction; stage-by-stage PSD accumulation; Monte Carlo cascade vs statistical predictions; deterministic seeded realizations; coherent LO–ASE variance before and after rectangular/Bessel electrical filtering; and QPSK BER agreement between Monte Carlo and semianalytical evaluation in an explicitly idealized one-sample-per-symbol system.

Reproduce representative results in [`../notebooks/components/edfa.ipynb`](../notebooks/components/edfa.ipynb).

## Physical references

- Essiambre *et al.*, “Capacity Limits of Optical Fiber Networks,” *JLT* **28**(4), 662–701 (2010), Secs. III-C, IX-A, IX-B and Appendix B. The OSNR in their Eq. (33) contains ASE in **two** polarizations; Appendix B demonstrates cancellation of signal–ASE/ASE–ASE beating for an ideal balanced coherent receiver.
- The course's Optical Amplifiers slides: finite-gain gain/noise figure, ASE PSD and link OSNR conventions.
- VPItransmissionMaker *Optical Systems*, Ch. 5, discusses broadband statistical ASE and Noise Bins as a possible **future** extension; not implemented here.
