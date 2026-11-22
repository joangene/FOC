# FOC Simulator — Release 261107_1517

## Purpose

Add a standalone **BERAnalyzer** instrument with three complementary
estimators, without modifying transmitter, receiver or existing instrument
behavior. The methods agree on an ideal AWGN reference but deliberately answer
different questions once deterministic distortion or finite Monte Carlo
statistics are involved.

## New instrument and notebook

- `src/foc/instruments/ber_analyzer.py`: `BERAnalyzer` and immutable
  `BERResult`, exported from `foc.instruments` and `foc`.
- **Analytical**: exact Gaussian hard-decision BER for equiprobable square QAM,
  respecting FOC's $\pm 1$ axis normalization and Gray labeling. Input is
  electrical $E_s/N_0$ in dB.
- **Semi-analytical**: Gaussian decision-region integration about each
  noiseless received symbol; accepts deterministic distortion and independent
  per-quadrature, per-symbol conditional noise variances.
- **Monte Carlo**: actual error count using the existing QAMDemapper and the
  transmitted Gray bits; exposes error count and number of tested bits.
- `notebooks/instruments/ber_analyzer.ipynb`: self-contained equations,
  executed comparison of all three methods versus $E_s/N_0$ (including
  finite-sample uncertainty bars), and a distortion experiment. Both figures
  are embedded for immediate inspection.

## Cross-checks

- Exact AWGN results checked against **independent closed-form formulas**
  for QPSK and Gray 16-QAM across low and high SNR values.
- Analytical, semi-analytical and Monte Carlo predictions compared for
  QPSK, 16-QAM and 64-QAM; finite error counts checked statistically.
- Distorted noiseless constellations with per-symbol unequal I/Q variances
  compared to Monte Carlo draws, and the zero-variance limit compared with
  actual hard demapping.
- **End-to-end optical receiver test**: Gaussian shot/thermal current noise
  before TIA, ideal electrical LPF, ideal ADC, grid-aligned symbol sampling,
  known-gain normalization, and actual Gray bit decisions. Semi-analytical
  variance follows the receiver-noise prediction through LPF and gain.
- Existing full regression suite and executable BER notebook checked before
  release. Existing notebooks and receiver behavior remain unchanged.

## Explicit limitations and next validations

- The current Gaussian conditional model does **not** support non-Gaussian
  shot-counting laws, ASE or unknown noise statistics.
- For **fractional/off-grid symbol sampling**, filtered-noise correlations
  must be propagated through the sampler's interpolation weights before the
  semi-analytical variance is valid. No hidden automatic conversion is made.
- The Monte Carlo method reports a point estimate, not a convergence study or
  confidence interval. A separate Monte Carlo precision/convergence notebook
  is a possible subsequent educational addition.
- Matched filtering, fiber propagation, phase/timing recovery and forward
  error correction remain outside this release.

## Installation

From the extracted inner `FOC` folder:

```bash
python -m pip install -e ".[notebooks,dev]"
python -m pytest -q
```
