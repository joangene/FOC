# FOC_261107_2023 — measured-analytical BER

This is an incremental simulator release based on `FOC_261107_1919`.
No OFT course/practice notebook is included or changed.

## Added

- `BERAnalyzer.analytical_measured(received=..., transmitted_bits=...,
  distribution="gaussian")`, also selectable with
  `estimate("analytical_measured", ...)`.
- Group noise-affected normalized receiver decision samples by the **sent**
  complete QAM Gray word; calculate class-specific I/Q means and unbiased
  variances, and integrate Gaussian marginal probabilities over the existing
  hard-decision regions. Empirical class frequencies determine the average.
- Each transmitted class needs at least two instances to estimate variance.
  No receiver gain, threshold or clock adaptation is introduced.
- Documentation of how this differs from ideal analytical, semi-analytical
  and Monte Carlo estimators. The name intentionally does not specify the
  distribution: future chi-squared-type laws are not implemented here.
- Six new regression cases: three QAM orders in pure AWGN, deterministic
  distortions/Gray labels, ISI mixture limitations, and input/law validation.

## Unchanged

- Existing public estimator names and call signatures.
- `BERAnalyzer.analytical` stays the **ideal AWGN** reference.
- `BERAnalyzer.semi_analytical` retains conditional integration about each
  noiseless distorted symbol, with supplied decision-time noise variances.
- `BERAnalyzer.monte_carlo` continues to count actual decoded bit errors.
- All transmitter and coherent-receiver physical models.

## Important assumption

The measured method currently assumes **Gaussian I/Q marginal distributions
for each transmitted QAM class**. ISI can create mixtures of Gaussians, so
the measured means and variances alone do not determine the exact BER;
especially far-tail extrapolations may differ from conditional and empirical
estimates. Requested `distribution="chi2"` raises `NotImplementedError`.
