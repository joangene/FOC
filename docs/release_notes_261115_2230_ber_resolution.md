# FOC_261115_2230 — Optical-filter notebook Monte Carlo resolution

This is a documentation/notebook-only update based on FOC_261115_2100. Physics models and Python APIs remain unchanged. All 707 regression tests still pass.

Changed `notebooks/examples/optical_filter_tradeoffs.ipynb`:

- Raised the MC frame from 2,048 to 32,768 symbols (N=2**18 at 8 samples/symbol).
- Added more optical filter bandwidth points near the QPSK and 16-QAM ISI/error transitions.
- Stopped displaying a constant fake BER floor for zero-error samples.
- The first zero-error setting of each format is instead indicated by an open downward triangle at the exact one-sided binomial 95% upper confidence bound `1-0.05**(1/N_bits)` (approximately 3/N_bits). Other zero-error settings are not connected into a BER curve.
- Clarified the difference between a measured, nonzero BER and a zero-error confidence bound, including the limitations of low-count MC.
- Preserved the deterministic EVM comparison and its explanation.

Important: a measured BER from only one or a few errors has considerable relative uncertainty; the plotted point is a Monte Carlo estimate, not a precise prediction. At large optical bandwidths the current QPSK and 16-QAM error rates can be too small to measure efficiently by brute-force MC, even with this increased sample size. Use a semi-analytical BER estimator or a purposeful reduction in SNR when very-low-BER curves are needed across a wide range of bandwidths.
