# FOC 2026.11.15.2000 — NoiseBudgetAnalyzer

**Baseline:** FOC_261115_1226; all existing component and public SP/DP signal
APIs preserved. No optical filter, dispersion, nonlinear fiber or receiver-DSP
changes.

- New `foc.instruments.NoiseBudgetAnalyzer` and immutable `NoiseBudget` result,
  exported from `foc`.
- Separate I/Q balanced branch noise current variances after the electrical LPF:
  thermal, shot from LO, shot from signal, shot from *full 2-pol broadband ASE*,
  and the LO–ASE beat from the **copolarized** ASE.
- Grouped regime label (`thermal`, `shot`, `lo_ase`), detailed source fractions,
  conventional 12.5-GHz OSNR, and electrical **waveform** SNR (not BER/SNR at
  decisions). Implemented by reusing the already-validated `ReceiverNoise`
  and `OpticalNoise` statistics.
- Reproducible Monte Carlo `sample_voltages()` returns I/Q voltage waveforms,
  without losing out-of-band ASE shot power or double-counting optical noise.
- Five figures in `notebooks/instruments/noise_budget.ipynb`, including a
  thermal/shot baseline without EDFA and a single-EDFA regime map.
- New tests: analytical normalization, filter response, optical versus
  electrical noise bandwidth, LO sweep, sample rate independence and Monte
  Carlo physical variance; 678 suite tests in total.

See [noise budget documentation](noise_budget.md) for limitations, especially
constant LO, mean ASE shot approximation, no optical filtering, and the
important distinction between waveform SNR and decision-point SNR/BER.

**Subsequent notebook revision:** see [noise_budget_notebook_revision.md](noise_budget_notebook_revision.md) for the revised figures and pedagogical narrative.
