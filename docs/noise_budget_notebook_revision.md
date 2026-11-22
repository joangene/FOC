# Noise budget notebook pedagogical revision

Revision: `FOC_261115_2030`. Source version: `FOC_261115_2000`. The physics implementation and its interfaces are **unchanged**.

Notebook: `notebooks/instruments/noise_budget.ipynb`

- Replaces two categorical 2D noise-regime maps with a thermal-to-shot LO sweep without ASE and two gain sweeps with a single EDFA.
- Retains the OSNR-versus-electrical-SNR plot and the five-component variance stackplot.
- Replaces the redundant three-bar Monte Carlo comparison with absolute variances, signed relative errors and the same numerical assertion.
- Adds explicit model assumptions, observables, physical interpretations, pitfalls, and discussion questions before and after experiments.
- Retains CW input to isolate noise physics. QAM, optical filtering, ISI and BER belong to the next practice.

Validation: execute all notebook cells using nbclient, run the full existing test suite.

Archive version: `FOC_261115_2030`; all 678 regression tests from the source code are preserved.
