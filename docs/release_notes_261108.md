# FOC_261108 — periodic test patterns and ISI-aware BER

Incremental release based on `FOC_261107_2052`.

## BitGenerator

- Backward-compatible default: `BitGenerator(seed=...)` still generates independent Bernoulli bits using NumPy.
- New `mode="prbs"`: maximal-length binary LFSR, period `2**order - 1`.
- New `mode="debruijn"`: LFSR-derived binary De Bruijn cycle, period `2**order`, containing the all-zero word.
- Both periodic sources accept orders 1–30, a nonzero initial state, and continuous generation across successive calls. `period` reports the cycle length.
- Exhaustive small-order checks verify cyclic word coverage, phase choices, and repeatability.

## Notebook organization

- Renamed `notebooks/simulations` to `notebooks/examples`; updated active documentation links. Historical release notes retain the old path names.
- Extended `notebooks/components/bit_generator.ipynb` with periodic-source theory and executable coverage checks.
- Added `notebooks/examples/bit_patterns_isi_ber.ipynb`: binary pattern coverage, QPSK symbol-aligned contexts, and semi-analytical BER bias for a channel with two-symbol ISI memory.

## Technical finding

A binary De Bruijn cycle guarantees all *bit-aligned* words of the chosen order. It does **not** necessarily guarantee that all QAM-symbol-aligned neighborhoods appear equally often. In the new QPSK example, real ISI gives exact full-period semi-analytical averaging, whereas complex ISI can retain a deterministic symbol-phase bias. Averaging both two-bit grouping phases eliminates that bias for the **specific** example. A genuinely symbol-alphabet De Bruijn sequence would provide the relevant context coverage directly.

Periodic test patterns can reduce deterministic pattern-sampling error in conditional BER estimation. They do not remove statistical uncertainty when BER is measured by Monte Carlo counting of noise-induced errors.
