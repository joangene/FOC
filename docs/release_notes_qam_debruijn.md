# FOC — QAM-alphabet De Bruijn extension (2026-11-08)

This release is a complete FOC simulator distribution; it supersedes the
previous package for this exercise without altering the existing binary
source modes or the QAM mapper interface.

## BitGenerator

- Retains `random`, binary `prbs` and binary `debruijn` modes with
  `bits_per_symbol=1` by default.
- Adds `bits_per_symbol=b` to `debruijn`. It constructs a cyclic sequence
  over `M=2**b` integer labels and serializes the labels MSB-first.
  A period contains `M**order` symbols and `b*M**order` bits. The
  property `period` is in bits; `period_symbols` is in labels.
- `seed=0` selects the first label for the nonbinary alphabet;
  increasing the seed rotates the cycle by whole symbols. Binary
  LFSR modes retain their original nonzero-seed behavior.
- Nonbinary periods are capped at `2**20` symbols to limit allocation.
  PRBS remains a binary construction; a binary PRBS can be grouped into
  QAM symbols by the unchanged `QAMMapper`.

## Notebooks

- `notebooks/components/bit_generator.ipynb` demonstrates and verifies
  complete three-symbol context coverage for QPSK and 16-QAM.
- `notebooks/examples/bit_patterns_isi_ber.ipynb` compares random bits,
  binary PRBS and **QPSK-symbol** De Bruijn for equal bit budgets. Its
  reference semi-analytical BER uses an exhaustive finite-memory ISI
  model. A separate diagnostic shows how binary De Bruijn can bias a
  symbol-aligned context distribution for a chosen bit phase.
- Generator order is selected with respect to the transmitted bit
  budget and the number of QAM symbols in the relevant ISI context.

## Scope of the BER result

Under two preceding-symbol taps, cyclic boundaries, equiprobable QPSK
and known Gaussian noise statistics, a **complete order-3 QPSK De Bruijn
cycle** (64 symbols, 128 bits) visits all 64 three-symbol neighborhoods
once. It reproduces the exhaustive conditional BER without finite-pattern
weighting bias. It does **not** remove Monte Carlo sampling uncertainty
or guarantee exhaustive coverage for a physically longer-memory channel.

See [reference.md](reference.md) and the accompanying notebook
interpretations for use and limitations.
