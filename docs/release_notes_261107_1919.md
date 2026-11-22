# FOC Simulator — Release 261107_1919

## Purpose

Add one focused, physically motivated **coherent-receiver BER study** using
the existing BERAnalyzer, Gaussian ReceiverNoise and receiver-chain modules.
There are **no changes to simulator source code or physical/DSP components**.

## New executable simulation

`notebooks/simulations/coherent_receiver_ber.ipynb` investigates **uncoded
16-QAM BER versus LO optical power** in a known-reference receiver:

- 10-GBd QAM on an 80-GSa/s numerical grid; 65,536 symbols and 262,144 bits
  per LO setting, with a smooth temporal-RC pulse and no fiber/ASE effects.
- Balanced coherent detector with 0.8-A/W responsivity, independent I/Q
  Gaussian shot/thermal currents (thermal density: 20 pA/sqrt(Hz)), 500-V/A
  TIAs, 20-GHz ideal electrical low-pass filters, and ideal ADCs.
- Exactly **grid-aligned** known symbol timing, so no fractional interpolation
  noise covariance is silently ignored.
- Physical known-gain normalization at each LO optical power: no implicit
  fit to the transmitted QAM symbols.
- Complete Monte Carlo bit counting, conditional Gaussian integration about
  the **actual noiseless filtered symbols**, and an ideal-AWGN analytical
  reference. The latter is not assumed to be exact when filtering introduces
  deterministic symbol distortion.

## Physical interpretation and validation

The ideal balanced-detector shot-noise PSD is
`q*R*(P_signal(t)+P_LO)` [one-sided A²/Hz]; the thermal PSD is the
square of the input-referred differential noise amplitude density. Dividing
the post-TIA/filter variance by squared signal gain reveals:

- thermal normalized variance scales approximately as `1/P_LO`;
- shot normalized variance approaches a finite floor at high LO power;
- with the chosen parameters, the theoretical shot/thermal crossover is
  approximately **3.12 mW** LO power.

The notebook calculates the sampled filter's equivalent noise bandwidth,
checks the independent mean shot/thermal variance budget against the actual
`ReceiverNoiseStatistics` prediction, compares semi-analytical against Monte
Carlo bit errors at **seven** LO settings, verifies exact-grid sampling and
LO-independent noiseless normalization, and embeds one two-panel figure. The
BER axis is logarithmic. No independent receiver functionality was changed.

## Boundaries and remaining work

- This is **an idealized receiver-physics experiment**, not a hardware link
  specification: synthesized optical QAM waveform, Gaussian shot-noise
  approximation, noncausal FFT LPF, ideal ADC, no ASE, no nonlinear transmitter
  or fiber propagation, and no carrier/timing recovery.
- The Monte Carlo error intervals are illustrative and use approximate
  binomial uncertainty; per-word errors need not be statistically independent.
- Fractional/off-grid symbol sampling requires propagation of the colored
  noise covariance through the interpolation weights. The existing instrument
  deliberately does not infer this automatically.
- A dedicated **Monte Carlo convergence/precision** notebook remains a
  possible later study.

## Installation and verification

```bash
python -m pip install -e ".[notebooks,dev]"
python -m pytest -q
```
