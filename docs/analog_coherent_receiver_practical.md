# Practical: Coherent Optical Receiver

**Optical Fiber Communications — 2 November 2026**

**Objective.** Build a functional single-polarization coherent receiver and
recover the transmitted bits of a 16-QAM optical signal. Use AI-assisted
programming if helpful, but verify all equations, units and figures.

This is the **simple receiver**: symbol times are known, the transmitter and
local oscillator are initially **aligned in frequency and phase**, and the
positive real receiver amplitude gain is known. Carrier/timing
recovery, equalization, receiver noise and matched-filter design belong to
a later practical.

## Reference parameters

| Parameter | Value |
|---|---:|
| Modulation | 16-QAM, Gray labelled |
| Symbol rate | 32 GBd |
| TX laser power | 0 dBm |
| LO power | 10 dBm (unless varied) |
| Photodiode responsivity | 0.8 A/W |
| TIA transimpedance | 500 Ω |
| ADC | Ideal initially |
| Numerical grid | 256 GSa/s, 8192 samples |
| TX pulse | Time-domain raised cosine, transition factor 0.5 |
| Optical frequency difference | 0 Hz initially |
| Relative carrier phase | 0 rad initially |

Use the transmitter from the previous practical or implement an equivalent
ideal predistorted IQ transmitter. Preserve physical units throughout
the receiver. The modulation coordinates are peak-axis normalized to
[-1,+1], not normalized to unit average symbol energy.

## Task 1 — Coherent detection

Implement an ideal 90° hybrid followed by two balanced photodiode pairs.
For signal and LO envelopes in square-root watts, validate

$$
i_I+j i_Q=\mathcal R E_s E_{LO}^{*}.
$$

Display the I and Q photocurrent waveforms for at least ten symbol periods,
with the vertical axis in amperes or milliamperes.

**Questions:** Why do the signal and LO powers appear together? Why do
we obtain signed currents after balanced detection?

## Task 2 — From photocurrents to bits

Add a TIA, ADC, known-time symbol sampler, **amplitude normalizer** and
hard-decision 16-QAM demapper. Recover the transmitted Gray-labelled bits
with the original I-then-Q bit ordering.

Use a **known positive real gain** in the amplitude normalizer to convert
measured voltages to normalized QAM coordinates before the demapper.
For the ideal phase-aligned reference setup,

$$
g=\frac{Z_T\mathcal R}{2}\sqrt{P_TP_{LO}}
\quad[\mathrm{V/symbol}].
$$

Display the received constellation in volts and compare it with the
ideal 16-QAM levels. Verify whether all transmitted bits are recovered.

**Questions:** Where does the factor 1/2 originate? Why should amplitude
normalization and QAM decisions be implemented in separate blocks?

## Task 3 — Local-oscillator power and phase

1. Change LO power to 0, 10 and 20 dBm. Plot a suitable current or
   voltage amplitude metric versus LO power.
2. Change the LO phase from 0 to π/4 and display both constellations.
3. Normalize with the **same known real amplitude gain** and recover bits
   without any phase correction. Compare the error counts.

**Questions:** How should the electrical amplitude scale with LO power?
What is the geometric effect of LO phase on the constellation? Why does
amplitude normalization not correct it? Does increasing LO power improve
BER in this ideal noise-free receiver?

## Task 4 — ADC resolution and clipping

Compare the received constellations and recovered bits for:

- Ideal ADC.
- 1-bit and 3-bit ADCs with input range ±0.7 V.
- 8-bit ADC with input range ±0.35 V.

Show comparable I/Q scales and report the observed bit-error ratio.

**Questions:** Distinguish quantization from saturation. Can an apparently
distorted constellation still produce zero bit errors? Can additional
ADC bits compensate for an inadequate full-scale range?

## Task 5 — Known sampling-phase error

Repeat the hard decisions with sampling phase 0, 0.25 and 0.5
unit intervals. If time allows, sweep the phase between 0 and 0.5 UI
and plot the resulting bit-error ratio.

**Questions:** Which phase is optimal for the chosen pulse? Why does
sampling between symbol centers introduce decision errors even without
noise? Would an ADC with more bits solve this?

## Optional extension

Introduce a small optical-frequency difference between TX and LO and
observe the received constellation without compensating it. Explain
why the carrier rotates over the record and amplitude normalization
cannot correct it. No
frequency-offset estimator is required in this practical.

## Physical and numerical checks

- All optical envelopes are represented in sqrt(W), currents in A and
  analog/digital voltage equivalents in V.
- The modulation/decision alphabet is dimensionless and spans
  ±1 on each I/Q axis.
- Amplitude normalization uses a known **real** gain and never rotates I/Q.
- The ideal aligned receiver should recover every bit.
- Any numerical interpolation or quantization must be distinguished
  from a physical bandwidth or timing-recovery model.
- Make all plotted scales, units and assumptions explicit.
