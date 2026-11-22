# FOC_261107_2052 — LPF bandwidth versus physical receiver BER

Incremental release based on `FOC_261107_2039`. **No simulator API or
implementation component was changed.** The new study exercises the existing
full coherent-receiver chain and the four existing `BERAnalyzer` estimators.

## Added reproducible validation

- `notebooks/simulations/coherent_receiver_lpf_bandwidth.ipynb`: sweeps
  the electrical LPF cutoff in a 16-QAM 10-GBd coherent receiver.
- Noise is injected as shot/thermal current **before** the physical TIA/LPF.
  The post-filter normalized decision-time noise variance is predicted from
  the actual LPF response and independently checked against sampled noise.
- A periodic Nyquist raised-cosine pulse (`beta=0.3`, span 14 symbols) at
  8 samples/symbol makes filtering-related ISI visible without fractional
  sample interpolation. Transmitted bits, LO power and noise seed are fixed
  throughout the cutoff sweep.
- The four BER curves compare ideal-AWGN analytical, measured analytical,
  conditional semi-analytical and actual Monte Carlo bit errors. Further
  figures separate deterministic EVM from physical noise variance and show
  three post-LPF received constellations.
- `tests/test_lpf_bandwidth_study.py`: an end-to-end regression asserting
  a nonmonotonic BER bandwidth tradeoff, filtered noise-statistics accuracy,
  and agreement between Monte Carlo and conditional Gaussian integration.

## Main result

With the documented example powers/noise and a fixed sequence of 32,768
16-QAM symbols (131,072 bits), the minimum *sampled* semi-analytical BER is
near **5.75 GHz**, below the nominal RC single-sided spectral bandwidth
6.5 GHz. A narrower LPF gives high ISI; a wider LPF admits excess noise.
The optimum is specific to these settings, not a general design constant.

## Boundaries and portability

The electrical LPF remains FOC's ideal zero-phase periodic FFT filter, not
a causal analog device. The optical waveform is an ideal linearly generated
RC-QAM field. Off-grid fractional symbol timing would require interpolation
noise covariance not supplied by this study. The study is **FOC simulator
validation**, not the future dedicated OFT student-practice notebook.
