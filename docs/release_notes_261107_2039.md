# FOC_261107_2039 — visual validation of measured-analytical BER

Incremental release based on `FOC_261107_2023`. The simulator's four BER
estimators and the receiver/transmitter implementations are unchanged.

## Added experiment

The independent instrument notebook `notebooks/instruments/ber_analyzer.ipynb`
now contains a third experiment, **four BER estimators under controlled ISI**.
Its calculation uses `BERAnalyzer.analytical_measured` for the first time in a
notebook, rather than merely documenting the new method.

For 16-QAM, `r[k] = s[k] + h*s[k-1] + n[k]`, with independent I/Q Gaussian
noise variance `0.012` and `h` from `0` to `0.45`, it compares:

- Ideal AWGN analytical BER (unchanged horizontal reference).
- Measured-analytical BER from noisy per-transmitted-symbol moments.
- Semi-analytical BER conditional on every noiseless distorted symbol.
- Monte Carlo BER from actual Gray decisions.

Each point uses 100,000 16-QAM symbols (400,000 bits). The figure uses a
logarithmic BER axis. The same transmitted sequence and noise realization
are reused across ISI settings. The notebook includes executed figure output,
and `ber_analyzer_isi_comparison.png` is included for quick inspection.

At `h=0.45` the four BER results are approximately `0.000879`, `0.13054`,
`0.16965` and `0.16946`, respectively. This exposes the limitation of
approximating symbol-conditioned ISI mixtures by one Gaussian distribution.

## Scope

The ISI channel is an explicit synthetic one-tap discrete-time model used
to validate BER estimators; it is not presented as an implementation of any
particular optical or electrical filter. The future OFT practical notebook
remains a separate deliverable, outside the FOC simulator.
