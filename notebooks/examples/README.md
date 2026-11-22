# Examples

- [OFT EDFA/ASE session — instructor reference](edfa_ase_session_instructor.ipynb) — **six fully executed reference figures** with physical derivations, noise-regime budgets, optical/electrical filter tradeoffs, conditional Gaussian BER and multi-span OSNR/BER. The guide has plots embedded and exports stand-alone PNG files. [Teacher notes](../../docs/oft_edfa_ase_instructor_guide.md).

- [Optical/electrical filter tradeoffs](optical_filter_tradeoffs.ipynb) — Gaussian optical filtering, LO–ASE versus ASE-origin shot noise, QPSK through 256-QAM BER, deterministic EVM, electrical LPF optimization, joint bandwidth map, cascaded ROADM narrowing.

- [Amplified Optical Link](amplified_optical_link.ipynb) — cascaded attenuation-only fiber spans and EDFAs; signal-power sawtooth, ASE, OSNR versus distance and amplifier spacing, statistical versus sampled ASE.

- [Analog Coherent Receiver](analog_coherent_receiver.ipynb) — known-reference
  16-QAM reception, LO power/phase, ADC and symbol timing.
- [WDM Coherent Receiver](wdm_coherent_receiver.ipynb) — two real optical WDM
  channels (16-QAM, 64-QAM), tuned LO, electrical channel selection, EVM,
  optical/electrical spectra and I/Q eye diagrams.
- [Coherent Receiver BER versus LO](coherent_receiver_ber.ipynb) — physical
  shot/thermal noise crossover, filtered symbol distortion and comparison of
  ideal AWGN, semi-analytical and Monte Carlo BER estimates.
- [Coherent Receiver BER versus LPF bandwidth](coherent_receiver_lpf_bandwidth.ipynb) —
  Nyquist raised-cosine 16-QAM, an end-to-end electrical LPF cutoff sweep,
  filtered shot/thermal variance, deterministic ISI/EVM, and ideal,
  measured-analytical, semi-analytical and Monte Carlo BER.
- [BER estimation: accuracy and limitations](ber_estimation_accuracy.ipynb) —
  compare four BER estimators in ideal AWGN and non-Gaussian ISI; quantify
  Monte Carlo sampling uncertainty and simulation-length requirements.
- [Bit patterns and ISI-aware BER](bit_patterns_isi_ber.ipynb) — compare random
  bits, binary PRBS and QPSK-symbol De Bruijn under real/complex ISI, with a
  diagnostic of binary pattern alignment.

This directory is for **curated, reusable studies** using the FOC models (e.g., DAC resolution versus modulation distortion, WDM channel spacing, or fiber-dispersion sweeps).

These examples reuse the existing components and systems; they contain no
separate implementation of the optical hybrid, electrical filtering or QAM DSP.

**Do not store generated research data and figure exports here.** Keep exploratory work, simulation output, and publication-specific studies in an external project that imports `foc`.
