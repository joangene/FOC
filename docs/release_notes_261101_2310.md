# FOC Simulator — Release 261101_2310

## Purpose

Consolidate a **complete FOC distribution** with the first electrical
channel-selective coherent receiver and an executable two-channel WDM
demonstration. The previously released FOC archives are unchanged.

## New individual component

`ElectricalLowPassFilter(cutoff_frequency_hz)` accepts a real
`ElectricalSignal(unit="V")`, applies the ideal FFT response

$$
H(f)=\begin{cases}1,& |f|\le f_c,\\0,&|f|>f_c,\end{cases}
$$

and returns voltage samples on exactly the same `SimulationGrid`. It does
not alter units, amplitude or phase within the passband. The cutoff must
be positive and strictly below `fs/2`. Its transfer function and source
are in `notebooks/components/electrical_low_pass_filter.ipynb` and
`src/foc/components/electrical_low_pass_filter.py`.

**Numerical limit:** the filter acts on already-sampled data, assumes a
periodic record and is noncausal with zero group delay. It cannot prevent
aliasing that the simulation grid has already introduced and is not a
hardware analog anti-aliasing model.

## Updated CoherentReceiver system

- `lpf_i` and `lpf_q` are optional, independently injectable filters,
  placed **between each TIA and ADC**. `None` (default) preserves the
  earlier receiver's behavior.
- `ReceptionTrace` additionally exposes `filtered_i` and `filtered_q`.
  When a filter is absent, the corresponding `filtered_*` object *is* its
  `voltage_*` object; no hidden transform is introduced.
- The frontend, TIA, ADC, known-time sampler, positive real amplitude
  normalizer and hard Gray demapper retain their previous mathematical models.

## Executable two-channel optical WDM simulation

`notebooks/simulations/wdm_coherent_receiver.ipynb` uses:

| | Channel A | Channel B |
|---|---|---|
| Modulation | 16-QAM | 64-QAM |
| Rate | 32 GBd | 40 GBd |
| Relative optical carrier | −40 GHz | +40 GHz |
| Laser input power | 0 dBm | −1 dBm |
| Pulse | RC, β=0.2 | RC, β=0.2 |

The optical signals share an `fs=256 GSa/s`, `N=8192` grid and add as
complex optical fields. The LO is tuned to either channel; the unwanted
channel beats at the signed 80 GHz separation and is suppressed by a
28 GHz ideal electrical LPF on each I/Q branch before the ADC.

| Selected channel | Without electrical LPF | With 28 GHz electrical LPF |
|---|---:|---:|
| A (16-QAM) | 74.63 % EVM RMS | **0.26 % EVM RMS** |
| B (64-QAM) | 111.74 % EVM RMS | **0.37 % EVM RMS** |

EVM compares normalized measurements with the *known transmitted* symbols;
the fixed positive real reference gain follows from known laser powers,
responsivity, TIA gain and transmitter scaling, not fitted data. The notebook
includes an optical OSA spectrum, two signed electrical beat spectra, six
constellation plots and voltage eye comparisons. It introduces no noise or
BER measurement.

## Tests and execution

- `490` pytest cases pass, including true two-channel WDM selection with
  both LO choices and untouched earlier receiver regressions.
- `24` executable notebooks and `135` code cells run without errors.
- Notebooks retain their plotted outputs and use standard VS Code/Jupyter
  Markdown maths. Results were visually inspected.

## Deliberate omissions

This is still the **basic known-reference** receiver. There is no carrier
phase/frequency estimation, AGC, matched filtering, noise (ASE, shot or
thermal), physical electrical-filter response, dispersion or fiber link.
These remain distinct intermediate/advanced blocks for later sessions.

## Installation

Open the extracted inner `FOC` directory:

```bash
python -m pip install -e ".[notebooks,dev]"
python -m pytest -q
```

Restart the Jupyter kernel after installation. Start with
`notebooks/simulations/wdm_coherent_receiver.ipynb` for the new results.
