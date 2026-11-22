# FOC Simulator — Release 261101_2007

## Purpose

Complete the **simple, phase-aligned coherent receiver** for the Optical Fiber
Communications class on 2 November 2026. This is a **complete FOC distribution**,
not a component patch; the previous `FOC_261101_1952` remains unchanged.

## Receiver composition

1. `CoherentFrontend`: optical signal/LO → balanced I/Q currents [A].
2. Separate `TIA` instances: photocurrents → physical I/Q voltages [V].
3. Separate `ADC` instances: ideal/quantized voltage-equivalent samples [V].
4. `SymbolSampler`: known-time `SampledSymbols(unit="V")`.
5. **`AmplitudeNormalizer`**: divide both axes by a known, strictly positive
   **real** gain to obtain `SampledSymbols(unit="normalized")`.
6. **`QAMDemapper`**: nearest ideal I/Q level and hard Gray-bit decisions,
   with absolutely no gain or carrier-phase adjustment.

`ReceptionTrace` now includes `.normalized` between `.sampled` and `.decided`.
Its `.reference_gain` is a positive real float.

## Breaking API changes since 261101_1952

- `QAMDemapper.demap(received, reference_gain=...)` becomes
  `QAMDemapper.demap(normalized)`, similarly for `.decide()`. The input must
  have `unit="normalized"`; raw volts/amperes are rejected.
- `CoherentReceiver.receive(..., reference_gain=G)` requires a **real positive**
  amplitude gain; complex gains are rejected explicitly.
- This basic receiver **does not correct a carrier phase difference**, even
  when it is known. Phase and frequency recovery will be separate advanced DSP.

Example:

```python
from foc import AmplitudeNormalizer, QAMDemapper

normalized = AmplitudeNormalizer().normalize(sampled, reference_gain=G_volts)
bits = QAMDemapper(16, Rs).demap(normalized)
```

## Physical conventions

For an ideal predistorted IQ transmitter with scale $a$, matched I/Q TIAs,
and TX/LO aligned in phase and frequency, the positive voltage gain is

$$
G=\frac{Z_T\mathcal R}{2}\sqrt{P_TP_{LO}}\,a\,10^{-IL/20}.
$$

For $Z_T=500\,\Omega$, $\mathcal R=0.8\,\mathrm{A/W}$,
$P_T=0\,\mathrm{dBm}$, $P_{LO}=10\,\mathrm{dBm}$, $a=1$, $IL=0$,
the gain is $G=0.6324555320$ V per normalized QAM coordinate.
The 16-QAM I/Q alphabet is $[-1,-1/3,+1/3,+1]$ on each axis; **no unit-energy
QAM rescaling** is performed.

## Notebooks and practical

- `notebooks/components/amplitude_normalizer.ipynb`: new standalone model.
- `notebooks/components/qam_demapper.ipynb`: normalized decision regions,
  no complex calibration.
- `notebooks/systems/coherent_receiver.ipynb`: phase-aligned ideal recovery,
  voltage/normalized constellations and black ideal crosses in ADC plots.
- `notebooks/simulations/analog_coherent_receiver.ipynb`: LO phase creates
  uncompensated rotation and BER; LO power, ADC clipping and sampling offset
  remain visible.
- `docs/analog_coherent_receiver_practical.md`: updated independent
  amplitude normalization, demapping and phase-misalignment task.

In the deterministic 4096-bit 16-QAM example, the ideal receiver has zero
bit errors. At phase zero, a 1-bit ADC with ±0.7 V gives 1043 errors;
3 bits with ±0.7 V gives zero; 8 bits with ±0.35 V gives 1005 errors
because of clipping. **No physical noise** is modeled in these examples.

## Validation

- **467 pytest cases passed** (complete suite).
- **22 executable notebooks / 124 code cells** executed successfully.
- Previous transmitter and instrument notebooks also re-executed.
- Receiver figures visually checked; notebook math remains VS Code-compatible.

## Deliberate limits and teaching plan

Shot and thermal noise and receiver BER/SNR are planned for the next class.
AGC/gain estimation, matched receive filtering, timing recovery,
carrier-frequency/phase recovery and equalization belong to later DSP sessions.
Fiber propagation and EDFA ASE remain future independent models.

## Installation (VS Code)

1. Extract this dated archive into its own folder.
2. Open the inner **FOC** directory in VS Code.
3. Run `python -m pip install -e ".[notebooks,dev]"`.
4. Restart the Jupyter kernel before executing notebooks.
