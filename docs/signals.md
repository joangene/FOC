# Signals, units, and numerical conventions

FOC distinguishes **bits**, **symbols**, **electrical waveforms**, and **optical complex envelopes**. All numerical signal conventions are defined in `src/foc/core/`.

## Simulation grid

`SimulationGrid(fs, N)` has sampling rate `fs` in Hz, sample count `N` (power of two), time `t[n] = n/fs`, record duration `T = N/fs`, and FFT frequency bins in standard `np.fft.fftfreq` order.

Different WDM channels may use different symbol rates on the same time grid. **Samples per symbol need not be an integer.**

## Signal classes

| Type | Data | Units / interpretation |
|---|---|---|
| `BitSignal` | Bits (0/1) | Bit rate optional |
| `SymbolSignal` | Complex transmitted modulation symbols | Normalized axis levels, symbol rate in baud |
| `SampledSymbols` | Complex measured samples at specified symbol times | V, A or normalized, with baud rate and sampling times [s] |
| `ElectricalSignal` | Real sampled waveform on a `SimulationGrid` | `unit="normalized"`, `unit="V"`, or `unit="A"` |
| `OpticalSignal` | Complex sampled envelope on a `SimulationGrid` | sqrt(W), so `abs(A)**2` is instantaneous optical power (W) |

`QAMMapper` uses square QAM with each axis spanning [-1,+1], **not** average-unit-energy normalization. Separate electrical branches carry I and Q. The `DigitalScaler` adjusts their common normalized amplitude before the DAC; the DAC provides volts; the RFDriver supplies gain and bias.

The `CoherentFrontend` produces two real `ElectricalSignal(unit="A")` branches from an optical signal and optical LO. `EyeDiagram` and `ConstellationAnalyzer` accept these current units; `TIA` converts these to volts, and `ADC` digitizes the voltage-equivalent waveform.

The `Laser` inserts the relative optical carrier offset directly in the complex waveform (not separate carrier metadata). The `IQModulator` modulates this field physically and returns another `OpticalSignal`. Complex optical signals from independent channels on a shared grid can be summed to form WDM signals.

## Practical cautions

- A signal in sqrt(W) is an **optical field amplitude**, not an optical power time series. `abs(A)**2` is power.
- A linear voltage or complex-field amplitude factor has different dB meaning from a power factor.
- For `PulseShaper(pulse="time_rc")`, beta controls time-domain transition width. For `"rc"` or `"rrc"`, beta controls Nyquist spectral roll-off.
- For zero-boundary shaping, a finite frame can have transients; for periodic framing, the number of symbol periods must match the record duration.
- `OSA`'s RBW is optical-filter resolution (in Hz), not FFT frequency-bin spacing.
- Optical constellations require a phase reference and correct symbol sampling; `ConstellationAnalyzer` does not perform carrier recovery.

See [reference.md](reference.md) for the per-component model assumptions.

## Known amplitude reference and QAM decisions

AmplitudeNormalizer receives `SampledSymbols` from a known-timing receiver
and a required **real positive** reference gain. For voltage-domain input
the gain is volts per normalized coordinate; for current-domain input,
amperes per normalized coordinate. Both quadratures are divided by the
same number, and the output is `SampledSymbols(unit="normalized")` with
the original baud rate and timestamps. This does **not** estimate amplitude,
rotate phase or remove a carrier frequency offset.

QAMDemapper accepts **only normalized `SampledSymbols`** and chooses the
nearest QAM coordinate, with I-Gray bits before Q-Gray bits, most-significant
bit first on each axis. Hard decisions do not modify the input; neither
block estimates gain nor corrects carrier phase/frequency.

## ADC voltage-equivalent digital samples

`ADC.convert()` accepts and returns a real `ElectricalSignal(unit="V")` on the same `SimulationGrid`. The output samples are numerical **voltage equivalents of digitized codes**, not a continuous analog voltage emitted from an ADC. `ADC.encode()` returns quantizer integer codes when `resolution_bits` is finite. In the current functional model, the ADC sample clock is the numerical grid frequency `grid.fs`; sampling on a different clock requires a separate explicit model.

## Receiver symbol-spaced samples

`SymbolSampler(symbol_rate, sampling_phase=0.0).sample(i, q)` selects one complex
I/Q measurement per symbol with a **known** clock reference and returns
`SampledSymbols(samples, symbol_rate, times_s, unit)`. Physical voltage or
current units are not lost. Sampling at noninteger grid indices uses the same
cubic Hermite numerical approximation as `ConstellationAnalyzer`, via shared
`core/sampling.py` utilities. The sampler does **not** estimate timing, apply
matched filtering, normalize amplitude, recover carrier, or decide bits.

`ConstellationAnalyzer().measure(result)` accepts `SampledSymbols` directly,
without sampling the data again.


## Optional absolute optical-frequency reference and dual-polarization envelopes

As of the first Jones migration step, `SimulationGrid(fs, N,
optical_reference_frequency_hz=None)` may hold a **positive absolute optical
reference frequency** in Hz. The default `None` is intentional: old SP
simulations do not silently acquire a physical wavelength. The sampled
optical envelope remains a **baseband signal**; 193 THz carriers are never
sampled. A laser with `frequency_offset_hz` represents the optical frequency
`f_ref + frequency_offset_hz`. A later EDFA must require a defined absolute
reference when calculating `h*f`.

`JonesOpticalSignal(x, y)` is a dual-polarization *container* for two existing
`OpticalSignal` objects, each in sqrt(W). They must share an identical grid.
It exposes `.x`, `.y`, `.grid`, `.power`, `.average_power` and basic operations:

```python
from foc import SimulationGrid, OpticalSignal, JonesOpticalSignal
import numpy as np

grid = SimulationGrid(fs=64e9, N=1024, optical_reference_frequency_hz=193.4e12)
single = OpticalSignal(np.sqrt(1e-3)*np.ones(grid.N), grid)
jones = JonesOpticalSignal.from_single(single, axis="x")
theta = np.pi/4
rotation = np.array([[np.cos(theta), -np.sin(theta)],
                     [np.sin(theta),  np.cos(theta)]])
rotated = jones.transform(rotation)
assert np.isclose(rotated.average_power, single.average_power)
x, y = rotated.split()
```

The aligned DP systems use this container at the optical interface.
`DPTransmitter` combines modulated fields without rescaling them.
`DPCoherentReceiver` projects onto fixed X/Y axes and splits the scalar
LO separately. PMD and adaptive demultiplexing are outside these systems.
`NonlinearFiber` supports Manakov propagation. Optical ASE is modeled
separately by `OpticalNoise` and `EDFA`. A Jones matrix is
applied to the **column** `(Ex,Ey)` and can be nonunitary (e.g. PDL).
Do not duplicate the power of a single field by copying it into both axes.

## Statistical ASE representation

`OpticalNoise(psd_per_pol_w_per_hz, bandwidth_hz, center_offset_hz=0)` holds independent Gaussian ASE statistics on **two polarizations**, with a single flat optical frequency band. This is not a sampled field: `OpticalSignal` and `JonesOpticalSignal` have **not** acquired any new attributes. The field and optical ASE are transported independently in `EDFAOutput`, then optionally combined by `EDFAOutput.materialize()`. Sampled ASE includes only frequencies supported by the simulation grid. See [EDFA and ASE](edfa_ase.md) for the exact PSD/NF/OSNR conventions and the current limitations.
