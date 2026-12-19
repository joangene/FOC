# FOC Simulator — detailed model reference

Modular optical communication system simulator with single-polarization and aligned dual-polarization systems. Functional models use a shared sampling grid for sampled electrical and optical waveforms, while bit and symbol sequences have their own rates.

## Source and notebook navigation

This is the detailed **model reference** preserved from the original v14 documentation.
For the current paths and learning order, see the [README](../README.md),
[architecture](architecture.md) and [notebook index](../notebooks/README.md).

## Numeric and signal conventions

- `SimulationGrid(fs, N)`: sampling rate [Hz] and total time samples (power of two). This is the common numeric time/frequency grid. Different WDM channels may use different symbol rates.
- `BitSignal`: binary 0/1 sequence; optional bit-rate metadata.
- `SymbolSignal`: complex symbol sequence; channel-specific symbol rate.
- `ElectricalSignal`: real sampled electrical waveform, normalized, in amperes or in volts; I/Q branches are separate real waveforms.
- `OpticalSignal`: complex optical envelope [sqrt(W)]; relative carrier offsets are already encoded in the samples.
- All sampled electrical and optical waveforms contain exactly `grid.N` samples.

## Ideal passive optics

These three components operate on sampled optical envelopes in sqrt(W).
They introduce no excess loss, delay or stochastic noise.

- `OpticalSplitter().split(carrier)` models a single excited scalar input. Each output is `carrier / sqrt(2)` in a common port phase convention. A single call to `Laser.emit` supplies both arms with identical phase noise. This 1×2 model does not describe interference between two inputs of a coupler.
- `PolarizationBeamCombiner().combine(x, y)` maps two scalar inputs on identical grids to orthogonal axes. The Jones power is the sum of input powers, even when both waveforms are identical.
- `PolarizationBeamSplitter().split(field)` returns the X and Y components in the chosen basis. Their power ratio follows the input state of polarization. The splitter does not track rotations of that state.

```python
import numpy as np
from foc import (Laser, SimulationGrid, OpticalSplitter,
                 PolarizationBeamCombiner, PolarizationBeamSplitter)

grid = SimulationGrid(64e9, 2048, optical_reference_frequency_hz=193.4e12)
carrier = Laser(power_dbm=0, linewidth_hz=1e6, seed=7).emit(grid)
a, b = OpticalSplitter().split(carrier)
field = PolarizationBeamCombiner().combine(a, b)
x, y = PolarizationBeamSplitter().split(field)
np.testing.assert_allclose([x.average_power, y.average_power], [5e-4, 5e-4])
np.testing.assert_allclose(field.power, carrier.power)
```

This demonstration sends the same unmodulated carrier through both paths.
Independent data transmission requires separate modulation before combining.
A common LO at the receiver uses its own 50:50 splitter.

## QAMMapper

### Pattern generation for QAM

`BitGenerator` supports three modes: independent `random` bits, binary
`prbs` (maximal period `2**order - 1`), and `debruijn`. With the default
`bits_per_symbol=1`, De Bruijn is binary, has `2**order` bits per cycle,
and contains the all-zero context. The binary modes remain backward
compatible.

For symbol-aware De Bruijn, set `bits_per_symbol=log2(M)` where `M` is
the QAM constellation size. The generator constructs a De Bruijn cycle
over the **symbol labels** `0` through `M-1`, then writes each label as
`log2(M)` bits, most significant bit first. The existing `QAMMapper`
maps these bits to constellation points with its usual Gray mapping.
The cycle has `M**order` symbols and `log2(M)*M**order` bits; `order`
now denotes the number of consecutive QAM symbols in each guaranteed
context, not the number of consecutive bits.

```python
from foc import BitGenerator, QAMMapper

mapper = QAMMapper(M=16, symbol_rate=32e9)
source = BitGenerator(mode="debruijn", order=3, bits_per_symbol=4,
                      seed=0)
bits = source.generate(source.period, bit_rate=128e9)
symbols = mapper.map(bits)  # All 16**3 symbol triples occur once cyclically.
```

The nonbinary `seed` is a cyclic **symbol offset** (`0` by default),
whereas seeds in the binary periodic modes select an LFSR state (`1`
by default). The nonbinary construction limits cycles to `2**20`
symbols to bound memory. For a `QAMMapper`, provide a multiple of
`bits_per_symbol` bits in each mapping call; `generate()` itself can
continue across arbitrarily sized bit blocks. `prbs` remains binary
only: mapping a binary PRBS to QAM is supported, but it does not
guarantee uniform coverage of symbol-aligned QAM contexts.

For deterministic ISI-aware conditional BER, a complete De Bruijn cycle
whose order covers the channel memory in **symbols** gives every
relevant symbol context equal weight. That is not a reduction in the
statistical uncertainty of Monte Carlo noise-error counting. See the
[bit-pattern comparison](../notebooks/examples/bit_patterns_isi_ber.ipynb).

`QAMMapper(M, symbol_rate)` supports **square QAM with `M=4**p`** (4, 16, 64, 256, 1024, 4096, ...) using per-axis binary-reflected Gray labels. The current integer mapping supports up to M=2**62.

Consecutive log2(M) bits are split into equal-length I and Q labels (I first, MSB first). Each axis produces L=sqrt(M) uniformly spaced levels between **-1 and +1**. For example, 16-QAM uses I/Q levels `[-1, -1/3, +1/3, +1]`.

**No unit-average-energy normalization is applied.** For equiprobable symbols, the theoretical mean energy is `Es = 2*(L+1)/(3*(L-1))`. Physical drive-voltage scaling and optical power are defined by downstream transmitter modules.

```python
from foc import BitGenerator, QAMMapper

mapper = QAMMapper(M=256, symbol_rate=32e9)
bits = BitGenerator(seed=2026).generate(n_bits=8*4096, bit_rate=256e9)
symbols = mapper.map(bits)  # SymbolSignal with 4096 complex symbols
```

The mapper rejects incomplete bit words. When bit-rate metadata is supplied, it verifies consistency with uncoded bit rate `symbol_rate*log2(M)`.

## PulseShaper

`PulseShaper(grid, pulse="rrc", roll_off=0.2, span_symbols=12, boundary="zero")` maps a `SymbolSignal` to **two `ElectricalSignal` objects** (one real-valued I branch, one real-valued Q branch). The outputs are normalized/dimensionless; subsequent DAC/driver modules assign physical voltage.

- `pulse="time_rc"`: compact raised-cosine pulse **defined in time**, with flat center and a cosine-squared transition. Its beta defines the temporal transition width, not excess spectral bandwidth. Consecutive pulses partition unity: `p(x)+p(x-1)=1` on `0<=x<=1`. Interpolation is exact at symbol times and the output never overshoots the supplied I/Q symbol extremes. Not strictly band-limited.
- `pulse="rc"`: frequency-defined raised-cosine Nyquist pulse; no ideal symbol-center ISI.
- `pulse="rrc"`: frequency-defined root-raised-cosine pulse; a future matching receive filter yields RC overall response (ideal infinite-span case).
- `roll_off` (beta) lies in `[0,1]`; its interpretation differs for time_rc and Nyquist filters.
- `span_symbols`: even number of symbol intervals in the finite **Nyquist** pulse support; unused for time_rc because that pulse has compact support.
- `boundary="zero"`: zero symbols outside the frame; supports arbitrary symbol rates and frame lengths, with start/end transients.
- `boundary="periodic"`: periodic frame for FFT-based propagation; requires `len(symbols) = symbol_rate * grid.T` (an integer), **not** an integer samples-per-symbol ratio.
- For frequency-defined Nyquist RC/RRC, the nominal anti-alias condition is `fs > (1+roll_off)*symbol_rate`; truncation and WDM offsets may require additional spectral margin. For time_rc, the minimal enforced condition is `fs>symbol_rate`, but its finite-duration non-bandlimited edges demand an adequately high sampling rate for the desired accuracy.

```python
from foc import SimulationGrid, PulseShaper

grid = SimulationGrid(fs=256e9, N=2**14)
shaper = PulseShaper(grid, pulse="time_rc", roll_off=0.5,
                     boundary="periodic")
I, Q = shaper.shape(symbols)  # ElectricalSignal (normalized), twice
```

See `../notebooks/components/pulse_shaper.ipynb` for time-domain raised cosine and Nyquist RC/RRC mathematical models, waveform and spectral comparisons, symbol sample tests, boundary conditions, and mixed-symbol-rate demonstration.

## DAC

`DAC(resolution_bits=None, full_scale_voltage=1.0)` converts a normalized `ElectricalSignal` into real voltage samples `ElectricalSignal(unit="V")` on the same `SimulationGrid`. Each I/Q branch uses a separate DAC instance or identical instance applied independently to each input.

- `resolution_bits=None`: an unsaturating ideal linear reference, `v=full_scale_voltage*x`, even for input amplitudes beyond ±1.
- Finite `resolution_bits=B`: clip normalized input to `[-1,1]` and uniformly quantize onto `2**B` equally spaced voltage levels between `±full_scale_voltage`, including the endpoints. Step `2*full_scale_voltage/(2**B-1)`.
- With an even number of symmetric quantizer levels, zero is not representable exactly in the finite-resolution mode (a deterministic ±half-LSB offset for zero input, depending on B); this is a chosen DAC coding convention.
- This first functional model does not simulate a separate physical DAC clock, sample-and-hold reconstruction, RF roll-off, jitter or static mismatch.
- The later RF driver defines bias and gain relative to MZM `Vpi`.

```python
from foc import DAC
voltage_I = DAC(resolution_bits=8, full_scale_voltage=1.0).convert(I)
```

See `../notebooks/components/dac.ipynb` for transfer functions, voltage waveforms, error metrics and full-scale clipping.

## Digital Scaler

`DigitalScaler(mode="fixed", gain=1.0)` processes two normalized I/Q `ElectricalSignal` objects and applies one common gain. Fixed mode allows deliberate DAC overdrive. Optional `mode="auto", backoff_db=1.0` fits the maximum absolute sample across both branches to a given peak back-off (amplitude dB); this gain is data-dependent and intended as a diagnostic / simulation reference, not a real-time AGC. `gain_for(I,Q)` returns the selected factor and `scale(I,Q)` returns two normalized waveforms. This block is a functional DSP operation, not a physical analog circuit.

```python
I_d, Q_d = DigitalScaler(mode="fixed", gain=0.8).scale(I, Q)
```

See `../notebooks/components/digital_scaler.ipynb` for the gain conventions, **a time-domain plot of actual DAC clipping at RRC peaks**, and a transfer-curve comparison.

## RF Driver

`RFDriver(gain=1.0, bias_voltage=0.0, output_limit_voltage=None)` maps one real voltage input to a real voltage output using gain, DC bias and optional symmetric *absolute voltage* clipping. Bias is added before clipping. This model has no frequency-dependent response or device noise; MZM Vpi belongs to the optical modulator, not to the driver.

```python
from foc import DigitalScaler, RFDriver
vI = DAC(8, full_scale_voltage=1).convert(I_d)
V_I = RFDriver(gain=3.5, bias_voltage=0.1, output_limit_voltage=3.0).drive(vI)
```

See `../notebooks/components/rf_driver.ipynb` for transfer functions and a complete electrical I/Q chain.

## Laser

`Laser(power_dbm=0, frequency_offset_hz=0, initial_phase_rad=0,
linewidth_hz=0, seed=None)` produces an `OpticalSignal` complex field
in sqrt(W) on a chosen shared `SimulationGrid`:

$$A[n]=\sqrt{P_0}\exp(j(2\pi \Delta f t_n+\phi[n])).$$

- `power_dbm` is the optical power at the input to the IQ modulator (0 dBm = 1 mW).
- `frequency_offset_hz` is the optical carrier frequency **relative to the common reference**, already incorporated in complex samples; $|\Delta f| < f_s/2$.
- `linewidth_hz` is optional Lorentzian phase diffusion with independent Gaussian increments of variance $2\pi\Delta\nu/f_s$. `seed` controls its reproducibility; phase noise does not affect optical intensity in this model.
- This first laser does not include RIN, polarization noise or an absolute 193 THz carrier.

```python
carrier = Laser(power_dbm=0, frequency_offset_hz=10e9).emit(grid)
```

See `../notebooks/components/laser.ipynb` for CW power, optical phase, WDM superposition, spectrum and optional linewidth plots.

## IQ Modulator

`IQModulator(vpi, extinction_ratio_db=None, insertion_loss_db=0)` applies
an **independent nonlinear nested IQ model**. Two equivalent, symmetric
push-pull MZM branches are combined in fixed optical quadrature (90°):

$$
\theta(V)=\frac{\pi V}{2V_\pi},\quad
h(V)=\sin\theta(V)+j\varepsilon\cos\theta(V),\quad
\varepsilon=10^{-ER_{dB}/20},\quad
A_{out}=\frac{A_{in}}{2}\,10^{-IL_{dB}/20}\,[h(V_I)+j h(V_Q)].
$$

- Voltage inputs are real electrical `ElectricalSignal(unit="V")` waveforms, not normalized symbols. Optical input/output use `OpticalSignal` in sqrt(W); **all three inputs share the same grid**.
- `vpi` is half-wave drive voltage; **zero volts refers to ideal MZM null bias**. The `RFDriver` owns DC bias and voltage swing.
- `extinction_ratio_db=None` is **infinite ER**, with zero field transmission at each MZM null. A finite positive ER creates a complex residual field of amplitude $\varepsilon$, with power ER $10\log_{10}(P_{max}/P_{min})$.
- This effective imbalance yields voltage-dependent optical phase and **residual chirp** when the voltage changes. The model fixes one imbalance-sign convention. There is **no independent chirp coefficient**, no complex coupler network and no standalone MZM object dependency.
- At $V_I=V_Q=V_\pi$, ideal output power is $P_{in}/2$ because of the explicitly modeled nested IQ division/recombination (3 dB). `insertion_loss_db` is **additional** power insertion loss beyond this intrinsic factor.
- No alternate linear modulator model, variable optical quadrature, frequency-dependent RF response or polarization coupling is included.

```python
mod = IQModulator(vpi=4, extinction_ratio_db=25, insertion_loss_db=3)
field = mod.modulate(carrier, V_I, V_Q)
```

See `../notebooks/components/iq_modulator.ipynb` for optical power conventions, MZM transfer curves, finite ER / field phase, and constellations of an uncompensated transmitter.

## Digital Predistorter

`Predistorter().predistort(I, Q)` operates on two **normalized** I/Q branches
immediately after `DigitalScaler` and before the DACs. For the **ideal**
MZM transfer $x=\sin(\pi u/2)$, its inverse is

$$u=\frac{2}{\pi}\arcsin(x), \qquad x\in[-1,1].$$

- Inputs outside `[-1,1]` are rejected **instead of clipped**; apply `DigitalScaler` first if a pulse shaper creates overshoot.
- The two branches use the same inverse transfer and remain real-valued.
- Exact compensation assumes `RFDriver` gain such that the modulator sees $V=V_\pi u$ and correct null bias, plus ideal DAC and infinite MZM ER. Other device imperfections are deliberately not canceled.

```python
I_safe, Q_safe = DigitalScaler(mode="auto", backoff_db=1).scale(I, Q)
I_pred, Q_pred = Predistorter().predistort(I_safe, Q_safe)
V_I = RFDriver(gain=4).drive(DAC().convert(I_pred))
V_Q = RFDriver(gain=4).drive(DAC().convert(Q_pred))
field = IQModulator(vpi=4).modulate(Laser(power_dbm=0).emit(grid), V_I, V_Q)
```

See `../notebooks/components/predistorter.ipynb` for the sine/inverse law, an **end-to-end 16-QAM transmitter** and comparisons of EVM with and without compensation, including DAC quantization and finite ER.

## Transmitter (v11 — complete functional composition)

`Transmitter(grid, M, symbol_rate, ..., predistortion=True)` assembles **the existing component instances** and returns a full-frame single-polarization coherent QAM optical field. The high-level wrapper does *not* implement any new DSP, electrical or electro-optical transfer law.

### Default configuration

- `QAMMapper(M, symbol_rate)`, the user-provided `SimulationGrid`, and an independent `BitGenerator()`.
- `PulseShaper(grid, pulse="time_rc", roll_off=0.5, boundary="periodic")`.
- `DigitalScaler(mode="fixed", gain=0.98)`: a **fixed** small digital headroom (prevents false errors from numerical overshoot at ±1). No per-frame automatic normalization.
- `Predistorter()` enabled by default (disable with `predistortion=False`).
- Ideal `DAC(full_scale_voltage=1)` reused independently on I and Q.
- Two RF drivers with gains automatically set to `IQModulator.vpi/DAC.full_scale_voltage` (zero bias, no clipping), ensuring the ideal input/output relation $V=V_\pi u$.
- `Laser(power_dbm=0, frequency_offset_hz=0)` and `IQModulator(vpi=4, extinction_ratio_db=None, insertion_loss_db=0)`.

All component instances may be injected through matching keyword arguments (`bit_generator`, `pulse_shaper`, `digital_scaler`, `dac`, `driver_i`, `driver_q`, `laser`, `iq_modulator`). Component models and validation remain unchanged. The IQ modulator is independent, not a wrapper around two MZM objects.

```python
from foc import (
    SimulationGrid, BitGenerator, PulseShaper, DigitalScaler,
    DAC, Laser, IQModulator, Transmitter,
)

grid = SimulationGrid(fs=256e9, N=8192)
tx = Transmitter(
    grid, M=16, symbol_rate=32e9,
    bit_generator=BitGenerator(seed=2026),
    pulse_shaper=PulseShaper(grid, pulse='time_rc', roll_off=0.5,
                             boundary='periodic'),
    digital_scaler=DigitalScaler(mode='fixed', gain=0.85),
    dac=DAC(resolution_bits=8, full_scale_voltage=0.8),
    laser=Laser(power_dbm=0, frequency_offset_hz=20e9),
    iq_modulator=IQModulator(vpi=3.2, extinction_ratio_db=28,
                             insertion_loss_db=2),
)

field = tx.transmit()                       # OpticalSignal on grid
trace = tx.transmit(return_trace=True)      # TransmissionTrace of all stages
bits = BitGenerator(seed=123).generate(tx.frame_symbols * 4, bit_rate=tx.bit_rate)
symbols = tx.mapper.map(bits)
field_from_bits = tx.transmit(bits)
field_from_symbols = tx.transmit_symbols(symbols)
```

`TransmissionTrace` contains the generated `bits` (or `None` for external symbols), `symbols`, pairs of I/Q waveforms `shaped_*`, `scaled_*`, `predistorted_*`, `dac_*`, `drive_*`, and the optical `carrier` and final `optical`. All snapshots retain the immutability/unit contracts of the existing signal classes. **Important:** the second `transmit()` call in the snippet generates *new* random bits; use the same explicit bits to make paired comparisons.

**Frame contract.** With default periodic pulse shaping, `tx.frame_symbols` requires the integer relation $R_s N/f_s \in \mathbb Z$. Zero-boundary pulse shaping accepts arbitrary symbol rate; the automatic frame uses the smallest whole number of symbols covering the sampled window. Explicit `bits` must contain complete Gray-labelled QAM words; `transmit_symbols()` also checks its baud rate. All sampled outputs retain exactly `grid.N` samples.

**WDM.** Create independent transmitters with a *shared grid*, independent optical frequency offsets (`Laser.frequency_offset_hz`) and possibly different symbol rates. Add `OpticalSignal.samples` coherently; the carrier offset is already in those complex samples and should not be applied twice. `Transmitter` is single-channel: no WDM multiplexer or explicit spectral-overlap detection is implemented. For Nyquist RC/RRC a nominal sampling margin is $|f_c|+(1+\beta)R_s/2<f_s/2$, with additional margin for truncation; time-domain RC is not strictly band-limited.

See `../notebooks/systems/transmitter.ipynb` for configurable complete 16-QAM generation, intermediate waveform trace, predistortion on/off comparison, optical power conventions, and two WDM channels using **32 and 40 GBd** on the same grid (8 and 6.4 samples/symbol).

## Models currently available

See the [public API](../src/foc/__init__.py) for the exported models and the [notebook index](../notebooks/README.md) for executable examples.

All blocks process samples on a common global grid where applicable. The
SP transmitter uses memoryless RF and electro-optic models. The DP transmitter composes two such paths.

## Aligned dual-polarization systems

The [passive optics](../notebooks/components/passive_optics.ipynb), [transmitter](../notebooks/systems/dp_transmitter.ipynb) and [receiver](../notebooks/systems/dp_coherent_receiver.ipynb) notebooks show how to check the model against expected optical powers and electrical gains.

### Transmission

Both `Transmitter.transmit(..., carrier=field)` and
`Transmitter.transmit_symbols(..., carrier=field)` accept an `OpticalSignal`
on the same grid, including its optical reference. Omitting the argument
preserves the internal laser. An external field bypasses that laser and its RNG.

`DPTransmitter(x, y, laser=source)` takes two SP transmitters with the same
grid, M and baud rate. One emission supplies both modulators through a
50:50 splitter. Use independent random seeds for automatic data generation.
Periodic patterns can be correlated even with distinct sequence phases.

- `transmit()` generates two frames. Optional `n_symbols` is per axis.
- `transmit(bits_x, bits_y)` and `transmit_symbols(sx, sy)` accept paired frames of equal length.
- Each call returns a `JonesOpticalSignal`. With `return_trace=True`, inspect
  `DPTransmissionTrace.carrier` before splitting, the `.x` and `.y` SP traces
  and the combined `.optical` output. Mapped inputs have no reference bits.
- `optical.average_power` measures the total modulated signal power at the PBC output.
  With no intervening components, this is also the fiber launch power.
  The [transmitter example](../notebooks/systems/dp_transmitter.ipynb) adds a separate
  booster EDFA to set a higher launch power. The common gain preserves the X/Y
  power ratio. Statistical mode reports the signal and the generated ASE separately.

### Coherent reception

`DPCoherentReceiver(x, y)` takes two SP receivers with the same M and baud rate.
Pass the full scalar LO field once. The receiver splits LO power equally.
A PBS separates the Jones signal without attenuating either component.
Optional receiver noise uses the actual optical powers on each path.
Use distinct random seeds for separate receiver noise generators.

- `rx.acquire(field, lo)` returns two `AcquisitionTrace` objects in X/Y order.
  Process each pair of `adc_i` and `adc_q` voltages with external DSP before
  sampling. The SP method returns one acquisition.
- `rx.receive(field, lo, reference_gain=g)` returns two bit streams, or a
  `DPReceptionTrace` with `return_trace=True`. The gain is a positive scalar
  or a pair in X/Y order. Optional `max_symbols` applies to each axis.
  This method starts a new acquisition and goes straight to symbol sampling.
  It cannot reuse a previous noise realization from `acquire`.
- Both systems report `symbol_rate` per polarization and aggregate uncoded
  `bit_rate`. Individual bit streams retain their own rates.

For ideal predistortion, zero insertion loss, time-domain RC, aligned carriers,
matched I/Q paths and a lossless back-to-back connection, the voltage per unit
QAM coordinate on axis $p$ is

$$G_p = Z_p R_p g_p \sqrt{P_{\rm laser} P_{\rm LO}}/4.$$

Here $Z_p$ is transimpedance in ohms, $R_p$ responsivity in A/W, $g_p$
digital amplitude gain, and both powers are in watts before splitting.
The two splitters together contribute a factor of one half in the beat
amplitude. The ideal IQ modulator contributes the other factor of one half.
Recalculate the gain for a different link, power scaling or receiver.

```python
import numpy as np
from foc import (BitGenerator, CoherentReceiver, DigitalScaler, DPCoherentReceiver,
                 DPTransmitter, Laser, SimulationGrid, Transmitter)

grid = SimulationGrid(128e9, 4096)
def arm(seed):
    return Transmitter(grid, 16, 32e9, bit_generator=BitGenerator(seed),
                       digital_scaler=DigitalScaler(gain=0.5))

tx = DPTransmitter(arm(1), arm(2), laser=Laser(power_dbm=0))
sent = tx.transmit(return_trace=True)
rx = DPCoherentReceiver(CoherentReceiver(16, 32e9), CoherentReceiver(16, 32e9))
lo = Laser(power_dbm=10).emit(grid)
gain = 500 * 0.5 * np.sqrt(1e-3 * 1e-2) / 4
bx, by = rx.receive(sent.optical, lo, reference_gain=gain)
np.testing.assert_array_equal(bx.bits, sent.x.bits.bits)
np.testing.assert_array_equal(by.bits, sent.y.bits.bits)
```

## Notebook documentation

The notebooks are **technical reference documentation**, with well-rendered
headings, equations, plots, configuration examples, explicit physical
assumptions and validation checks. They are not homework assignments. All
notebook plots run directly from library functions; implementations are not
duplicated inside the notebooks.

Open the full project folder in VS Code and run notebook cells in order.


## Optical Spectrum Analyzer (v12)

`OSA(rbw, center=0, span=200e9, points=1001)` measures the optical power
of an `OpticalSignal` transmitted through a *swept, unit-peak Gaussian optical
power filter*. `rbw` is its **full width at −3 dB** [Hz], NOT the underlying
FFT bin spacing or a free-floating graphical smoothing parameter. The Gaussian
power transmission and measured filter output are

$$G(f)=e^{-4\ln(2)(f/\mathrm{RBW})^2},\quad
  P_{\mathrm{OSA}}(f_0)=\sum_k\frac{|\mathrm{FFT}(A)[k]|^2}{N^2}\,G(f_k-f_0).$$

The output `OpticalSpectrum` stores sweep frequencies in **Hz relative to the
common optical reference**, filter-output power `power_w` in **watts**, and
computed `power_dbm` in **absolute dBm**, with `plot()` for convenience.
For a broadband flat PSD the equivalent noise bandwidth is
$B_{\mathrm{ENBW}}=\mathrm{RBW}\sqrt{\pi/(4\ln 2)}\approx1.0645\,\mathrm{RBW}$.
The measurements are **not** dBm/Hz.

```python
from foc import OSA
osa = OSA(rbw=1e9, center=0.0, span=240e9, points=601)
spectrum = osa.measure(optical_signal)
spectrum.plot()    # relative optical frequency [GHz], power [dBm]
```

The sweep must fit in ±fs/2, and a nominal RBW should contain enough FFT bins
(Δf=fs/N) for meaningful numerical filtering. No optical instrument noise,
finite dynamic range, time window, phase-noise averaging, or sweep dynamics is
included. Measurements use the periodic finite FFT record, with coherent
summation of the modeled `OpticalSignal` when multiple WDM channels overlap.

`notebooks/instruments/osa.ipynb` derives the model, validates Parseval, Gaussian RBW,
laser peak power, broadband ENBW and two-line resolution, and demonstrates WDM.
`notebooks/systems/transmitter.ipynb` now uses Nyquist RC pulses and a 1 GHz OSA
filter for a clearer WDM figure, retaining the 32/40 GBd channel pair. It also
compares **ideal MZM predistortion at unit digital gain** to practical 8-bit
DAC and 28 dB extinction-ratio imperfections. `notebooks/components/predistorter.ipynb`
uses unit gain for time-domain RC as well.

For `Predistorter`, IEEE floating point excursions of up to 32 machine eps at
mathematical full scale (±1) are snapped to exactly ±1; genuine out-of-range
samples are still rejected. This avoids arbitrary amplitude back-off solely
to handle numerical rounding in time-RC interpolation.


## Constellation Analyzer (v13)

`ConstellationAnalyzer()` is a read-only numerical visualization instrument
for **single-channel** digital, electrical and optical QAM signals. Three
measurements are supported:

```python
from foc import ConstellationAnalyzer

analyzer = ConstellationAnalyzer()

# Ideal digital constellation; samples are already one symbol per entry.
result_symbols = analyzer.measure(symbols, reference=symbols)

# Two real sampled I/Q waveforms (same grid and units).
result_electrical = analyzer.measure_iq(I, Q, symbol_rate=32e9,
                                        sampling_phase=0.0,
                                        reference=symbols)

# Complex optical field, with an externally supplied coherent reference.
result_optical = analyzer.measure(optical_signal, symbol_rate=32e9,
                                  frequency_offset_hz=20e9,
                                  phase_offset_rad=0.0,
                                  reference=symbols)
result_optical.plot(reference_scale=physical_scale)
```

`SymbolSignal` is represented without applying any gain or normalization.
Waveform input samples are taken at $t_k=(k+\tau)/R_s$, where
`sampling_phase=τ` is in **unit intervals (UI)**. The nominal transmitter
symbol center is `sampling_phase=0`. When $f_s/R_s$ is noninteger, values are
interpolated using a local cubic Hermite formula on the existing waveform;
values outside the recorded grid are not extrapolated. Such interpolation
is numerically approximate (particularly for under-sampled/very sharp pulses),
not a physical matched-receiver filter.

For optical fields, the optional known `frequency_offset_hz` [Hz] and
`phase_offset_rad` [rad] are removed *before* symbol-time interpolation.
They provide an **ideal external optical carrier reference**, not a
carrier-recovery algorithm. The output samples remain in $\sqrt{\mathrm W}$;
electrical I/Q remains in V or normalized units, as supplied. No automatic
amplitude normalization, AGC, rotation fitting, equalization or EVM estimation
is performed.

`ConstellationResult` exposes read-only complex `samples`, real `times_s`,
optional `reference`, `source` and `unit`, plus a `plot()` method. To compare
normalized reference symbols against the optical field, explicitly supply
`reference_scale` (e.g. $\sqrt{P_{laser}}10^{-IL/20}/2$ for ideal nested IQ
modulation). An optional `display_gain` changes the presentation only; it
never modifies the recorded result. The reference symbol sequence is not
automatically corrected for an arbitrary receiver gain or phase offset.

**Optical limitation:** direct access to the simulated complex field is
more information than available from intensity detection; a physical
coherent receiver would require an LO/hybrid/PDs and DSP. The analyzer cannot
isolate a channel from an unfiltered WDM sum and cannot compensate laser
phase noise without a separate recovery algorithm. With transmit RRC pulses,
it does not apply a matching receive filter, so plotted sample values need
not coincide with the ideal QAM positions.

See `../notebooks/instruments/constellation.ipynb` for illustrated use with 16-QAM,
electrical trajectories, timing errors, fractional 6.4 samples/symbol,
carrier de-rotation, absolute optical units and calibrated comparisons of
ideal and finite-DAC/ER transmitters.


## Eye Diagram (v14)

`EyeDiagram(span_symbols=2, points_per_symbol=64, max_traces=200)` is a
**read-only waveform instrument**, suitable for electrical I/Q or optical
*power* eyes. It never changes the source waveform and performs no physical
photodetector filtering, clock recovery, gain equalization or implicit
amplitude normalization.

```python
from foc import EyeDiagram

eye = EyeDiagram(span_symbols=2, max_traces=150)

# One real electrical waveform, with its original normalized or V units.
electrical_eye = eye.measure(I, symbol_rate=32e9)
electrical_eye.plot()

# Two real I/Q branches on the same grid, with identical unit.
iq_eyes = eye.measure_iq(I, Q, symbol_rate=32e9)
iq_eyes.plot()                       # I and Q in separate panels

# Complex optical envelope: instantaneous intensity / power in watts.
optical_eye = eye.measure(optical_signal, symbol_rate=32e9)
optical_eye.plot()                   # displays measured W converted to mW
```

**Symbol-centered folding:** for nominal symbol center $t_k=k/R_s$, each
complete window overlays $x_k(u)=x((k+\tau+u)/R_s)$, with relative time
$u$ in unit intervals (UI), and externally supplied timing phase
$\tau\in[0,1)$. The default span is $u\in[-1,1]$. The original grid's
$f_s/R_s$ may be fractional, e.g., 6.4 samples per UI for 40 GBd at
$f_s=256$ GHz. All interpolation is shape-preserving cubic (uniform-grid
PCHIP) **on the existing samples**; it cannot create physical bandwidth,
and cannot overshoot the sample extrema. Windows reaching outside the
sampled record are excluded. If `max_traces` is set, complete windows are
selected evenly across the record rather than always taking the first few.

**Optical power:** the instrument calculates $P[n]=|A[n]|^2$ from the sampled
complex envelope in sqrt(W) **before interpolation**, so a carrier frequency
offset cannot create false optical-intensity variations. Power is stored in
W and shown in mW by default. The optical output is *not* an optical-field
I/Q eye and is *not* a model of a finite-bandwidth photodiode. A coherent QAM
power eye may have many levels with no conventional binary opening; for QAM
quadrature trajectories inspect the two electrical branches or the
`ConstellationAnalyzer`.

The output `EyeResult` provides immutable `time_ui`, two-dimensional
`traces` (one row per measured window), `center_times_s`, `unit` and `source`,
plus `.plot()`. For a paired I/Q analysis `IQEyeResult` exposes `.i` and
`.q` and plots two synchronized panels. Optical plots permit
`.plot(optical_unit="W")` if an absolute-W y-axis is desired; no dBm
conversion is applied by the instrument because 0 W is -infinity dBm.

This initial analyzer does **not** estimate eye height/width, jitter,
thresholds or BER; it does not implement eye-density histograms or a
receiver's impulse response. For sharply transitioning waveforms, the
original sampling rate must be sufficiently high for meaningful plots.

`notebooks/instruments/eye_diagram.ipynb` explains two-UI folding and displays binary
raised-cosine electrical eyes, finite-DAC/noise examples, independent 16-QAM
I/Q eyes, a 0–1 mW optical OOK-like power eye, carrier-offset invariance for
a CW laser, and a 40 GBd example with fractional 6.4 samples/UI.


## CoherentFrontend (single-polarization balanced coherent detection)

`foc.components.CoherentFrontend(responsivity=1.0)` accepts two `OpticalSignal` fields on one `SimulationGrid`: received signal `signal` and local oscillator `lo`. Both fields are complex envelopes in sqrt(W) with relative carrier frequency and phase **already encoded** in their samples. The frontend computes

```text
i_I + j i_Q = responsivity * E_signal * conj(E_LO)
```

The two real-valued outputs are `ElectricalSignal(unit="A")`. This scaling corresponds to a lossless ideal 90-degree hybrid with four fields `(E_s +/- E_LO)/2` and `(E_s +/- jE_LO)/2` followed by matched balanced photodetection. No extra factor of two is applied, and no normalized electrical amplitude is hidden. The Q sign corresponds to `Im(E_s*conj(E_LO))`. The module contains **no** noise, bandwidth limitation, TIA, ADC, carrier estimator or polarization diversity. `notebooks/components/coherent_frontend.ipynb` gives its derivation and tests the CW phase law, LO power scaling, 16-QAM I/Q waveforms, eyes and constellations.

## Analog Coherent Frontend and TIA

`CoherentFrontend(responsivity=R).detect(signal,lo)` combines two optical
envelopes through an ideal lossless 90° hybrid and matched balanced detection.
It returns two `ElectricalSignal(unit="A")` waveforms satisfying
`i_I + 1j*i_Q = R * Es * conj(Elo)` in amperes; R is in A/W.
Phase and frequency offsets come directly from the optical fields.
See `../notebooks/components/coherent_frontend.ipynb`.

`TIA(transimpedance_ohm=Z).amplify(current)` converts one
`ElectricalSignal(unit="A")` to `ElectricalSignal(unit="V")` by the
ideal linear law `v=Z*i`, with Z in V/A (ohms). There is no implicit
noise, bandwidth restriction, saturation or polarity inversion.
See `../notebooks/components/tia.ipynb`.


## ReceiverNoise

`ReceiverNoise(shot_noise=True, thermal_noise_density_a_per_sqrt_hz=0.0,
seed=None)` models independent Gaussian *shot* and *input-referred electronic*
current noise on each balanced I/Q branch. The optional thermal-noise density
has units A/√Hz **per differential branch**, and does not use the TIA gain as
a physical Johnson resistance. The ideal 90° hybrid gives a sum of photodiode
currents `R*(P_signal + P_LO)/2` per balanced I/Q detector pair. Hence the
**one-sided** shot-noise PSD of either balanced difference current is

$$
S_{i,\mathrm{shot}}^{(1)}=qR(P_s+P_{LO})\quad [\mathrm{A^2/Hz}].
$$

`generate(signal, lo, responsivity=R)` returns independent I and Q current
noise waveforms (A). `statistics(signal, lo, responsivity=R)` uses the
*same physical parameters without generating noise* and exposes the separate
shot/thermal PSDs and theoretical sample variances. Its
`voltage_variance(transimpedance_ohm=Z, lpf=filter_or_none)` predicts
noise variance after the memoryless TIA and optional ideal electrical LPF;
for time-varying signal power, it convolves instantaneous variance with the
squared FFT filter impulse response.

`CoherentReceiver(..., receiver_noise=ReceiverNoise(...))` injects these
currents after `CoherentFrontend` and before the TIAs, without changing
the ideal frontend's standalone behavior. `receiver_noise=None` remains
the default. This is a discrete-time **Gaussian** approximation; it does not
model the Poisson limit, correlated electronic noise, amplifier ASE or a
causal front-end bandwidth. See
`notebooks/components/receiver_noise.ipynb`.

## ElectricalLowPassFilter

`ElectricalLowPassFilter(cutoff_frequency_hz=f_c, response="rectangular")`
models an optional electrical voltage filter after each TIA, before each ADC.
`filter(voltage)` requires `ElectricalSignal(unit="V")` and returns a fresh
voltage signal on the **same** `SimulationGrid`. The supported responses are:

- `"rectangular"` (**default**, backward compatible): unit magnitude and zero
  phase for $|f|\le f_c$, zero elsewhere. Its edge is infinitely sharp,
  noncausal and carries no group delay.
- `"bessel4"`: a fourth-order Bessel–Thomson low-pass with unity DC gain and
  $-3.0103$ dB power cutoff at $f=f_c$. Its *complex* analog response is
  $H(f)=105/(z^4+10z^3+45z^2+105z+105)$, where
  $z=j\,2.1139176749\,f/f_c$. It preserves the smooth phase and passband
  group delay $\tau_g(0)=2.1139176749/(2\pi f_c)$, reported through the
  `dc_group_delay_s` property. **No automatic timing correction** is applied.

Cutoff must be finite, strictly positive and smaller than the numerical
Nyquist frequency $f_s/2$. Both responses use periodic **FFT circular
convolution**. The Bessel output thus describes steady state under periodic
extension, not the start-up transient of an initially unenergized analog
filter. The single self-conjugate Nyquist bin is forced real as required by
a real-valued waveform. Neither response prevents aliasing that has **already
occurred** on an insufficiently fast numerical grid. Neither filter generates
noise; receiver noise is injected by `ReceiverNoise` upstream and filtered
normally. This is **not** a receive matched RRC filter.

The independent component notebook is
`../notebooks/components/electrical_low_pass_filter.ipynb`.

## Coherent Frontend, TIA, optional electrical LPF and ADC

The coherent receiver's single-polarization analog/digital branch is composed explicitly:

```python
from foc import Laser, CoherentFrontend, TIA, ElectricalLowPassFilter, ADC
lo = Laser(power_dbm=10).emit(grid)
i, q = CoherentFrontend(responsivity=0.8).detect(optical_signal, lo)
v_i, v_q = TIA(transimpedance_ohm=500).amplify(i), TIA(500).amplify(q)
lpf_i, lpf_q = ElectricalLowPassFilter(28e9), ElectricalLowPassFilter(28e9)
f_i, f_q = lpf_i.filter(v_i), lpf_q.filter(v_q)
adc = ADC(resolution_bits=8, full_scale_voltage=0.7)
digital_i, digital_q = adc.convert(f_i), adc.convert(f_q)
```

- `CoherentFrontend`: balanced currents `i_I + 1j*i_Q = R E_s conj(E_LO)` in amperes, on the shared numerical grid; no optical or electrical noise.
- `TIA`: positive, frequency-independent current-to-voltage transfer `v = Z_T i`; no noise or saturation.
- `ElectricalLowPassFilter`: optional independent rectangular (default) or Bessel-4 filtering of each V branch before its ADC; disabled by default in the composed receiver. Bessel group delay requires explicit symbol-time adjustment.
- `ADC`: ideal identity (`resolution_bits=None`) or finite-resolution `B`-bit endpoint-inclusive uniform quantizer with explicit clipping at ±`full_scale_voltage`. Quantization step `2*V_FS/(2**B-1)`, with round-to-even code ties; `encode` returns digital codes. Voltage-equivalent digital output retains `ElectricalSignal(unit="V")` and the common grid, and the functional ADC sample rate is `grid.fs`. There is no separate hardware ADC clock.

See the corresponding notebooks under `notebooks/components/` for physical equations, parameter tables, transfer characteristics, quantization metrics and I/Q examples.

## AmplitudeNormalizer, QAMDemapper and CoherentReceiver

AmplitudeNormalizer().normalize(sampled, reference_gain=G) divides both
symbol-spaced I/Q samples by a **known positive real** gain G, in measured
units per normalized coordinate. This changes `SampledSymbols(unit="V")`
(or `"A"`) into `SampledSymbols(unit="normalized")`, preserving baud rate
and sample times. It does not estimate G, rotate I/Q or correct frequency.

QAMDemapper(M, symbol_rate).demap(normalized) returns a BitSignal with
Gray-labelled hard decisions; decide(normalized) returns the nearest ideal
SymbolSignal instead. The input must be `SampledSymbols(unit="normalized")`;
it cannot accept raw V/A measurements or a gain/phase parameter.

The I and Q axis index for L=sqrt(M) is the nearest integer to
(L-1)*(x+1)/2 after clipping x into [-1,+1]. Index-to-Gray conversion is
index XOR (index shifted right by one); the bits of the I axis precede the
bits of the Q axis. Exact decision threshold ties round to the even
index. The demapper never changes its normalized input samples.

CoherentReceiver(M, symbol_rate) composes CoherentFrontend, optional
`receiver_noise` (a `ReceiverNoise` or `None`), separate I/Q TIAs,
optional `lpf_i` and `lpf_q` (each an `ElectricalLowPassFilter` or `None`),
ADCs, SymbolSampler, AmplitudeNormalizer, and QAMDemapper. It receives an optical
signal and optical LO on a matching SimulationGrid and always requires
the positive **real** reference_gain, with return_trace=True exposing all
intermediate physical signals (including raw TIA `voltage_i/q` and
post-LPF `filtered_i/q` in V), measured and normalized samples, decided
constellation points and recovered bits. It assumes aligned TX/LO phase and
frequency; neither phase rotation nor gain estimation is hidden in the system.
Use matching receive RRC filtering in a later
stage when the transmitter uses root-raised-cosine pulses.

See the component and system notebooks with matching basenames and the analog
and WDM coherent-receiver experiments in `notebooks/examples/`. WDM
selection is performed by mixing the optical-field sum against a tuned LO,
then removing the other channel's electrical beat with the optional LPF;
the normalized constellation is calibrated using only the known physical
amplitude gain.

## BERAnalyzer

`BERAnalyzer(M, symbol_rate)` is a read-only measurement instrument for
**uncoded, Gray-labelled square QAM**. It uses exactly the levels and decision
boundaries of `QAMMapper` and `QAMDemapper`, including their non-unit-average
energy normalization: $L=\sqrt{M}$, axis levels between $-1$ and $+1$,
and $E_s=2(L+1)/[3(L-1)]$ for equiprobable ideal symbols.

Select one of four distinct calculations with
`estimate("analytical" | "analytical_measured" | "semi_analytical" | "monte_carlo", ...)`, or
call the matching method directly:

1. **`analytical(esn0_db=...)`** evaluates ideal equiprobable QAM in
   circular complex AWGN. The input is $10\log_{10}(E_s/N_0)$, *not*
   $E_b/N_0$ or optical OSNR. Each normalized I/Q variance is
   $\sigma^2=E_s/[2(E_s/N_0)]$. Gaussian decision-cell probabilities are
   integrated and weighted by the actual Gray-label Hamming distances:
   this is an exact hard-decision BER calculation for this assumed model,
   not just a nearest-neighbour high-SNR approximation.
2. **`analytical_measured(received=..., transmitted_bits=...)`** estimates
   empirical means and unbiased I/Q variances from noisy **normalized**
   decision samples, grouped by the *transmitted* full Gray QAM word (never
   by the decided word). Each observed transmitted class requires at least
   two received samples; absent classes carry zero empirical weight. The
   symbol-class Gaussian marginal distributions are integrated across the
   unchanged QAM decision thresholds, with weights corresponding to the
   actual transmitted-symbol frequencies. The result uses the received
   constellation without assuming ideal centers or a known $E_s/N_0$.
   Nevertheless, an ISI-dependent mixture can be non-Gaussian, so the BER
   inferred from its first two moments need not equal the true BER,
   particularly far out in the tails. No bit errors are counted.
3. **`semi_analytical(noiseless=..., transmitted_bits=..., variance_i=...,
   variance_q=...)`** integrates the Gaussian probability of erroneous
   decisions about *each supplied noiseless normalized symbol*. Its means
   can include deterministic ISI, gain errors and other distortion; variances
   may be scalars or per-symbol I/Q arrays, measured in **normalized
   amplitude squared**, at the **decision instants**. Decision thresholds
   are never recalibrated. The result is a conditional expected BER for the
   supplied transmitted sequence, not an actual error count.
4. **`monte_carlo(received=..., transmitted_bits=...)`** uses the same
   `QAMDemapper` as the receiver, then counts incorrect bits and reports
   both `bit_errors` and `n_bits`. It does not generate noise or estimate
   confidence bounds. Zero counted errors provide only a finite-sample
   bound on the underlying BER, not proof of zero BER.

For a Gaussian decision variable $Y\sim\mathcal{N}(\mu,\sigma^2)$, the
probability of decision cell $[a,b)$ is
$\Phi[(b-\mu)/\sigma]-\Phi[(a-\mu)/\sigma]$. The BER sums these
probabilities weighted by Hamming distance between transmitted and decided
Gray words; it divides by the total number of transmitted bits.

**Distribution extensibility:** analytical and semi-analytical methods, as
well as the new measured-analytical method, currently support only Gaussian
decision statistics. All accept an explicit `distribution` where applicable
and reject other laws instead of silently approximating them. In particular,
future $\chi^2$-type decision-variable laws require their own distribution
parameters and integration; the current measured means and variances do not
by themselves define such a law.

**Important boundary:** the semi-analytical variances must be propagated
through the receiver *before* passing them to this instrument. `ReceiverNoise`
and `ElectricalLowPassFilter` can predict variance on the numerical grid,
but `SymbolSampler`'s fractional cubic interpolation generally mixes
correlated filtered samples. This BERAnalyzer release does not automatically
transform grid-sample variances into off-grid decision-time variances.
The end-to-end regression checks the fully composed optical receiver for
**grid-aligned** symbol times, where the variance prediction is applicable
without interpolation corrections. Non-Gaussian conditional laws are not
supported and are rejected explicitly.

See `../notebooks/instruments/ber_analyzer.ipynb` for the original three-method
AWGN comparison, a deterministic-distortion example, and the new four-method
ISI comparison using the measured-analytical estimator.

## Symbol Sampler

`SymbolSampler(symbol_rate, sampling_phase=0.0).sample(i, q, max_symbols=None)`
returns measured, symbol-spaced complex samples **without changing amplitude or
phase**. Both inputs must be real `ElectricalSignal` objects with identical
grid and physical unit (`V`, `A`, or `normalized`). Output `SampledSymbols`
contains immutable `samples`, `times_s`, `symbol_rate` and `unit`.

Sampling time of symbol `k` is $t_k=(k+\tau)/R_s$, with known phase
$0\le\tau<1$ UI. Every selected time is within the available
`SimulationGrid` record; no extrapolation, wrapping or implicit truncation of
physical units is performed. Fractional numerical sampling positions use
local cubic Hermite interpolation, shared with `ConstellationAnalyzer` in
`core/sampling.py`. This is a numerical approximation to an ideal fractional
delay on already digitized samples, not a physical extra ADC clock or an
exact band-limited reconstruction.

```python
from foc import SymbolSampler, ConstellationAnalyzer
sampler = SymbolSampler(symbol_rate=32e9, sampling_phase=0.0)
measured = sampler.sample(adc_i, adc_q)
result = ConstellationAnalyzer().measure(measured)
result.plot()  # preserves original electrical volts on each axis
```

The component does NOT include a receive matched filter, timing-recovery
algorithm, gain estimator, carrier recovery or QAM decision/demapper.
In particular, an RRC-only transmit filter is not sufficient for zero-ISI
recovery at the symbol centers without receive-side matching. The
`notebooks/components/symbol_sampler.ipynb` model notebook includes a
transmitter→coherent front end→TIA→ADC→sampler physical-voltage check, timing
phase variation and noninteger samples-per-symbol validation.

## EDFA and optical ASE

- Physical gain: `EDFA(gain_db, noise_figure_db)` (noise figure includes finite-gain `1/G` term); flat-spectrum unsaturated model, `n_sp >= 1`.
- Optical ASE statistics: `OpticalNoise`, per-polarization PSD `[W/Hz]`, default 5-THz flat physical band.
- Optical references: `SimulationGrid.optical_reference_frequency_hz` is mandatory for EDFA operation.
- `EDFA.amplify(..., mode="statistical")` returns a noiseless gain-scaled field plus accumulating ASE statistics; `mode="sampled"` returns a noisy field and no statistical ASE to avoid duplicate noise.
- See [edfa_ase.md](edfa_ase.md) for conventions and limitations.


## NoiseBudgetAnalyzer — optical ASE and coherent receiver noise families

- `NoiseBudgetAnalyzer(responsivity_a_per_w=..., receiver_noise=ReceiverNoise(...), lpf=ElectricalLowPassFilter(...), transimpedance_ohm=...)` computes *per-I/Q-branch, current-referred* variances for thermal, shot LO, shot signal, shot ASE and LO-ASE after the same electrical LPF.
- `analyze(amplified.signal, lo, optical_noise=amplified.noise)` consumes only **statistical/unrealized** ASE; no materialization or double counting.
- `NoiseBudget.osnr_linear` is conventional 12.5-GHz, two-ASE-polarization optical OSNR; `NoiseBudget.waveform_snr_linear` is an electrical **waveform** SNR, **not a BER or decision-point SNR**. Grouped source fractions and detailed fractions are separately available.
- `sample_voltages(...)` draws Monte Carlo I/Q with broadband ASE shot and in-band LO–ASE. CW LO at optical reference is required in presence of ASE.
- See [noise budget and limitations](noise_budget.md) and [executable diagnostic](../notebooks/instruments/noise_budget.ipynb).
