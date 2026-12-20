# FOC Simulator

**Copyright and license.** By Universitat Politècnica de Catalunya - BarcelonaTech (UPC), 2026. FOC is distributed under the [MIT License](LICENSE). The project is maintained for teaching and research; attribution of the rights holder is distinct from the authorship of individual contributors.

**FOC — Fiber-Optic Communications Simulator**, a reusable Python library for educational and scientific studies of optical-communication systems.

**Project status (December 2026).** FOC is an actively developed educational simulator. The `main` branch is the integration branch; published release tags provide reproducible snapshots. The base release `FOC_261129_2055` (package version `2026.11.29.2055`) adds nonlinear fiber propagation and incoherent Gaussian Noise (IGN) analysis to the DSP capabilities of `FOC_261128_2018`: chromatic-dispersion propagation and FIR compensation, matched filtering, reference-aided decision optimization, frequency-offset recovery and carrier-phase recovery. Pin a published, tested release for reproducible notebooks rather than installing a moving development branch.

**Aligned dual polarization on `dp-development`.** [DPTransmitter and DPCoherentReceiver](docs/reference.md#aligned-dual-polarization-systems) share carrier and LO fields across two SP paths. Use `acquire()` for waveform DSP before sampling. The new classes require this branch or a commit that includes them. The base release tag is unchanged.

Work through [passive optics](notebooks/components/passive_optics.ipynb), [DP transmission](notebooks/systems/dp_transmitter.ipynb) and [DP coherent detection](notebooks/systems/dp_coherent_receiver.ipynb) in order. Each notebook can also run independently.

**Core capabilities.** FOC provides modular transmitters, ideal coherent I/Q reception, optional Gaussian shot and thermal noise, electrical filtering, ADCs, known-timing symbol sampling, known-gain normalization, Gray QAM demapping, optical attenuation, EDFAs and ASE, optical filtering, amplified-link experiments and several BER estimators. Individual component notebooks and examples document assumptions and limitations.

**Nonlinear fiber:** `NonlinearFiber` implements fixed-step symmetric SSFM with loss, second-/third-order dispersion and Kerr: scalar NLSE for `OpticalSignal` and Manakov for `JonesOpticalSignal`. See the [component tutorial](notebooks/components/nonlinear_fiber.ipynb) and [physical conventions and limits](docs/nonlinear_fiber.md).

**Gaussian Noise model:** `GNModel` and `GNLinkAnalyzer` provide closed-form incoherent GN estimates of center-channel nonlinear interference, ASE, SNR and optimum launch power for homogeneous amplified WDM links. Channel power includes both polarizations. The [GN model tutorial](notebooks/instruments/gn_model.ipynb) and [SSFM comparison](notebooks/instruments/gn_model_validation.ipynb) explain the assumptions and exploratory single- and ten-span validation. Coherent accumulation corrections, adaptive polarization recovery and automatic nonlinear `AmplifiedLink` composition are not implemented.

**Electrical filtering:** `ElectricalLowPassFilter` offers an optional **fourth-order Bessel response** with its actual analog phase and group delay, in addition to the original rectangular zero-phase response (still the default). Its [expanded component notebook](notebooks/components/electrical_low_pass_filter.ipynb) compares magnitude, phase, step responses, noise bandwidth and QAM sampling-time alignment. See the [Bessel release notes](docs/release_notes_bessel4.md). The previous release's [QAM-alphabet De Bruijn generators](docs/release_notes_qam_debruijn.md) remain available.

**Instructor guide for OFT:** The [EDFA/ASE session notebook](notebooks/examples/edfa_ase_session_instructor.ipynb) combines single-EDFA noise regimes, optical/electrical filter optimization from QPSK through 256-QAM, and a 12-span amplified-link BER experiment. The [teacher notes](docs/oft_edfa_ase_instructor_guide.md) describe reproducibility, estimator assumptions and physical limitations. The notebook includes embedded figures; selected reference figures are exported in `reference_figures/`.

**Optical filtering:** `OpticalFilter` models rectangular, Gaussian and super-Gaussian **optical** bandpasses. Its `SpectralOpticalNoise` output retains *frequency-shaped* ASE over the entire physical noise band, so the coherent `NoiseBudgetAnalyzer` can distinguish LO–ASE beat noise from broadband ASE-related shot noise. The [optical filter component notebook](notebooks/components/optical_filter.ipynb) validates the physics. The [filter optimization example](notebooks/examples/optical_filter_tradeoffs.ipynb) compares optical/electrical bandwidth, QPSK–256-QAM, deterministic EVM, BER and cascaded ROADM narrowing. See the [model and limitations](docs/optical_filter.md) and [release notes](docs/release_notes_261115_optical_filter.md).

**Amplified links:** `FiberSpan` introduces passive fiber attenuation for scalar and Jones optical fields while applying the corresponding power loss to statistical ASE. `AmplifiedLink` composes multiple fiber/EDFA stages, reports per-stage signal power and conventional OSNR, and supports both sampled and statistical ASE. Try the [FiberSpan notebook](notebooks/components/fiber_span.ipynb) and the [amplified optical link example](notebooks/examples/amplified_optical_link.ipynb). See the [model and limitations](docs/amplified_link.md) and [release notes](docs/release_notes_261115_link.md).

## Quick start for students

Install FOC once per Python environment and select that environment as the kernel for every notebook you want to run. The [DP guides](notebooks/README.md) require the passive optics and dual-polarization systems from [revision cf64dcd](https://github.com/joangene/FOC/commit/cf64dcdd942256d2352904d25de68c300a68e3b4) or a later revision containing those features. The base release and this development revision both report version `2026.11.29.2055`.

For a persistent installation, follow the local steps below. For a temporary notebook environment, see [Google Colab](#google-colab).

### Local installation

Use Python 3.10 or newer. The editable install includes NumPy, Matplotlib, JupyterLab and the test dependencies. The steps below use VS Code with the Python and Jupyter extensions.

### Step 1 — Install FOC

1. Use a Git checkout or extract a ZIP of the desired revision. For the DP guides, use `dp-development`.
2. Open the **FOC folder** in VS Code (`File > Open Folder`). You should see `pyproject.toml` and this `README.md` at its root.
3. Open a terminal (`Terminal > New Terminal`). Make sure the terminal is in that same folder.
4. Run **this command**:

   ```bash
   python -m pip install -e ".[notebooks,dev]"
   ```

   On Windows, if the `python` command is unavailable, try `py -m pip install -e ".[notebooks,dev]"` instead.

**What does `-e` mean?** It installs FOC in *editable* mode. When you change a Python file in `src/foc/`, you do not need to reinstall FOC. You may still need to restart the Jupyter kernel to load the modified code.

### Step 2 — Check the installation

Run:

```bash
python -c "import foc; print(foc.__file__)"
```

The path should point to the FOC source folder you selected. For the DP guides, verify that your environment can import the new classes.

```bash
python -c "from foc import OpticalSplitter, DPTransmitter, DPCoherentReceiver"
```

To run the optional regression tests, use the same terminal.

```bash
python -m pytest -q
```

### Step 3 — Open and execute a notebook

1. Open [notebooks/00_foundations.ipynb](notebooks/00_foundations.ipynb).
2. Use **Select Kernel** (top-right of the notebook) to select **the same Python environment** where you installed FOC.
3. Click **Run All**, or run the cells one by one.
4. Next, explore the [transmitter](notebooks/systems/transmitter.ipynb), [coherent receiver](notebooks/systems/coherent_receiver.ipynb), or the full [notebook index](notebooks/README.md).

### Step 4 — Work from your own folder

**Your experiments do not have to live inside the FOC folder.** Once installed, FOC is importable from any notebook or Python script using the same Python environment:

```python
from foc import SimulationGrid, Transmitter, OSA
```

We recommend keeping your own notebooks, generated figures, and results in a **separate folder**. There is no need to copy `src/foc/` or modify `sys.path`.

### If something does not work

- **`ModuleNotFoundError: No module named 'foc'`:** FOC was not installed in the Python environment selected by your notebook. Check **Select Kernel**, then rerun the installation command in the correct environment.
- **Missing `matplotlib`, `ipykernel`, or another notebook dependency:** rerun `python -m pip install -e ".[notebooks,dev]"` in the FOC root folder and select that environment.
- **Notebook works in FOC but not in your assignment folder:** the two notebooks probably use different Python kernels. Use the same environment in both.
- **Changes to a component do not appear:** restart the Jupyter kernel and rerun the cells.

### Google Colab

In a fresh runtime, run this command in a separate setup cell before the first import. It installs the FOC revision used to validate the three DP guides. NumPy is a dependency of FOC.

```python
%pip install "git+https://github.com/joangene/FOC.git@cf64dcdd942256d2352904d25de68c300a68e3b4" matplotlib
```

Repeat the setup only when you start a new environment that lacks these packages. If you already imported another FOC revision, restart the kernel before running the guide.

## First optical transmitter simulation

```python
from foc import SimulationGrid, Transmitter, BitGenerator, OSA

grid = SimulationGrid(fs=256e9, N=8192)
tx = Transmitter(grid, M=16, symbol_rate=32e9,
                 bit_generator=BitGenerator(seed=2026))
optical = tx.transmit()

osa = OSA(rbw=1e9, center=0, span=200e9)
spectrum = osa.measure(optical)
spectrum.plot()
```

Inspect intermediate stages with `tx.transmit(return_trace=True)` or directly connect individual components for custom experiments.

## Analog coherent reception (first receiver component)

```python
from foc import Laser, CoherentFrontend

lo = Laser(power_dbm=10).emit(grid)
i_rx, q_rx = CoherentFrontend(responsivity=0.8).detect(optical, lo)
# i_rx and q_rx: ElectricalSignal(unit="A")
```

This first component implements an ideal 90° hybrid and balanced detection. The notebook [CoherentFrontend](notebooks/components/coherent_frontend.ipynb) explains the physics, LO power and phase, frequency-offset beating, I/Q eyes and constellations. The TIA and ADC are independent downstream electrical components; analog noise and receiver DSP are outside the scope of these functional blocks.

## Ideal transimpedance amplifier (second receiver component)

```python
from foc import TIA
v_i, v_q = TIA(transimpedance_ohm=500).amplify(i_rx), TIA(transimpedance_ohm=500).amplify(q_rx)
# v_i and v_q: ElectricalSignal(unit="V")
```

The [TIA notebook](notebooks/components/tia.ipynb) validates the analog current-to-voltage conversion and shows the I/Q voltage eyes and constellation. It deliberately adds no saturation, bandwidth limitation or noise.

## Analog-to-digital conversion (third receiver component)

```python
from foc import ADC

adc = ADC(resolution_bits=8, full_scale_voltage=0.7)
digital_i, digital_q = adc.convert(v_i), adc.convert(v_q)
codes_i = adc.encode(v_i)  # Unsigned integer codes for finite B
```

The [ADC notebook](notebooks/components/adc.ipynb) documents the finite-resolution transfer characteristic, quantization error, clipping, I/Q eyes and voltage-domain constellations. ADC outputs are voltage-equivalent digital samples on the existing grid. At this stage `grid.fs` is also the ADC sampling rate; no independent hardware ADC sample clock or resampling is implemented.

## Optional electrical low-pass filtering before the ADC

```python
from foc import ElectricalLowPassFilter

lpf = ElectricalLowPassFilter(cutoff_frequency_hz=28e9)  # original rectangular default
bessel_lpf = ElectricalLowPassFilter(cutoff_frequency_hz=28e9, response="bessel4")
filtered_i, filtered_q = lpf.filter(v_i), lpf.filter(v_q)
digital_i, digital_q = ADC().convert(filtered_i), ADC().convert(filtered_q)
```

The [ElectricalLowPassFilter notebook](notebooks/components/electrical_low_pass_filter.ipynb) shows the ideal zero-phase brick-wall model **and** the fourth-order Bessel model, comparing frequency-response phase and magnitude, step ringing, noise bandwidth and QAM EVM. Both accept physical voltages, retain the input grid and have unit DC gain. The Bessel phase response introduces a **real group delay**; symbol-sampling instants are **not** automatically shifted to compensate it. The frequency-domain implementation applies circular convolution to the periodic frame (steady-state extension), not a physical zero-initial-condition analog transient. It cannot undo aliasing from an insufficiently fast numerical sampling grid.

For the composed receiver, supply `lpf_i=ElectricalLowPassFilter(...)` and
`lpf_q=ElectricalLowPassFilter(...)` to `CoherentReceiver`. Both default to
`None`, so pre-existing receiver simulations follow their original path.

## Optional shot and thermal receiver noise

```python
from foc import ReceiverNoise, CoherentReceiver

noise = ReceiverNoise(
    shot_noise=True,
    thermal_noise_density_a_per_sqrt_hz=20e-12,
    seed=2026,
)
rx = CoherentReceiver(M=16, symbol_rate=32e9, receiver_noise=noise)
```

Shot and thermal-noise currents are added to both I/Q balanced photocurrents
**before the TIA and electrical LPF**. The `generate()` method draws
independent I/Q waveforms; `statistics()` predicts noise PSD and variance
without random draws,
including LPF noise-bandwidth effects. The noise is Gaussian and white within
the sampled numerical band. Input-referred thermal noise is specified in
A/√Hz; it is **not** calculated from the TIA transimpedance. The default
`receiver_noise=None` preserves previous noiseless results.

See the [ReceiverNoise notebook](notebooks/components/receiver_noise.ipynb) for
the physical equations and three visual comparisons of simulated and
analytical noise. Optical ASE is modeled separately by `EDFA` and
`OpticalNoise`; non-Gaussian photon counting is not included. BER estimation is now available as a separate instrument.

## BER estimation: ideal analytical, measured analytical, semi-analytical and Monte Carlo

```python
from foc import BERAnalyzer

ber = BERAnalyzer(M=16, symbol_rate=32e9)
reference = ber.estimate("analytical", esn0_db=15).ber
# Given normalized received symbols and their transmitted Gray bits:
# measured_ber = ber.estimate("analytical_measured", received=symbols,
#                             transmitted_bits=tx_bits).ber
# observed = ber.estimate("monte_carlo", received=symbols,
#                         transmitted_bits=tx_bits)
```

`BERAnalyzer` does not alter the receive chain, recover a carrier or estimate
an SNR. Its four methods are deliberately distinct:

- **Analytical:** exact uncoded Gray square-QAM BER for *ideal equiprobable*
  symbols and circular Gaussian AWGN, using electrical $E_s/N_0$ in dB.
- **Measured analytical:** estimates separate I/Q means and variances for
  each **transmitted QAM symbol class** from the noisy received decisions,
  then integrates Gaussian probability over the fixed Gray decision cells.
  Deterministic shifts and extra spread are included in the fitted statistics,
  but non-Gaussian ISI mixtures can make low-BER predictions inaccurate.
  Requires at least two received occurrences of every transmitted class.
- **Semi-analytical:** integrates Gaussian decision probabilities about the
  supplied *noiseless, possibly distorted* normalized symbols, using known
  I/Q noise variances **at each symbol decision instant**.
- **Monte Carlo:** demaps actual noisy normalized symbols and counts errors
  against the transmitted Gray bits. Zero observed errors are not proof of
  zero BER.

The public name `analytical_measured` deliberately does not encode a specific
probability law; its `distribution` argument currently supports only
`"gaussian"` and explicitly rejects future alternatives such as `"chi2"`.
Noise variances for the semi-analytical method must already include any LPF
and sampling effects. In particular, fractional sample-time interpolation
changes variance through correlations: this release does **not** infer it
automatically from the unfiltered shot/thermal PSD. See the
[BERAnalyzer notebook](notebooks/instruments/ber_analyzer.ipynb) for the
equations, plotted comparisons and a four-estimator ISI experiment with
precomputed outputs.

## Known-timing symbol sampling (receiver DSP)

```python
from foc import SymbolSampler, ConstellationAnalyzer

sampler = SymbolSampler(symbol_rate=32e9, sampling_phase=0.0)
received = sampler.sample(digital_i, digital_q)
# received.samples: symbol-spaced complex physical voltage values
# received.times_s: timing reference [s]; received.unit == "V"
ConstellationAnalyzer().measure(received).plot()
```

The [SymbolSampler notebook](notebooks/components/symbol_sampler.ipynb) documents the
ideal known-timing model, sampling-phase errors, voltage-domain constellations,
ADC resolution, and fractional numerical samples per symbol. Its output is a
`SampledSymbols` object, **not** a decided QAM word stream. No matched filter,
clock estimation, carrier recovery or demapper is included. Input I/Q units
are preserved and the receiver never uses transmitted bits for correction.

## Amplitude normalization, QAM demapping and coherent reception

`AmplitudeNormalizer().normalize(received, reference_gain=G)` converts
measured symbol-spaced voltages (or currents) into normalized QAM coordinates.
`G` is a **required, known, positive real amplitude gain** in physical
units per unit-normalized QAM coordinate. It does not estimate gain or
correct relative carrier phase. The known gain in the examples is
0.6324555320 V/symbol: 0-dBm TX laser, 10-dBm LO, 500-ohm TIA,
0.8-A/W responsivity, unit transmitter scaling and an ideal IQ modulator.
This is not a universal default.

`QAMDemapper(M, symbol_rate)` accepts only
`SampledSymbols(unit="normalized")`. It makes independent I/Q
nearest-neighbor decisions and returns Gray bits; no gain, phase or frequency
adjustment is performed in this component.

CoherentReceiver(M, symbol_rate).receive(signal, lo,
reference_gain=..., return_trace=True) composes CoherentFrontend, independent
I/Q TIAs, optional electrical filters, ADCs, SymbolSampler, AmplitudeNormalizer and QAMDemapper. The returned ReceptionTrace
exposes the optical inputs, I/Q photocurrents and voltages, optional-filter outputs, ADC outputs,
symbol-spaced voltage samples, normalized samples, decided symbols and recovered bits.

See the executable notebooks:

- [Known-amplitude normalization](notebooks/components/amplitude_normalizer.ipynb).
- [QAM demapping and inverse Gray labels](notebooks/components/qam_demapper.ipynb).
- [Integrated coherent receiver](notebooks/systems/coherent_receiver.ipynb).
- [Analog coherent receiver study](notebooks/examples/analog_coherent_receiver.ipynb),
  including LO power, LO phase, ADC resolution/clipping and sampling phase.
- [WDM coherent channel selection](notebooks/examples/wdm_coherent_receiver.ipynb),
  with 16-QAM/32-GBd and 64-QAM/40-GBd channels, two LO choices, electrical
  spectra, before/after constellations, eyes and known-reference EVM.
- [Physical receiver BER versus LO power](notebooks/examples/coherent_receiver_ber.ipynb):
  complete noisy reception, shot/thermal noise crossover, LPF-induced distortion,
  and analytical/semi-analytical/Monte Carlo BER comparison.
- [Student practical](docs/analog_coherent_receiver_practical.md) — assignment
  and physical checks without implementation code.

The **simple composed receiver in this section** assumes that the LO is **frequency- and
phase-aligned with the selected channel**. Other WDM channels can produce
out-of-band electrical beats, removed here by an ideal LPF. That composed receiver does not automatically apply the separate carrier-recovery,
matched-filter or decision-optimization components available as separate modules.
For a transmitted RRC waveform, a matched RRC receive filter is needed for
the theoretical zero-ISI result.

## DSP components

The following modules have corresponding explanatory notebooks under `notebooks/components/`:

- [ChromaticDispersion](notebooks/components/chromatic_dispersion.ipynb) — ideal linear chromatic-dispersion propagation.
- [CDCompensator](notebooks/components/cd_compensator.ipynb) — finite FIR compensation with a selectable window; see Savory's 2008 FIR treatment.
- [MatchedFilter](notebooks/components/matched_filter.ipynb) — receiver-side RRC filtering and its effect on ISI and noise.
- [DecisionOptimizer](notebooks/components/decision_optimizer.ipynb) — ideal, reference-aided sampling/threshold optimization (not a blind receiver).
- [FrequencyOffsetRecovery](notebooks/components/frequency_offset_recovery.ipynb) — blind fourth-power frequency-offset estimation and correction.
- [CarrierPhaseRecovery](notebooks/components/carrier_phase_recovery.ipynb) — Viterbi–Viterbi for QPSK and Blind Phase Search for square QAM, including quadrant ambiguities and cycle slips.

These models are intentionally modular. Exercises may combine them without implying that the assembled receiver includes a complete practical synchronization chain.

## Structure

```text
FOC/
├── src/foc/
│   ├── core/                 Numerical grid and signal classes
│   ├── components/           Transmitter and receiver physical/DSP blocks
│   ├── systems/              Composed systems (Transmitter, CoherentReceiver)
│   └── instruments/          OSA, ConstellationAnalyzer, EyeDiagram, BERAnalyzer
├── notebooks/
│   ├── 00_foundations.ipynb
│   ├── components/           One documentation notebook per component
│   ├── systems/
│   ├── instruments/
│   └── examples/             Curated reusable simulator experiments
├── tests/                    Physical contracts and regression tests
├── docs/                     Architecture, conventions and reference
└── pyproject.toml            Editable Python package configuration
```

**No top-level `figures/` directory.** Output data and figure exports belong in an external experiment/research folder. Explanatory plots are embedded in their notebooks; documentation-only assets may be added under `docs/assets/` later if needed.

## Documentation and navigation

- [Notebook index](notebooks/README.md) — direct correspondence to modules, with links.
- [Architecture](docs/architecture.md) — physical processing chain, code layout, component/system/instrument separation.
- [Signal conventions](docs/signals.md) — units, normalization, sampling, carrier reference, FFT.
- [Detailed model reference](docs/reference.md) — preserved model-specific explanations from v14.

FOC notebook Markdown uses `$...$` for inline formulas and `$$...$$` for display formulas (not the alternative `\(...\)` or `\[...\]` delimiters). This avoids VS Code rendering inconsistencies. An automated test checks this convention.

Each physical block has a corresponding executable notebook with the **same basename**, e.g., `src/foc/components/iq_modulator.py` ⇔ `notebooks/components/iq_modulator.ipynb`. The `.py` file remains importable without Jupyter.

## Migration note for v14 users

- `from optical_simulator import ...` becomes `from foc import ...`.
- The algorithms, numerical conventions, default model parameters and public class/method names remain the same.
- `notebooks/NN_name.ipynb` have moved into the relevant category and lost their numerical prefix, except `00_foundations.ipynb`.
- Install with `pip install -e .` once before importing FOC or running notebooks.

## Scope and limitations

FOC is an **educational and research-oriented simulator**, not a validated commercial system-design tool. It supports single-polarization and aligned dual-polarization coherent signals, modular transmitter/receiver components, optical attenuation, chromatic dispersion, EDFA/ASE noise, electrical/optical filtering, Gaussian receiver noise, and several analytical and numerical BER estimators.

The available DSP includes chromatic-dispersion FIR compensation, RRC matched filtering, a **reference-aided ideal** decision optimizer, blind fourth-power frequency-offset estimation, QPSK Viterbi–Viterbi phase estimation and square-QAM Blind Phase Search. The latter do **not** resolve the global 90° phase ambiguity automatically; cycle slips are possible. The ideal decision optimizer is not a practical timing-recovery algorithm.

The current component set does **not** provide a complete practical coherent-receiver DSP chain: in particular, automatic clock/timing recovery and adaptive 2×2 polarization MIMO/PMD equalization are outside the present implementation. Scalar and Manakov Kerr propagation and closed-form IGN estimates are available, but the numerical GN comparison is exploratory and does not constitute comprehensive nonlinear-system validation. Physical and numerical assumptions vary by component; consult each notebook before interpreting results. There is no drag-and-drop block-diagram interface.


### New optional optical reference and Jones signal

```python
from foc import SimulationGrid, JonesOpticalSignal, Laser
import numpy as np

grid = SimulationGrid(64e9, 1024, optical_reference_frequency_hz=193.4e12)
sp = Laser(power_dbm=0).emit(grid)
dp = JonesOpticalSignal.from_single(sp)
rotated = dp.transform([[1/np.sqrt(2), -1/np.sqrt(2)],
                        [1/np.sqrt(2),  1/np.sqrt(2)]])
assert np.isclose(rotated.average_power, sp.average_power)
```

This example rotates a field without modeling PMD. Direct DP decisions require alignment with the receiver axes.
See `docs/architecture.md` for the staged development plan.

## Optical amplification and ASE

The simulator includes a flat-gain `EDFA` with physical NF/ASE, compatible with both single- and dual-polarization fields. ASE can be transported as an `OpticalNoise` PSD or materialized as sampled complex Gaussian optical noise. Refer to [EDFA / ASE model](docs/edfa_ase.md), [EDFA component notebook](notebooks/components/edfa.ipynb), and [release notes](docs/release_notes_261115_edfa.md).


## Coherent receiver noise budget — one EDFA

The [NoiseBudgetAnalyzer notebook](notebooks/instruments/noise_budget.ipynb) compares the receiver's shot, thermal and LO–ASE contributions and shows explicitly that **optical OSNR is not electrical SNR**. It includes the shot-limited baseline without EDFA, a single-EDFA regime map, LO-power sensitivity and Monte Carlo validation. ASE shot power includes both physical polarizations and the entire ASE band; beat noise uses only the resolvable LO-copolarized band. The result reports **electrical waveform SNR** (not decision-time SNR or BER). See [model/limitations](docs/noise_budget.md).

## Optical filtering and ASE-aware receiver study

The component [OpticalFilter](notebooks/components/optical_filter.ipynb) and the end-to-end [QAM optical/electrical filtering example](notebooks/examples/optical_filter_tradeoffs.ipynb) are now available. The physically bandlimited ASE is **not flattened after filtering**: use the spectral representation to keep both the full optical power (ASE shot) and the in-band beat contribution. Read [implementation details](docs/optical_filter.md) for the limitations of the zero-phase model and for interpreting filtered OSNR.
