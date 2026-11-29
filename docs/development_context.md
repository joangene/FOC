# FOC — live development context

Last updated: 2026-11-29. This is a rolling handover, not a chronological log. Replace obsolete status here; use Git history for earlier versions. Permanent development rules: [AGENTS.md](../AGENTS.md).

## Current objective and next action
Implement and validate dual-polarization **channel propagation (Manakov SSFM)**. Do not develop DP transmitters or receivers now; they are explicitly deferred, as are PMD and adaptive 2×2 MIMO. Preserve the scalar NLSE implementation and SP interfaces. Decide the public Manakov component name/API after inspecting the existing components. For initial channel tests, build Jones fields from independent SP waveforms on one grid; assume aligned axes and ideal lasers if needed. This is a proposed validation setup, not a complete physical DP transceiver.

## Repository state at handover
Working branch: nonlinear-fiber-development. Verified on GitHub before this documentation update: HEAD 65f4ae7b755e71c1696b5930031ba2fae239cb2f, ahead of gn-development by 2 commits, dsp-development by 4 and main by 6; behind each by 0. main and release/oft-2026-v1 must not be modified without agreement. Other branches: dsp-development, gn-development. Maintainer has switched local checkout to nonlinear-fiber-development in GitHub Desktop; a local gn_model.ipynb change was to be retained on gn-development, not discarded; exact stash state/content unverified.

## Implemented versus pending
- Core: OpticalSignal is a 1-D complex field in sqrt(W); JonesOpticalSignal composes two OpticalSignal objects x/y on an identical SimulationGrid, with combine/split/from_single/transform and total power |Ax|²+|Ay|². Optional absolute optical reference and relative laser offsets.
- Transmitter and CoherentReceiver are SP only, including on dsp-development. No DP-QAM transceiver or adaptive polarization equalizer exists. Architecture roadmap describes future composition with a shared laser realization and correctly split common LO; it is not implementation evidence.
- EDFA, OpticalNoise, loss-only FiberSpan and AmplifiedLink support Jones fields; statistical and sampled ASE must not be counted twice. Existing AmplifiedLink does not automatically apply nonlinear propagation.
- GNModel and GNLinkAnalyzer: closed-form incoherent GN (IGN) for the center channel of homogeneous transparent WDM; odd channel count, equal powers/spacings, approximately rectangular non-overlapping spectra, locally white NLI, lumped amplification restoring span loss. Per-channel power is total across both polarizations. ASE and NLI are separate. No coherent accumulation correction. See src/foc/instruments/gn_model.py and notebooks/instruments/gn_model.ipynb.
- NonlinearFiber: scalar fixed-step symmetric Strang SSFM, loss, beta2/beta3 and Kerr; exact linear path at gamma=0; no ASE generation. Explicitly rejects JonesOpticalSignal. See [model documentation](nonlinear_fiber.md), src/foc/components/nonlinear_fiber.py, tests/test_nonlinear_fiber.py and notebooks/components/nonlinear_fiber.ipynb.
- Prior session reported 21 scalar tests and 728 total passing. These counts are historical reports, NOT rerun in this handover. Notebook and documentation exist; their execution has not been independently verified here.

## Physical and numerical conventions
Keep the existing scalar NLSE sign convention and FFT/grid conventions. Power attenuation alpha_p = ln(10)/10 * attenuation_db_per_km, with field decay exp(-alpha_p*z/2). beta2 and beta3 are signed and supplied in ps²/km and ps³/km; converted to seconds internally. gamma in W^-1 km^-1. Scalar Kerr phase is -gamma*h*|A|². In Manakov the common nonlinear phase is -(8/9)*gamma*h*(|Ax|²+|Ay|²), with the same linear operator on both fields. The physical gamma is not pre-scaled by 8/9 in the API. This is a proposed implementation convention consistent with the scalar code and GN normalization. Manakov with an empty orthogonal component is not the scalar NLSE at the same physical gamma. Propagate the complete WDM comb on each polarization, not separate channels, to capture interchannel nonlinear coupling. FFT boundaries are periodic; check temporal window, spectral aliasing and longitudinal convergence.

## Validation and next milestones
1. Implement Manakov without changing existing scalar behavior. Independently test exact linear and pure-Kerr limits, loss/energy, common phase, polarization-rotation equivariance, the zero-orthogonal-field limit with gamma scaled by 8/9, input immutability and step convergence. Run regression tests.
2. Document the implementation and create/update a focused component notebook; validate representative dual-polarization WDM. Do not build new Tx/Rx systems for this milestone.
3. Compare NLI quantitatively with IGN using consistent total DP per-channel power, bandwidth, receiver filtering and NLI estimator; separate deterministic phase/gain from noise and establish a linear reference. Verify sampling, step size and statistical diversity. Expect potential differences from Gaussianity, initial dispersion transient and coherent span accumulation; do not force agreement. Avoid ASE/NLI double counting. Exact comparison protocol remains to be agreed.
4. Future, not current scope: complete physical DP Tx/Rx, shared laser/LO, polarization mixing and MIMO.

## OFT teaching context (MET, ETSETB, UPC — Barcelona)
The current development serves the OFT course in the MET master's program at ETSETB in Barcelona, not SCUT. The earlier SCUT course is separate historical context.

Transoceanic WDM Design Challenge: 8000 km, 300 GHz available optical band, fixed fiber/amplification, homogeneous WDM, code rate 0.8 and pre-FEC BER <= 1e-3; maximize net capacity by optimizing channel count, spacing, symbol rate, QAM order and launch power. Finite FIR CD compensation and matched filter required; full synchronization/CPR not mandatory. Single reference channel simulation with analytical GN contribution from the comb; representative SSFM validation. These are recovered prior decisions; final assignment specification and fixed link parameters still need confirmation. Schedule: Nov 30 GN/WDM and project launch; Dec 7 no class; Dec 14/21 supervised work; Jan 11 2027 presentations.

## References and navigation
- Poggiolini (2012), The GN Model of Non-Linear Propagation in Uncompensated Coherent Optical Systems, JLT 30(24), DOI: 10.1109/JLT.2012.2217729.
- Poggiolini et al. (2014), The GN-Model of Fiber Non-Linear Propagation and its Applications, JLT 32(4), DOI: 10.1109/JLT.2013.2295208. Current GN code references Eqs. (39), (51), (56).
- Original teaching reference: OFT_W03_Nonlinear_Fiber_Propagation_and_Solution_261019_1530.ipynb (19 Oct 2026), supplied in chat; not the same as the component notebook. Licensed IEEE PDFs supplied in chat; do not redistribute them in this public repository.
- [Architecture](architecture.md), [forensics](architecture_forensics_261114.md), [roadmap](architecture_roadmap_261115.md), [signal conventions](signals.md), [reference](reference.md), [ASE](edfa_ase.md), [amplified links](amplified_link.md), [noise budget](noise_budget.md). Historical roadmap/status sections may predate current code; verify before treating them as current.
