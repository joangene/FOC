# FOC — live development context

Last updated: 2026-11-29. This document records current technical status, design decisions and planned development. Replace obsolete status here; use Git history for earlier versions. Permanent development rules: [AGENTS.md](../AGENTS.md).

## Current objective and next action
Execute and verify the expanded Manakov component notebook, then establish the quantitative GN/SSFM comparison protocol. Do not develop DP transmitters or receivers now; they are explicitly deferred, as are PMD and adaptive 2×2 MIMO. Preserve the scalar NLSE implementation and SP interfaces. The agreed public component is NonlinearFiber for both signal types; the input type selects NLSE or Manakov. For initial channel tests, build Jones fields from independent SP waveforms on one grid; assume aligned axes and ideal lasers if needed. This is a proposed validation setup, not a complete physical DP transceiver.

## Repository state
Active feature branch: nonlinear-fiber-development, based on gn-development, which incorporates dsp-development. The stable release and main remain separate.

## Implemented versus pending
- Core: OpticalSignal is a 1-D complex field in sqrt(W); JonesOpticalSignal composes two OpticalSignal objects x/y on an identical SimulationGrid, with combine/split/from_single/transform and total power |Ax|²+|Ay|². Optional absolute optical reference and relative laser offsets.
- Transmitter and CoherentReceiver are SP only, including on dsp-development. No DP-QAM transceiver or adaptive polarization equalizer exists. Architecture roadmap describes future composition with a shared laser realization and correctly split common LO; it is not implementation evidence.
- EDFA, OpticalNoise, loss-only FiberSpan and AmplifiedLink support Jones fields; statistical and sampled ASE must not be counted twice. Existing AmplifiedLink does not automatically apply nonlinear propagation.
- GNModel and GNLinkAnalyzer: closed-form incoherent GN (IGN) for the center channel of homogeneous transparent WDM; odd channel count, equal powers/spacings, approximately rectangular non-overlapping spectra, locally white NLI, lumped amplification restoring span loss. Per-channel power is total across both polarizations. ASE and NLI are separate. No coherent accumulation correction. See src/foc/instruments/gn_model.py and notebooks/instruments/gn_model.ipynb.
- NonlinearFiber: fixed-step symmetric Strang SSFM, scalar NLSE for OpticalSignal and Manakov for JonesOpticalSignal; loss, beta2/beta3 and Kerr; exact linear path at gamma=0; no ASE generation. See [model documentation](nonlinear_fiber.md), src/foc/components/nonlinear_fiber.py, tests/test_nonlinear_fiber.py and notebooks/components/nonlinear_fiber.ipynb.
- The full regression suite was reported passing locally on 2026-11-29: 912 tests passed. Nine Manakov cases were added. The existing component notebook now includes Manakov examples with assertions for exact Kerr/linear limits, attenuation, unitary rotations, single-axis reduction and DP-WDM longitudinal convergence. An independent NumPy check of the representative numerical fixtures gave a DP-WDM refinement ratio of 4.0433; full notebook execution with the installed FOC package remains pending.

## Physical and numerical conventions
Keep the existing scalar NLSE sign convention and FFT/grid conventions. Power attenuation alpha_p = ln(10)/10 * attenuation_db_per_km, with field decay exp(-alpha_p*z/2). beta2 and beta3 are signed and supplied in ps²/km and ps³/km; converted to seconds internally. gamma in W^-1 km^-1. Scalar Kerr phase is -gamma*h*|A|². In Manakov the common nonlinear phase is -(8/9)*gamma*h*(|Ax|²+|Ay|²), with the same linear operator on both fields. The physical gamma is not pre-scaled by 8/9 in the API. This convention is implemented and consistent with the scalar code and GN normalization. Manakov with an empty orthogonal component is not the scalar NLSE at the same physical gamma. Propagate the complete WDM comb on each polarization, not separate channels, to capture interchannel nonlinear coupling. FFT boundaries are periodic; check temporal window, spectral aliasing and longitudinal convergence.

## Validation and next milestones
1. Manakov code and unit tests implemented; full local regression suite reported passing (912 tests).
2. Manakov examples and documentation added to the existing component notebook. Run all cells with the installed FOC package to complete notebook-level validation. No new Tx/Rx systems.
3. Compare NLI quantitatively with IGN using consistent total DP per-channel power, bandwidth, receiver filtering and NLI estimator; separate deterministic phase/gain from noise and establish a linear reference. Verify sampling, step size and statistical diversity. Expect potential differences from Gaussianity, initial dispersion transient and coherent span accumulation; do not force agreement. Avoid ASE/NLI double counting. Exact comparison protocol remains to be agreed.
4. Future, not current scope: complete physical DP Tx/Rx, shared laser/LO, polarization mixing and MIMO.

## References and navigation
- Poggiolini (2012), The GN Model of Non-Linear Propagation in Uncompensated Coherent Optical Systems, JLT 30(24), DOI: 10.1109/JLT.2012.2217729.
- Poggiolini et al. (2014), The GN-Model of Fiber Non-Linear Propagation and its Applications, JLT 32(4), DOI: 10.1109/JLT.2013.2295208. Current GN code references Eqs. (39), (51), (56).
- Scalar SSFM reference: OFT_W03_Nonlinear_Fiber_Propagation_and_Solution_261019_1530.ipynb (19 Oct 2026). The FOC component notebook is notebooks/components/nonlinear_fiber.ipynb.
- [Architecture](architecture.md), [forensics](architecture_forensics_261114.md), [roadmap](architecture_roadmap_261115.md), [signal conventions](signals.md), [reference](reference.md), [ASE](edfa_ase.md), [amplified links](amplified_link.md), [noise budget](noise_budget.md). Historical roadmap/status sections may predate current code; verify before treating them as current.
