# FOC — development instructions

Read [the live development context](docs/development_context.md) before making changes. Consult the current source, tests and [architecture](docs/architecture.md), [signal conventions](docs/signals.md), [reference](docs/reference.md), and [architecture roadmap](docs/architecture_roadmap_261115.md) as needed. Code and reproducible tests take precedence over outdated documentation; explicitly flag discrepancies.

## Design principles
- FOC is a modular educational and research-oriented optical-communications simulator. Prefer physically transparent, testable components to unnecessary abstraction or feature growth.
- Preserve existing single-polarization interfaces and numerical conventions. Extend by composition where practical; do not rewrite working components without a concrete need and agreement.
- Keep components (physical/processing models), instruments (measurements/analysis), systems (composition), and core signal/grid representations distinct.
- Make units, power/PSD conventions, FFT signs, normalization, noise accounting and model limitations explicit. Never silently double count ASE or nonlinear noise.
- Validate new physics against independent analytical limits and convergence tests; run regression tests and execute relevant notebooks when possible. Report what was actually run, including failures or limitations. Use $...$ and $$...$$ for notebook Markdown equations.
- Keep changes focused. Develop on the agreed feature branch; do not merge to main or change the student release without approval. Do not discard or overwrite local work.

## Documentation maintenance
- At each completed milestone, update the existing docs/development_context.md on the working branch, preferably in the same commit as the relevant changes. Record actual status, decisions, validation evidence, next action and remaining uncertainties.
- Update the relevant technical documentation in place. Do not create dated copies of the context, repeated status files or redundant snapshots; Git history preserves prior versions. Do not delete historical documents merely for cleanup without agreement.
- Before starting development, verify the current branch and commit, read this file and the live context, and inspect the relevant code/tests. Distinguish planned features from implemented features.
- Keep repository documentation technical and useful to all contributors. Exclude personal information, conversation history, individual workflows and teaching schedules. Clearly distinguish established decisions, proposals and verified validation results.
- Keep these instructions stable; modify them only when development policy changes.
