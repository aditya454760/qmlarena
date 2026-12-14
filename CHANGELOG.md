# Changelog

## 0.1.0 (2026-12)

First release.

- Plugin registries for models, datasets and noise models.
- Quantum models: `vqc`, `reuploading`, `separable` (no-entanglement control), `iqp_kernel`.
- Classical baselines: `logreg`, `svm_rbf`, `mlp`.
- Datasets: `moons`, `linearly_separable`, `hidden_manifold`, `breast_cancer`.
- Noise: `depolarizing`, `amplitude_damping`, `bit_flip` (density-matrix simulation) and
  `ibm_fake_backend` (Qiskit Aer with real IBM device noise, test time only).
- YAML-driven runner with per-model cross-validated tuning, CSV results, Markdown report and plots.
- `qmlarena` command line tool, tests, CI, docs and example notebooks.
