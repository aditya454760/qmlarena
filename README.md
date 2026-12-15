# qmlarena

[![CI](https://github.com/aditya454760/qmlarena/actions/workflows/ci.yml/badge.svg)](https://github.com/aditya454760/qmlarena/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![PennyLane](https://img.shields.io/badge/built%20with-PennyLane-6f42c1)

**Fair, reproducible benchmarks of quantum vs classical classifiers.**

Plug in your own quantum model, dataset or noise setting, describe the experiment in one YAML
file, and run one command. qmlarena tunes every model (quantum *and* classical) with the same
cross-validation budget, scores them on held-out data over several seeds, and writes a results
table, a Markdown report and plots.

```bash
qmlarena run configs/flagship.yaml
```

It is built around the lessons of Bowles, Ahmed & Schuld,
[*Better than classical? The subtle art of benchmarking quantum machine learning models*](https://arxiv.org/abs/2403.07059) (2024):
tune the baselines, never touch the test set, use several seeds, and include controls.

## Features

- **Plugin registries** for models, datasets and noise models: one decorator adds yours.
- **4 quantum models** in PennyLane: a variational classifier, a data re-uploading classifier,
  a *no-entanglement control*, and an IQP quantum-kernel SVM.
- **3 tuned classical baselines** from scikit-learn: logistic regression, RBF SVM, MLP.
- **5 datasets**: two moons, linearly separable, hidden manifold (after Bowles et al.), breast cancer,
  and **QKD attack detection** (monitoring windows of an entanglement-based quantum key distribution link).
- **Noise**: depolarizing, amplitude damping and bit-flip channels (density-matrix simulation),
  plus **real IBM device noise** through Qiskit Aer.
- **scikit-learn compatible**: every model works with `GridSearchCV`, `cross_val_score`, `Pipeline`.
- **Config-driven** runs, CSV results, auto-generated report and figures, a CLI, tests and CI.

## Install

```bash
git clone https://github.com/aditya454760/qmlarena.git
cd qmlarena
pip install -e .              # core
pip install -e ".[qiskit]"    # + Qiskit Aer for IBM-device noise
```

**Anaconda users:** `conda env create -f environment.yml && conda activate qmlarena`, then
`python -m ipykernel install --user --name qmlarena` to use it in Jupyter.
See [docs/installation.md](docs/installation.md).

## Quick start

```bash
qmlarena list                      # models, datasets and noise models available
qmlarena run configs/quick.yaml    # ~10 s smoke test -> results/quick/report.md
```

From Python:

```python
import qmlarena as qa

model = qa.make_model("reuploading", n_layers=3)
print(model.draw(n_features=2))          # see the circuit

df = qa.run_experiment("configs/quick.yaml")
qa.quantum_vs_classical(df)              # best quantum vs best classical per dataset
```

### Add your own quantum model

```python
import pennylane as qml
import qmlarena as qa

@qa.register_model("hea", family="quantum", default_grid={"n_layers": [1, 2, 3]})
class HardwareEfficient(qa.VariationalClassifier):
    def init_weights(self, n_qubits, rng):
        return rng.uniform(0, 6.28, size=(self.n_layers, n_qubits))

    def circuit(self, weights, x, wires, noise):
        for i in wires:
            qml.RY(x[:, i], wires=i)               # encode feature i
        for layer in range(self.n_layers):
            for i in wires:
                qml.RY(weights[layer, i], wires=i)  # trainable rotation
            for i in wires[:-1]:
                qml.CZ(wires=[i, i + 1])            # entangle neighbours
            self._noise_step(noise, wires)
```

Training, prediction, noise support and the scikit-learn API come from the base class. Then use
`hea` in any config. See [docs/extending.md](docs/extending.md) for datasets and noise models.

## How it works

```mermaid
flowchart LR
    C[YAML config] --> R[runner]
    subgraph registries
      D[datasets]
      M[models]
      N[noise]
    end
    D --> R
    M --> R
    N --> R
    R -->|for each dataset, d, seed| S[split + scale on train only]
    S --> T[grid search with k-fold CV on train]
    T --> E[score once on held-out test]
    E --> O[(results.csv)]
    O --> P[report.md + figures]
```

## Flagship study: are these quantum classifiers better than classical ones?

`configs/flagship.yaml`: 4 datasets, 7 models, 5 seeds, 200 samples each, 70/30 split, 3-fold CV
tuning for every model. All 140 runs take about 8 minutes on a 4-core laptop.

**Test accuracy, mean ± std over 5 seeds** (full report: [results/flagship/report.md](results/flagship/report.md))

| family | model | breast_cancer (d=4) | hidden_manifold (d=4) | linearly_separable (d=4) | moons (d=2) |
|---|---|---|---|---|---|
| classical | logreg | 0.943 ± 0.025 | 0.980 ± 0.014 | 1.000 ± 0.000 | 0.877 ± 0.015 |
| classical | mlp | **0.950 ± 0.035** | **0.987 ± 0.007** | **1.000 ± 0.000** | 0.983 ± 0.017 |
| classical | svm_rbf | 0.933 ± 0.031 | 0.970 ± 0.018 | 1.000 ± 0.000 | 0.980 ± 0.022 |
| quantum | iqp_kernel | 0.913 ± 0.041 | 0.970 ± 0.022 | **1.000 ± 0.000** | 0.863 ± 0.018 |
| quantum | reuploading | 0.897 ± 0.065 | 0.950 ± 0.076 | 0.987 ± 0.014 | **0.987 ± 0.014** |
| quantum | separable | 0.897 ± 0.022 | 0.967 ± 0.017 | 0.987 ± 0.007 | 0.947 ± 0.036 |
| quantum | vqc | 0.920 ± 0.034 | 0.983 ± 0.020 | 0.977 ± 0.022 | 0.880 ± 0.025 |

![Flagship accuracy](results/flagship/accuracy.png)

**What we found**

1. **No quantum model beat the best tuned classical model by more than the seed-to-seed spread.**
   The gap (best quantum minus best classical) is −0.030 on breast cancer, −0.003 on hidden
   manifold, 0.000 on linearly separable and +0.003 on moons, each within one standard deviation.
2. **Entanglement was not what made the models work.** The `separable` control (re-uploading
   with every CNOT removed, so it is classically simulable) is within one standard deviation of
   the entangled `reuploading` model on three of four datasets, and its accuracy is more stable.
3. **Quantum models cost far more.** Tuning and fitting a variational model took 4.5–7 s per run in
   simulation versus 0.06–0.6 s for the classical baselines.
4. **Data re-uploading matters.** On moons, encoding the data once (`vqc`, 0.880) is barely better
   than a linear model (0.877), while re-encoding it in every layer reaches 0.987.

These results match the conclusions of Bowles et al. (2024) at small scale. They are *not* a claim
about large qubit counts or other data: use the library to test your own setting.

### Noise study

`configs/noise.yaml`: moons, 3 seeds, noise inserted on every qubit after every layer
(full report: [results/noise/report.md](results/noise/report.md)).

| model | noiseless | depolarizing 0.05 | depolarizing 0.2 | amp. damping 0.05 | amp. damping 0.2 |
|---|---|---|---|---|---|
| reuploading | 0.978 | 0.963 | 0.933 | 0.948 | 0.919 |
| separable | 0.970 | 0.970 | 0.970 | 0.970 | 0.889 |
| iqp_kernel | 0.874 | 0.881 | 0.867 | 0.874 | 0.859 |

![Noise curves](results/noise/noise.png)

The entangled model degrades steadily. The separable model ignores depolarizing noise entirely:
on an unentangled qubit, depolarizing only shrinks `<Z>` by a constant factor, which the trainable
readout weights undo. `examples/03_noise_and_qiskit.ipynb` also evaluates a trained model on
Qiskit Aer with the noise of the IBM *FakeManilaV2* device.

### Application: detecting eavesdroppers on a QKD link

`configs/qkd.yaml`: can quantum classifiers spot an attack on a quantum key distribution link?
Each sample is one monitoring window of an entanglement-based (BBM92) link: QBER, Bell-CHSH
value S, and the width and centroid of photon arrival times. Benign windows drift; attacked
windows carry a mostly weak intercept-resend, time-shift or detector-blinding attack. The
generator (`qkd_attack`, in `src/qmlarena/datasets/qkd.py`) is a small textbook model of this task,
not a full link simulator. 2 feature sets × 7 models × 5 seeds = 70 runs, about 4 minutes
(full report: [results/qkd/report.md](results/qkd/report.md)).

| family | model | d=2 (QBER, S) | d=4 (+ arrival-time width, centroid) |
|---|---|---|---|
| classical | logreg | 0.743 ± 0.042 | 0.773 ± 0.053 |
| classical | mlp | 0.753 ± 0.027 | 0.833 ± 0.039 |
| classical | svm_rbf | **0.757 ± 0.030** | 0.840 ± 0.030 |
| quantum | iqp_kernel | 0.737 ± 0.027 | **0.850 ± 0.020** |
| quantum | reuploading | 0.737 ± 0.030 | 0.830 ± 0.045 |
| quantum | separable | 0.730 ± 0.022 | 0.833 ± 0.031 |
| quantum | vqc | 0.737 ± 0.032 | 0.817 ± 0.033 |

**What we found**

1. **Timing features matter more than the model.** Adding the arrival-time width and centroid
   lifts every non-linear model by about 8–11 points, because time-shift attacks barely move the
   QBER or S but do change the timing statistics. Logistic regression gains less (+3 points): the
   timing signature is not linear.
2. **Quantum and classical tie.** The best quantum model (IQP kernel, 0.850) and the best classical
   model (RBF-SVM, 0.840) differ by 0.010, well inside the seed-to-seed spread of 60 test windows.
   On QBER and S alone, every classical non-linear model is slightly ahead.
3. **Again, entanglement is not the ingredient.** The `separable` control matches the entangled
   `reuploading` model (0.833 vs 0.830).

Reproduce everything with:

```bash
qmlarena run configs/flagship.yaml
qmlarena run configs/noise.yaml
qmlarena run configs/qkd.yaml
```

## Examples

| Notebook | What it shows |
|---|---|
| [01_quickstart](examples/01_quickstart.ipynb) | Data, a quantum classifier and its circuit, a baseline, a full benchmark |
| [02_custom_model](examples/02_custom_model.ipynb) | Registering your own circuit and dataset and benchmarking them |
| [03_noise_and_qiskit](examples/03_noise_and_qiskit.ipynb) | Noise sweeps and IBM device noise via Qiskit Aer |

## Project layout

```
src/qmlarena/
  registry.py      plugin registries (MODELS, DATASETS, NOISE)
  config.py        YAML config -> validated ExperimentConfig
  runner.py        split, scale, tune, score, save
  report.py        tables, Markdown report, figures
  noise.py         noise models (PennyLane channels, Qiskit Aer)
  cli.py           `qmlarena` command
  models/          base class, quantum models, quantum kernel, classical baselines
  datasets/        synthetic, real and QKD attack-detection datasets
configs/           quick, flagship, noise and QKD studies
examples/          Jupyter notebooks
docs/              documentation (mkdocs)
tests/             pytest suite
results/           flagship, noise and QKD results
```

## Documentation

[Installation](docs/installation.md) · [Concepts](docs/concepts.md) (models, gates, fairness) ·
[Configuration](docs/configuration.md) · [Extending](docs/extending.md) · [API](docs/api.md)

## Contributing

New models, datasets and noise models are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If you use qmlarena, please cite it (see [CITATION.cff](CITATION.cff)) and the paper that inspired it:

> J. Bowles, S. Ahmed, M. Schuld. *Better than classical? The subtle art of benchmarking quantum
> machine learning models.* arXiv:2403.07059 (2024).

## License

MIT, see [LICENSE](LICENSE).
