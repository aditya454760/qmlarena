# Configuration

A benchmark is one YAML file. All keys:

```yaml
name: my_study            # free text
output_dir: results/my    # results.csv, report.md and figures go here
seeds: [0, 1, 2, 3, 4]    # one full repetition per seed
test_size: 0.3            # fraction held out for the final score
cv_folds: 3               # k for k-fold cross-validation during tuning
n_jobs: 1                 # parallel CV jobs (-1 = all cores)

datasets:
  - name: hidden_manifold # registered dataset name (see `qmlarena list`)
    n_samples: 200
    n_features: [2, 4, 6] # a list runs every value (one qubit per feature)
    manifold_dim: 2       # any other key is passed to the dataset function

models:
  - logreg                # just a name: default grid, default parameters
  - name: reuploading
    grid:                 # hyper-parameters to search (replaces the default grid)
      n_layers: [1, 2, 3]
      learning_rate: [0.01, 0.05]
    params:               # fixed hyper-parameters
      max_steps: 100
      batch_size: 32

noise:                    # optional; default is noiseless only
  - {name: none}
  - {name: depolarizing, strength: [0.01, 0.05, 0.1]}
  - {name: ibm_fake_backend, backend: FakeManilaV2, shots: 1024}
```

Noise settings apply to quantum models only; classical models run once per dataset and seed.

Command-line overrides:

```bash
qmlarena run my.yaml --seeds 0 1 --output-dir results/try
qmlarena run my.yaml --plugin my_package.my_models   # import a module that registers models
qmlarena report results/my/results.csv              # rebuild the report from a CSV
```

## Output

`results.csv` has one row per run with columns `dataset, n_features, seed, model, family, noise,
test_accuracy, balanced_accuracy, f1, cv_accuracy, fit_seconds, best_params`.
`report.md` contains the mean ± std table, the best-quantum-vs-best-classical table and figures.
