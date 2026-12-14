# API reference

| Function / class | What it does |
|---|---|
| `run_experiment(config, save=True)` | Run a config (path, dict-built `ExperimentConfig`), return a `DataFrame` |
| `make_report(results, out_dir)` | Write `report.md`, `accuracy.png`, `noise.png` |
| `summary_table(df)` | Mean / std / count per dataset, model and noise |
| `quantum_vs_classical(df)` | Best quantum vs best classical per dataset and the gap |
| `ExperimentConfig.from_yaml(path)` / `.from_dict(d)` | Build and validate a config |
| `evaluate_model(spec, noise, X_train, y_train, X_test, y_test, seed)` | Tune and score one model |
| `make_model(name, **params)` | Create a registered model |
| `load_dataset(name, n_samples, n_features, seed)` | Generate a registered dataset |
| `make_noise(name, strength)` | Create a registered noise model |
| `VariationalClassifier` | Base class for trainable-circuit models |
| `NoiseModel` | Base class for noise models |
| `register_model`, `register_dataset`, `register_noise` | Decorators to add plugins |
| `MODELS`, `DATASETS`, `NOISE` | The registries (`.names()`, `.get(name)`, `.entry(name).meta`) |

All models follow the scikit-learn estimator API, so `GridSearchCV`, `cross_val_score` and
`Pipeline` work with them directly.

### `VariationalClassifier` parameters

`n_layers=2, learning_rate=0.05, max_steps=100, batch_size=32, noise=None, noise_strength=0.0,
random_state=0`. After `fit`: `weights_`, `readout_w_`, `readout_b_`, `loss_curve_`.
Methods: `fit`, `predict`, `predict_proba`, `decision_function`, `score`, `draw`.

### `IQPKernelSVM` parameters

`C=1.0, bandwidth=1.0, reps=2, noise=None, noise_strength=0.0, random_state=0`.
