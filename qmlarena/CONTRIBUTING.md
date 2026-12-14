# Contributing

Thanks for your interest! Contributions of new models, datasets and noise models are very welcome.

## Development setup

```bash
git clone https://github.com/aditya454760/qmlarena.git
cd qmlarena
pip install -e ".[dev,qiskit]"
pytest            # run the tests
ruff check .      # lint
```

## Adding a model, dataset or noise model

Everything is a plugin; see [docs/extending.md](docs/extending.md). In short:

1. Write the class or function and decorate it with `@register_model`, `@register_dataset` or `@register_noise`.
2. Give it a small `default_grid` of hyper-parameters (models only).
3. Add a test in `tests/` (a tiny fit/predict run is enough).
4. Open a pull request describing what the addition is and a reference if it comes from a paper.

## Ground rules for fair benchmarks

- Never use the test set for any decision (tuning, early stopping, feature selection).
- Give classical baselines the same tuning budget as quantum models.
- Report mean and standard deviation over several seeds.
