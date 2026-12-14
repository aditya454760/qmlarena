"""The experiment runner: turns a config into a table of results.

For every (dataset, number of features, seed, noise setting, model):

1. generate the data and split it into train / test (stratified);
2. standardise features using statistics of the *training* set only;
3. tune hyper-parameters with cross-validation on the training set only
   (every model, quantum or classical, gets its own grid);
4. refit the best setting on the full training set and score it on the
   untouched test set.

Keeping the test set out of every decision is what makes the comparison
fair; it is the main lesson of Bowles et al. (2024).
"""

from __future__ import annotations

import itertools
import json
import time
import warnings
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from qmlarena.config import ExperimentConfig, ModelSpec, NoiseSpec
from qmlarena.datasets import load_dataset
from qmlarena.models import make_model
from qmlarena.registry import MODELS

RESULT_COLUMNS = [
    "dataset", "n_features", "seed", "model", "family", "noise",
    "test_accuracy", "balanced_accuracy", "f1", "cv_accuracy",
    "fit_seconds", "best_params",
]


def _supports(estimator, param: str) -> bool:
    return param in estimator.get_params()


def evaluate_model(spec: ModelSpec, noise: NoiseSpec, X_train, y_train, X_test, y_test,
                   seed: int, cv_folds: int = 3, n_jobs: int = 1) -> dict:
    """Tune one model on the training data and score it on the test data."""
    entry = MODELS.entry(spec.name)
    params = dict(spec.params)
    estimator = make_model(spec.name, **params)
    if _supports(estimator, "random_state"):
        estimator.set_params(random_state=seed)
    if noise.name is not None:
        estimator.set_params(noise=noise.name, noise_strength=noise.strength)

    grid = spec.grid if spec.grid is not None else entry.meta.get("default_grid", {})
    grid = {k: list(v) for k, v in (grid or {}).items()}

    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        if grid:
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
            search = GridSearchCV(estimator, grid, cv=cv, scoring="accuracy", n_jobs=n_jobs, refit=True)
            search.fit(X_train, y_train)
            best, best_params, cv_acc = search.best_estimator_, search.best_params_, search.best_score_
        else:
            best, best_params, cv_acc = estimator.fit(X_train, y_train), {}, float("nan")
    fit_seconds = time.perf_counter() - start

    y_pred = best.predict(X_test)
    return {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "cv_accuracy": cv_acc,
        "fit_seconds": fit_seconds,
        "best_params": json.dumps(best_params, default=str),
    }


def run_experiment(config: ExperimentConfig | str | Path, save: bool = True,
                   progress: Optional[Callable[[str], None]] = print) -> pd.DataFrame:
    """Run every combination in ``config`` and return one row per run.

    If ``save`` is True, results are written to
    ``<output_dir>/results.csv`` after every run, so a crash or Ctrl-C
    never loses finished work.
    """
    if not isinstance(config, ExperimentConfig):
        config = ExperimentConfig.from_yaml(config)
    log = progress or (lambda _msg: None)
    out_dir = Path(config.output_dir)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    jobs = [(ds, d, seed) for ds in config.datasets for d in ds.n_features for seed in config.seeds]
    done = 0
    for ds, n_features, seed in jobs:
        X, y = load_dataset(ds.name, ds.n_samples, n_features, seed, **ds.kwargs)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.test_size, stratify=y, random_state=seed)
        scaler = StandardScaler().fit(X_train)  # fit on train only!
        X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

        for spec, noise in itertools.product(config.models, config.noise):
            family = MODELS.entry(spec.name).meta.get("family", "quantum")
            # Noise only makes sense for quantum models; classical models run once.
            if noise.name is not None and family != "quantum":
                continue
            result = evaluate_model(spec, noise, X_train, y_train, X_test, y_test,
                                    seed, config.cv_folds, config.n_jobs)
            row = {"dataset": ds.name, "n_features": n_features, "seed": seed,
                   "model": spec.name, "family": family, "noise": noise.label, **result}
            rows.append(row)
            done += 1
            log(f"[{done}] {ds.name} d={n_features} seed={seed} {spec.name:<12} "
                f"noise={noise.label:<22} test_acc={row['test_accuracy']:.3f} "
                f"({row['fit_seconds']:.1f}s)")
            if save:
                pd.DataFrame(rows, columns=RESULT_COLUMNS).to_csv(out_dir / "results.csv", index=False)
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)
