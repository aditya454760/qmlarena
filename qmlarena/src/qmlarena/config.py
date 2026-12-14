"""Experiment configuration: one YAML file describes a whole benchmark.

Example (see ``configs/`` for more)::

    name: quick
    seeds: [0, 1, 2]
    datasets:
      - name: moons
        n_samples: 200
        n_features: [2]
    models:
      - logreg
      - name: vqc
        grid: {n_layers: [1, 2]}
        params: {max_steps: 60}
    noise:
      - {name: none}
      - {name: depolarizing, strength: [0.01, 0.05]}

Lists such as ``n_features: [2, 4]`` or ``strength: [0.01, 0.05]`` are
expanded so every combination is run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _as_list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


@dataclass
class DatasetSpec:
    name: str
    n_samples: int = 200
    n_features: List[int] = field(default_factory=lambda: [2])
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelSpec:
    name: str
    grid: Optional[Dict[str, list]] = None  # None -> use the model's default grid
    params: Dict[str, Any] = field(default_factory=dict)  # fixed hyper-parameters


@dataclass
class NoiseSpec:
    name: Optional[str] = None  # None -> noiseless
    strength: float = 0.0
    kwargs: Dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "none" if self.name is None else f"{self.name}({self.strength:g})"


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    test_size: float = 0.3
    cv_folds: int = 3
    n_jobs: int = 1
    output_dir: str = "results"
    datasets: List[DatasetSpec] = field(default_factory=list)
    models: List[ModelSpec] = field(default_factory=list)
    noise: List[NoiseSpec] = field(default_factory=lambda: [NoiseSpec()])

    # ---- construction ---------------------------------------------------------
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        d = dict(d)
        datasets = []
        for item in d.pop("datasets", []):
            item = {"name": item} if isinstance(item, str) else dict(item)
            name = item.pop("name")
            n_samples = item.pop("n_samples", 200)
            n_features = [int(n) for n in _as_list(item.pop("n_features", 2))]
            datasets.append(DatasetSpec(name, n_samples, n_features, item))

        models = []
        for item in d.pop("models", []):
            item = {"name": item} if isinstance(item, str) else dict(item)
            models.append(ModelSpec(item["name"], item.get("grid"), item.get("params", {}) or {}))

        noise = []
        for item in d.pop("noise", None) or [{"name": None}]:
            item = {"name": item} if isinstance(item, str) or item is None else dict(item)
            name = item.pop("name", None)
            name = None if name in (None, "none", "noiseless") else name
            strengths = _as_list(item.pop("strength", 0.0))
            for s in strengths:
                noise.append(NoiseSpec(name, float(s), dict(item)))

        cfg = cls(datasets=datasets, models=models, noise=noise, **d)
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    # ---- checks -----------------------------------------------------------------
    def validate(self) -> None:
        """Fail early, with a clear message, on typos in the config."""
        # Imported here so that registering plugins happens first.
        from qmlarena import datasets as _d  # noqa: F401
        from qmlarena.registry import DATASETS, MODELS, NOISE

        if not self.datasets:
            raise ValueError("config needs at least one dataset")
        if not self.models:
            raise ValueError("config needs at least one model")
        for ds in self.datasets:
            DATASETS.entry(ds.name)
        for m in self.models:
            MODELS.entry(m.name)
        for n in self.noise:
            if n.name is not None:
                NOISE.entry(n.name)
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be between 0 and 1")


def load_config(path: str | Path) -> ExperimentConfig:
    return ExperimentConfig.from_yaml(path)
