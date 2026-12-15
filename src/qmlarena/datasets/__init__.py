"""Built-in datasets. Importing this package registers them.

Every dataset is a plain function::

    f(n_samples: int, n_features: int, seed: int, **kwargs) -> (X, y)

with ``X`` of shape (n_samples, n_features) and ``y`` holding labels 0 / 1.
Scaling and the train/test split are done later by the runner, so datasets
only need to produce raw numbers.
"""

from qmlarena.datasets import qkd, real, synthetic  # noqa: F401  (registers them)
from qmlarena.registry import DATASETS


def load_dataset(name: str, n_samples: int = 200, n_features: int = 2, seed: int = 0, **kwargs):
    """Look up a dataset by name and generate it."""
    return DATASETS.get(name)(n_samples=n_samples, n_features=n_features, seed=seed, **kwargs)


__all__ = ["load_dataset"]
