import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from qmlarena.datasets import load_dataset


@pytest.fixture
def moons_small():
    X, y = load_dataset("moons", n_samples=60, n_features=2, seed=0)
    return StandardScaler().fit_transform(X), y


@pytest.fixture
def rng():
    return np.random.default_rng(0)
