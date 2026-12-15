import numpy as np
import pytest

from qmlarena.datasets import load_dataset

NAMES = ["moons", "linearly_separable", "hidden_manifold", "breast_cancer", "qkd_attack"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("d", [2, 4])
def test_shapes_and_labels(name, d):
    X, y = load_dataset(name, n_samples=80, n_features=d, seed=1)
    assert X.shape == (80, d)
    assert y.shape == (80,)
    assert set(np.unique(y)) == {0, 1}


@pytest.mark.parametrize("name", NAMES)
def test_reproducible(name):
    X1, y1 = load_dataset(name, n_samples=50, n_features=3, seed=7)
    X2, y2 = load_dataset(name, n_samples=50, n_features=3, seed=7)
    np.testing.assert_allclose(X1, X2)
    np.testing.assert_array_equal(y1, y2)


def test_linearly_separable_is_separable():
    from sklearn.svm import LinearSVC

    X, y = load_dataset("linearly_separable", n_samples=200, n_features=4, seed=0)
    assert LinearSVC(C=100, max_iter=20000).fit(X, y).score(X, y) == 1.0


def test_qkd_attack_physics():
    """Benign windows violate the Bell bound; intercept-resend raises QBER and lowers S."""
    from qmlarena.datasets.qkd import QKD_FEATURES

    X, y = load_dataset("qkd_attack", n_samples=600, n_features=6, seed=0, attacks=("intercept_resend",))
    qber, s = QKD_FEATURES.index("qber"), QKD_FEATURES.index("chsh_s")
    assert X[y == 0, s].mean() > 2.5  # close to 2*sqrt(2)*V
    assert X[y == 1, qber].mean() > X[y == 0, qber].mean()
    assert X[y == 1, s].mean() < X[y == 0, s].mean()


def test_qkd_attack_rejects_bad_args():
    with pytest.raises(ValueError):
        load_dataset("qkd_attack", n_samples=20, n_features=7)
    with pytest.raises(ValueError):
        load_dataset("qkd_attack", n_samples=20, n_features=2, attacks=("photon_number_splitting",))
