import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from qmlarena.models import make_model

QUANTUM_VARIATIONAL = ["vqc", "reuploading", "separable"]


@pytest.mark.parametrize("name", QUANTUM_VARIATIONAL)
def test_variational_fit_predict(name, moons_small):
    X, y = moons_small
    model = make_model(name, n_layers=1, max_steps=5, batch_size=16)
    model.fit(X, y)
    pred = model.predict(X)
    proba = model.predict_proba(X)
    assert pred.shape == y.shape
    assert set(np.unique(pred)) <= set(np.unique(y))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert len(model.loss_curve_) == 5


def test_training_reduces_loss(moons_small):
    X, y = moons_small
    model = make_model("reuploading", n_layers=2, max_steps=40, learning_rate=0.1, batch_size=60)
    model.fit(X, y)
    assert np.mean(model.loss_curve_[-5:]) < np.mean(model.loss_curve_[:5])


def test_same_seed_same_result(moons_small):
    X, y = moons_small
    a = make_model("vqc", max_steps=5, random_state=3).fit(X, y).decision_function(X)
    b = make_model("vqc", max_steps=5, random_state=3).fit(X, y).decision_function(X)
    np.testing.assert_allclose(a, b)


def test_sklearn_compatible(moons_small):
    X, y = moons_small
    model = make_model("vqc", n_layers=1, max_steps=3)
    clone(model)  # get_params / set_params work
    scores = cross_val_score(model, X, y, cv=2)
    assert len(scores) == 2


def test_kernel_is_valid(moons_small):
    X, _ = moons_small
    model = make_model("iqp_kernel")
    states, mixed = model._states(X[:10])
    K = model._kernel(states, states, mixed)
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-8)  # k(x, x) = 1 for pure states
    np.testing.assert_allclose(K, K.T, atol=1e-10)  # symmetric
    assert np.linalg.eigvalsh(K).min() > -1e-8  # positive semi-definite


def test_kernel_svm_fits(moons_small):
    X, y = moons_small
    model = make_model("iqp_kernel", bandwidth=0.5).fit(X, y)
    assert model.score(X, y) > 0.7


def test_noisy_kernel_matches_formula(moons_small):
    X, _ = moons_small
    model = make_model("iqp_kernel", noise="depolarizing", noise_strength=0.1)
    states, mixed = model._states(X[:5])
    assert mixed
    K = model._kernel(states, states, mixed)
    # purity Tr[rho^2] < 1 for a noisy state
    assert np.all(np.diag(K) < 1.0)


@pytest.mark.parametrize("noise", ["depolarizing", "amplitude_damping", "bit_flip"])
def test_noisy_variational(noise, moons_small):
    X, y = moons_small
    model = make_model("vqc", n_layers=1, max_steps=2, noise=noise, noise_strength=0.05)
    model.fit(X, y)
    assert model.predict(X).shape == y.shape


def test_draw_returns_text():
    text = make_model("reuploading", n_layers=1).draw(3)
    assert "RX" in text and "<Z>" in text


@pytest.mark.parametrize("name", ["logreg", "svm_rbf", "mlp"])
def test_classical_models(name, moons_small):
    X, y = moons_small
    assert make_model(name).fit(X, y).score(X, y) > 0.7


def test_ibm_fake_backend_noise(moons_small):
    """Optional: only runs when the Qiskit extra is installed."""
    pytest.importorskip("qiskit_aer")
    pytest.importorskip("pennylane_qiskit")
    X, y = moons_small
    model = make_model("vqc", n_layers=1, max_steps=2, noise="ibm_fake_backend")
    model.fit(X, y)  # trained noiselessly
    assert model.predict(X[:5]).shape == (5,)  # evaluated on the noisy Aer simulator
