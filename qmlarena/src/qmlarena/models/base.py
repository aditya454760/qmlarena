"""Base class shared by all variational (trainable-circuit) quantum models.

How a variational quantum classifier works, in four steps:

1. **Encode** the input ``x`` into qubits by using its numbers as rotation
   angles (one qubit per feature).
2. **Process** it with gates whose angles are *trainable weights*
   (like the weights of a neural network). CNOT gates entangle qubits.
3. **Measure** the Pauli-Z expectation value <Z> of every qubit. Each is a
   number between -1 and +1.
4. **Read out**: a weighted sum of those numbers plus a bias gives a score
   (a "logit"); ``sigmoid(score)`` is the probability of class 1.

Training adjusts all weights with gradient descent (Adam) to minimise the
cross-entropy loss, exactly like a classical neural network. PennyLane
computes the gradients through the circuit for us.

Subclasses only implement :meth:`circuit` and :meth:`init_weights`.
Everything follows the scikit-learn API (``fit``, ``predict``,
``predict_proba``, ``score``), so these models drop into any sklearn
tool such as ``GridSearchCV`` or ``cross_val_score``.
"""

from __future__ import annotations

import numpy as onp  # ordinary NumPy
import pennylane as qml
from pennylane import numpy as pnp  # NumPy that PennyLane can differentiate
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from qmlarena.noise import make_noise


def cnot_ring(wires) -> None:
    """Entangle neighbouring qubits: CNOT 0->1, 1->2, ..., last->0."""
    n = len(wires)
    if n == 2:
        qml.CNOT(wires=[wires[0], wires[1]])
    elif n > 2:
        for i in range(n):
            qml.CNOT(wires=[wires[i], wires[(i + 1) % n]])


class VariationalClassifier(BaseEstimator, ClassifierMixin):
    """Binary classifier built from a trainable quantum circuit.

    Parameters
    ----------
    n_layers : int
        How many times the trainable block is repeated (circuit depth).
    learning_rate : float
        Step size of the Adam optimiser.
    max_steps : int
        Number of optimisation steps (each step uses one mini-batch).
    batch_size : int
        Training points per step.
    noise, noise_strength : str or None, float
        Name of a registered noise model (see ``qmlarena.noise``) and its
        strength. ``None`` means a perfect, noiseless simulator.
    random_state : int
        Seed for weight initialisation and mini-batch sampling.
    """

    def __init__(
        self,
        n_layers: int = 2,
        learning_rate: float = 0.05,
        max_steps: int = 100,
        batch_size: int = 32,
        noise: str | None = None,
        noise_strength: float = 0.0,
        random_state: int = 0,
    ):
        self.n_layers = n_layers
        self.learning_rate = learning_rate
        self.max_steps = max_steps
        self.batch_size = batch_size
        self.noise = noise
        self.noise_strength = noise_strength
        self.random_state = random_state

    # ---- things subclasses implement ------------------------------------
    def init_weights(self, n_qubits: int, rng: onp.random.Generator) -> onp.ndarray:
        """Return the initial trainable circuit weights."""
        raise NotImplementedError

    def circuit(self, weights, x, wires, noise) -> None:
        """Apply the gates for input batch ``x`` (shape: batch x features).

        Use ``x[:, i]`` for feature i of every sample at once (PennyLane
        "broadcasts" over the batch). Call ``self._noise_step(noise, wires)``
        after each layer so noise models can insert their errors.
        """
        raise NotImplementedError

    # ---- helpers ----------------------------------------------------------
    @staticmethod
    def _noise_step(noise, wires) -> None:
        if noise is not None:
            noise.apply(wires)

    def _build_qnode(self, n_qubits: int, noise):
        wires = list(range(n_qubits))
        dev = noise.device(n_qubits) if noise is not None else qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev)
        def qnode(weights, x):
            self.circuit(weights, x, wires, noise)
            return [qml.expval(qml.PauliZ(w)) for w in wires]

        return noise.wrap_qnode(qnode) if noise is not None else qnode

    def _logits(self, qnode, weights, readout_w, readout_b, X):
        # qnode returns a list with one array of shape (batch,) per qubit
        z = pnp.stack(qnode(weights, X), axis=1)  # (batch, n_qubits)
        return z @ readout_w + readout_b

    # ---- scikit-learn API ---------------------------------------------------
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = onp.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Only binary classification is supported")
        y01 = (y == self.classes_[1]).astype(float)

        self.n_qubits_ = X.shape[1]
        rng = onp.random.default_rng(self.random_state)
        noise = make_noise(self.noise, self.noise_strength)
        self.noise_model_ = noise
        # Noise models that cannot be trained through (shot-based hardware
        # simulators) are only used at prediction time.
        train_noise = noise if (noise is not None and noise.trainable) else None
        qnode = self._build_qnode(self.n_qubits_, train_noise)

        weights = pnp.array(self.init_weights(self.n_qubits_, rng), requires_grad=True)
        readout_w = pnp.array(rng.normal(scale=0.1, size=self.n_qubits_), requires_grad=True)
        readout_b = pnp.array(0.0, requires_grad=True)

        def loss(w, rw, rb, xb, yb):
            logits = self._logits(qnode, w, rw, rb, xb)
            # binary cross-entropy written in a numerically stable way
            return pnp.mean(pnp.logaddexp(0.0, logits) - yb * logits)

        opt = qml.AdamOptimizer(self.learning_rate)
        self.loss_curve_ = []
        for _ in range(self.max_steps):
            idx = rng.choice(len(X), size=min(self.batch_size, len(X)), replace=False)
            xb = pnp.array(X[idx], requires_grad=False)
            yb = pnp.array(y01[idx], requires_grad=False)
            (weights, readout_w, readout_b), cost = opt.step_and_cost(
                lambda w, rw, rb: loss(w, rw, rb, xb, yb), weights, readout_w, readout_b
            )
            self.loss_curve_.append(float(cost))

        self.weights_ = onp.array(weights)
        self.readout_w_ = onp.array(readout_w)
        self.readout_b_ = float(readout_b)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "weights_")
        X = check_array(X)
        qnode = self._build_qnode(self.n_qubits_, self.noise_model_)
        logits = self._logits(qnode, self.weights_, self.readout_w_, self.readout_b_, X)
        return onp.asarray(logits, dtype=float)

    def predict_proba(self, X):
        p1 = 1.0 / (1.0 + onp.exp(-self.decision_function(X)))
        return onp.stack([1 - p1, p1], axis=1)

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def draw(self, n_features: int | None = None) -> str:
        """Return a text drawing of the circuit (great for learning!)."""
        n = n_features or getattr(self, "n_qubits_", 2)
        rng = onp.random.default_rng(0)
        w = getattr(self, "weights_", None)
        w = self.init_weights(n, rng) if w is None else w
        qnode = self._build_qnode(n, None)
        return qml.draw(qnode, decimals=2, show_matrices=False)(w, onp.zeros((1, n)))
