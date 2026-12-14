"""Quantum kernel support vector machine.

Instead of training a circuit, a *quantum kernel* uses the circuit only to
measure how similar two data points are:

    k(x, x') = |<psi(x) | psi(x')>|^2

where |psi(x)> is the quantum state produced by an encoding circuit. A
classical support vector machine (SVM) then uses this similarity matrix.

Speed trick: instead of running one circuit per *pair* of points (n^2
circuits), we simulate each state once and take all overlaps with one
matrix product. With noise the states become density matrices rho(x) and
the same formula reads k = Tr[rho(x) rho(x')].
"""

from __future__ import annotations

import numpy as onp
import pennylane as qml
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from qmlarena.noise import make_noise
from qmlarena.registry import register_model


def iqp_encoding(x, wires, reps: int = 2, noise=None) -> None:
    """IQP-style feature map (Havlíček et al., 2019).

    Hadamards, then single-qubit Z rotations by x_i and two-qubit ZZ
    rotations by x_i * x_j for neighbouring qubits, repeated ``reps`` times.
    Products x_i * x_j are what make this hard to simulate classically
    for many qubits.
    """
    n = len(wires)
    for _ in range(reps):
        for i in wires:
            qml.Hadamard(wires=i)
            qml.RZ(x[:, i], wires=i)
        for i in range(n - 1):
            qml.IsingZZ(x[:, i] * x[:, i + 1], wires=[wires[i], wires[i + 1]])
        if noise is not None:
            noise.apply(wires)


@register_model("iqp_kernel", family="quantum",
                default_grid={"C": [0.1, 1.0, 10.0], "bandwidth": [0.1, 0.5, 1.0]},
                description="SVM with an IQP-embedding quantum kernel")
class IQPKernelSVM(BaseEstimator, ClassifierMixin):
    """SVM whose kernel is computed by a quantum circuit.

    Parameters
    ----------
    C : float
        SVM regularisation (smaller = smoother decision boundary).
    bandwidth : float
        Inputs are multiplied by this before encoding. Small values make
        the kernel smoother and usually generalise much better
        (Shaydulin & Wild, 2022).
    reps : int
        How often the IQP block is repeated.
    """

    def __init__(self, C: float = 1.0, bandwidth: float = 1.0, reps: int = 2,
                 noise: str | None = None, noise_strength: float = 0.0, random_state: int = 0):
        self.C = C
        self.bandwidth = bandwidth
        self.reps = reps
        self.noise = noise
        self.noise_strength = noise_strength
        self.random_state = random_state

    def _states(self, X):
        """Simulate the encoding circuit for every row of X at once."""
        n = X.shape[1]
        wires = list(range(n))
        noise = make_noise(self.noise, self.noise_strength)
        if noise is not None and not noise.trainable:
            raise NotImplementedError("iqp_kernel does not support shot-based noise models")
        dev = noise.device(n) if noise is not None else qml.device("default.qubit", wires=n)

        @qml.qnode(dev)
        def encode(x):
            iqp_encoding(x, wires, self.reps, noise)
            return qml.density_matrix(wires) if noise is not None else qml.state()

        return onp.asarray(encode(self.bandwidth * X)), noise is not None

    def _kernel(self, A_states, B_states, mixed: bool):
        if mixed:  # Tr[rho_a rho_b] for every pair
            return onp.real(onp.einsum("aij,bji->ab", A_states, B_states))
        return onp.abs(A_states.conj() @ B_states.T) ** 2  # |<a|b>|^2

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = onp.unique(y)
        self.train_states_, self.mixed_ = self._states(X)
        K = self._kernel(self.train_states_, self.train_states_, self.mixed_)
        self.svc_ = SVC(C=self.C, kernel="precomputed", random_state=self.random_state).fit(K, y)
        return self

    def _test_kernel(self, X):
        check_is_fitted(self, "svc_")
        states, mixed = self._states(check_array(X))
        return self._kernel(states, self.train_states_, mixed)

    def decision_function(self, X):
        return self.svc_.decision_function(self._test_kernel(X))

    def predict(self, X):
        return self.svc_.predict(self._test_kernel(X))
