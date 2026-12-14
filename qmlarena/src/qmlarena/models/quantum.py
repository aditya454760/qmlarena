"""The built-in quantum models.

Gate cheat-sheet for beginners:

* ``RX(a)``, ``RY(a)``, ``RZ(a)``: rotate one qubit by angle ``a`` about the
  X, Y or Z axis of the Bloch sphere. Feeding data in as angles is called
  *angle encoding*.
* ``Hadamard``: puts a qubit into an equal superposition of |0> and |1>.
* ``CNOT``: flips the target qubit if the control qubit is |1>. This is
  what creates *entanglement* between qubits.
* ``IsingZZ(a)``: a two-qubit rotation exp(-i a/2 Z⊗Z) that couples qubits.
"""

from __future__ import annotations

import numpy as onp
import pennylane as qml

from qmlarena.models.base import VariationalClassifier, cnot_ring
from qmlarena.registry import register_model

# Hyper-parameter grids searched by default (kept small on purpose so a
# laptop can run the benchmark). Override them in the YAML config.
VARIATIONAL_GRID = {"n_layers": [1, 3], "learning_rate": [0.01, 0.05]}


@register_model("vqc", family="quantum", default_grid=VARIATIONAL_GRID,
                description="Encode once, then trainable rotations + CNOT ring")
class VQC(VariationalClassifier):
    """The textbook variational quantum classifier.

    ``RY(x_i)`` on each qubit encodes the data once at the start, then
    ``n_layers`` blocks of trainable ``RY``/``RZ`` rotations and a CNOT
    ring process it.
    """

    def init_weights(self, n_qubits, rng):
        # weights[layer, qubit, 0 or 1] -> angles of RY and RZ
        return rng.uniform(0, 2 * onp.pi, size=(self.n_layers, n_qubits, 2))

    def circuit(self, weights, x, wires, noise):
        for i in wires:
            qml.RY(x[:, i], wires=i)  # angle encoding
        for layer in range(self.n_layers):
            for i in wires:
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)
            cnot_ring(wires)
            self._noise_step(noise, wires)


@register_model("reuploading", family="quantum", default_grid=VARIATIONAL_GRID,
                description="Data is re-encoded before every trainable layer")
class DataReuploading(VariationalClassifier):
    """Data re-uploading classifier (Pérez-Salinas et al., 2020).

    Encoding the data *again* in every layer lets the circuit build more
    complicated functions of x (higher frequencies), a bit like adding
    hidden layers to a neural network.
    """

    #: set to False in the subclass below to remove all entanglement
    entangle: bool = True

    def init_weights(self, n_qubits, rng):
        # per layer and qubit: a scale for the input + 3 rotation angles
        w = rng.uniform(0, 2 * onp.pi, size=(self.n_layers, n_qubits, 4))
        w[..., 0] = 1.0  # start input scaling at 1
        return w

    def circuit(self, weights, x, wires, noise):
        for layer in range(self.n_layers):
            for i in wires:
                qml.RX(weights[layer, i, 0] * x[:, i], wires=i)  # (re-)upload data
                qml.Rot(weights[layer, i, 1], weights[layer, i, 2], weights[layer, i, 3], wires=i)
            if self.entangle:
                cnot_ring(wires)
            self._noise_step(noise, wires)


@register_model("separable", family="quantum", default_grid=VARIATIONAL_GRID,
                description="Control: re-uploading model with every CNOT removed")
class SeparableReuploading(DataReuploading):
    """The re-uploading model with *no entanglement at all*.

    Without CNOTs each qubit evolves on its own, so this circuit can be
    simulated efficiently on a classical computer. If it scores as well as
    the entangled version, entanglement is not what makes the model work,
    which is one of the key findings of Bowles et al. (2024).
    """

    entangle = False
