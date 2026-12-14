"""Noise models: how imperfect hardware is simulated.

A real quantum computer is not perfect: gates are slightly wrong and qubits
slowly lose their information. We imitate that by inserting *noise
channels* into the circuit after every layer. Noisy circuits must be
simulated with density matrices (``default.mixed`` device) instead of
state vectors, which is slower but still exact.

To add your own noise model, subclass :class:`NoiseModel` and register it::

    @register_noise("my_noise")
    class MyNoise(NoiseModel):
        def apply(self, wires):
            for w in wires:
                qml.PhaseDamping(self.strength, wires=w)
"""

from __future__ import annotations

import pennylane as qml

from qmlarena.registry import NOISE, register_noise


class NoiseModel:
    """Base class. ``strength`` is a probability between 0 and 1."""

    #: If False, the model is trained without noise and only *evaluated*
    #: with noise (used for slow, shot-based hardware simulators).
    trainable: bool = True

    def __init__(self, strength: float = 0.0):
        if not 0.0 <= strength <= 1.0:
            raise ValueError("noise strength must be between 0 and 1")
        self.strength = float(strength)

    def device(self, n_wires: int):
        """The PennyLane device that can simulate this noise."""
        return qml.device("default.mixed", wires=n_wires)

    def apply(self, wires) -> None:
        """Insert noise channels on ``wires``. Called after every layer."""
        raise NotImplementedError

    def wrap_qnode(self, qnode):
        """Hook to adjust a finished QNode (e.g. set the number of shots)."""
        return qnode

    def __repr__(self) -> str:
        return f"{type(self).__name__}(strength={self.strength})"


@register_noise("depolarizing", description="Each qubit is replaced by a random state with prob. p")
class Depolarizing(NoiseModel):
    def apply(self, wires) -> None:
        for w in wires:
            qml.DepolarizingChannel(self.strength, wires=w)


@register_noise("amplitude_damping", description="Energy loss |1> -> |0> (T1 decay) with prob. gamma")
class AmplitudeDamping(NoiseModel):
    def apply(self, wires) -> None:
        for w in wires:
            qml.AmplitudeDamping(self.strength, wires=w)


@register_noise("bit_flip", description="X error on each qubit with prob. p")
class BitFlip(NoiseModel):
    def apply(self, wires) -> None:
        for w in wires:
            qml.BitFlip(self.strength, wires=w)


@register_noise("ibm_fake_backend", description="Qiskit Aer with a real IBM device's noise (test time only)")
class IBMFakeBackend(NoiseModel):
    """Run predictions through Qiskit Aer using the noise of a real IBM chip.

    Requires the optional extra: ``pip install "qmlarena[qiskit]"``.
    Training under shot noise is too slow on a laptop, so the model is
    trained noiselessly and only *tested* on the noisy simulator. This is
    the closest thing to running on hardware without an IBM account.
    ``strength`` is ignored; ``backend`` picks the chip (e.g. "FakeManilaV2").
    """

    trainable = False

    def __init__(self, strength: float = 0.0, backend: str = "FakeManilaV2", shots: int = 1024):
        super().__init__(0.0)
        self.backend_name = backend
        self.shots = shots

    def device(self, n_wires: int):
        try:
            from qiskit_aer.noise import NoiseModel as AerNoiseModel
            from qiskit_ibm_runtime import fake_provider
        except ImportError as err:  # pragma: no cover - depends on extras
            raise ImportError(
                "The ibm_fake_backend noise model needs Qiskit: pip install 'qmlarena[qiskit]'"
            ) from err
        backend = getattr(fake_provider, self.backend_name)()
        noise_model = AerNoiseModel.from_backend(backend)
        if hasattr(qml, "set_shots"):  # newer PennyLane: shots are set on the QNode
            return qml.device("qiskit.aer", wires=n_wires, noise_model=noise_model)
        return qml.device("qiskit.aer", wires=n_wires, noise_model=noise_model, shots=self.shots)

    def wrap_qnode(self, qnode):
        if hasattr(qml, "set_shots"):
            return qml.set_shots(qnode, shots=self.shots)
        return qnode

    def apply(self, wires) -> None:
        # Noise comes from the Aer device itself, nothing to insert.
        return None


def make_noise(name: str | None, strength: float = 0.0, **kwargs) -> NoiseModel | None:
    """Build a noise model from its registered name (``None`` = noiseless)."""
    if name in (None, "none", "noiseless"):
        return None
    return NOISE.get(name)(strength=strength, **kwargs)
