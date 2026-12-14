# Extending qmlarena

Everything (models, datasets, noise) lives in a registry under a name. Register yours, then use
the name in a config.

## A new variational quantum model

Subclass `VariationalClassifier` and write two methods. The base class handles training,
prediction, noise and the scikit-learn API.

```python
import pennylane as qml
import qmlarena as qa

@qa.register_model("hea", family="quantum", default_grid={"n_layers": [1, 2, 3]})
class HardwareEfficient(qa.VariationalClassifier):
    """RY encoding, then layers of RY rotations and a ladder of CZ gates."""

    def init_weights(self, n_qubits, rng):
        return rng.uniform(0, 6.28, size=(self.n_layers, n_qubits))

    def circuit(self, weights, x, wires, noise):
        for i in wires:
            qml.RY(x[:, i], wires=i)          # x[:, i] = feature i of the whole batch
        for layer in range(self.n_layers):
            for i in wires:
                qml.RY(weights[layer, i], wires=i)
            for i in wires[:-1]:
                qml.CZ(wires=[i, i + 1])
            self._noise_step(noise, wires)    # lets noise models insert errors
```

Any scikit-learn-style classifier works too (it needs `fit`, `predict` and `get_params`), for
example a model written in Qiskit Machine Learning:

```python
qa.MODELS.add("my_qiskit_vqc", MyQiskitClassifier, family="quantum", default_grid={...})
```

To use it from the command line, put the code in a module and pass `--plugin`:

```bash
qmlarena run configs/mine.yaml --plugin my_models
```

## A new dataset

```python
@qa.register_dataset("circles")
def circles(n_samples=200, n_features=2, seed=0, noise=0.1):
    from sklearn.datasets import make_circles
    return make_circles(n_samples=n_samples, noise=noise, random_state=seed)
```

Return `(X, y)` with labels 0/1. Scaling and splitting are done by the runner.

## A new noise model

```python
@qa.register_noise("phase_damping")
class PhaseDamping(qa.NoiseModel):
    def apply(self, wires):
        for w in wires:
            qml.PhaseDamping(self.strength, wires=w)
```
