"""qmlarena: fair, reproducible benchmarks of quantum vs classical classifiers.

Quick start::

    import qmlarena as qa
    df = qa.run_experiment("configs/quick.yaml")
    qa.make_report(df, "results/quick")

Add your own model::

    @qa.register_model("my_qnn", family="quantum", default_grid={"n_layers": [1, 2]})
    class MyQNN(qa.VariationalClassifier):
        def init_weights(self, n_qubits, rng): ...
        def circuit(self, weights, x, wires, noise): ...
"""

__version__ = "0.1.0"

from qmlarena import datasets, models, noise  # noqa: F401  (registers built-ins)
from qmlarena.config import ExperimentConfig, load_config
from qmlarena.datasets import load_dataset
from qmlarena.models import VariationalClassifier, cnot_ring, make_model
from qmlarena.noise import NoiseModel, make_noise
from qmlarena.registry import DATASETS, MODELS, NOISE, register_dataset, register_model, register_noise
from qmlarena.report import make_report, quantum_vs_classical, summary_table
from qmlarena.runner import evaluate_model, run_experiment

__all__ = [
    "ExperimentConfig", "load_config", "load_dataset", "VariationalClassifier", "cnot_ring",
    "make_model", "NoiseModel", "make_noise", "DATASETS", "MODELS", "NOISE",
    "register_dataset", "register_model", "register_noise", "make_report",
    "quantum_vs_classical", "summary_table", "evaluate_model", "run_experiment",
]
