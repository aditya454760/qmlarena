"""Built-in models. Importing this package registers all of them."""

from qmlarena.models import classical, kernel, quantum  # noqa: F401  (registers them)
from qmlarena.models.base import VariationalClassifier, cnot_ring
from qmlarena.models.kernel import IQPKernelSVM
from qmlarena.models.quantum import VQC, DataReuploading, SeparableReuploading
from qmlarena.registry import MODELS


def make_model(name: str, **params):
    """Create a model by its registered name, e.g. ``make_model("vqc", n_layers=2)``."""
    entry = MODELS.entry(name)
    kwargs = dict(entry.meta.get("fixed_params", {}))
    kwargs.update(params)
    return entry.obj(**kwargs)


__all__ = [
    "VariationalClassifier", "cnot_ring", "VQC", "DataReuploading",
    "SeparableReuploading", "IQPKernelSVM", "make_model",
]
