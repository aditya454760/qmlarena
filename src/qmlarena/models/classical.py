"""Classical baselines, taken straight from scikit-learn.

A quantum model is only interesting if it beats (or at least matches) a
*well-tuned* classical model on the same data. Every baseline here gets the
same hyper-parameter search budget as the quantum models.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from qmlarena.registry import MODELS

# scikit-learn >= 1.10 renamed LogisticRegression's C to alpha = 1 / C.
_C_VALUES = [0.01, 0.1, 1.0, 10.0]
if "alpha" in LogisticRegression().get_params():
    _LOGREG_GRID = {"alpha": [1.0 / c for c in _C_VALUES]}
else:  # older scikit-learn (e.g. many Anaconda installs)
    _LOGREG_GRID = {"C": _C_VALUES}

MODELS.add("logreg", LogisticRegression, family="classical",
           default_grid=_LOGREG_GRID,
           description="Logistic regression (linear baseline)")

MODELS.add("svm_rbf", SVC, family="classical",
           default_grid={"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.1, 1.0]},
           description="Support vector machine with a Gaussian (RBF) kernel")

MODELS.add("mlp", MLPClassifier, family="classical",
           default_grid={"hidden_layer_sizes": [(16,), (32, 32)], "alpha": [1e-4, 1e-2]},
           fixed_params={"max_iter": 2000},
           description="Small fully connected neural network")
