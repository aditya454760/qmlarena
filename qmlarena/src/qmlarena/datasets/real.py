"""Real-world datasets (shipped with scikit-learn, so no download needed)."""

from __future__ import annotations

from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

from qmlarena.registry import register_dataset


@register_dataset("breast_cancer", description="Wisconsin breast cancer, PCA-reduced to n_features")
def breast_cancer(n_samples: int = 200, n_features: int = 4, seed: int = 0):
    """569 tumours, 30 measurements each, labelled malignant / benign.

    Quantum simulators need few qubits, so we compress the 30 measurements
    down to ``n_features`` principal components. ``n_samples`` rows are
    drawn (stratified) to keep simulation time small.

    Note: PCA is fitted on the whole dataset before the train/test split.
    That is a small leak of unlabelled information, accepted here for
    simplicity; labels are never used.
    """
    data = load_breast_cancer()
    X = StandardScaler().fit_transform(data.data)
    X = PCA(n_components=n_features, random_state=seed).fit_transform(X)
    y = data.target
    if n_samples < len(y):
        X, y = resample(X, y, n_samples=n_samples, replace=False, stratify=y, random_state=seed)
    return X, y
