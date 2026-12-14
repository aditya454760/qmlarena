"""Synthetic benchmark datasets.

``linearly_separable`` and ``hidden_manifold`` follow the ideas of
Bowles, Ahmed & Schuld, "Better than classical? The subtle art of
benchmarking quantum machine learning models" (arXiv:2403.07059).
They are re-implemented here in a few lines so the library has no extra
dependencies; they are not byte-for-byte copies of the paper's generators.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_moons

from qmlarena.registry import register_dataset


@register_dataset("moons", description="Two interleaving half circles (+ optional noise features)")
def moons(n_samples: int = 200, n_features: int = 2, seed: int = 0, noise: float = 0.15):
    """Classic 2-D two-moons problem.

    If ``n_features > 2`` the extra columns are pure Gaussian noise, which
    tests whether a model can ignore irrelevant inputs.
    """
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    if n_features > 2:
        rng = np.random.default_rng(seed)
        extra = rng.normal(scale=0.5, size=(n_samples, n_features - 2))
        X = np.hstack([X, extra])
    elif n_features < 2:
        raise ValueError("moons needs n_features >= 2")
    return X, y


@register_dataset("linearly_separable", description="Points on either side of a random hyperplane")
def linearly_separable(n_samples: int = 200, n_features: int = 2, seed: int = 0, margin: float = 0.1):
    """Uniform points in a hypercube, labelled by a random hyperplane.

    Points closer than ``margin`` to the plane are thrown away, so the two
    classes are cleanly separable. A linear model should solve this
    perfectly: it is a sanity check for every other model.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n_features)
    w /= np.linalg.norm(w)
    X_list = []
    while sum(len(b) for b in X_list) < n_samples:
        batch = rng.uniform(-1, 1, size=(4 * n_samples, n_features))
        keep = np.abs(batch @ w) > margin
        X_list.append(batch[keep])
    X = np.vstack(X_list)[:n_samples]
    y = (X @ w > 0).astype(int)
    return X, y


@register_dataset("hidden_manifold", description="Labels depend on a low-dim manifold hidden in d dims")
def hidden_manifold(n_samples: int = 200, n_features: int = 4, seed: int = 0, manifold_dim: int = 2):
    """Data that secretly lives on a ``manifold_dim``-dimensional surface.

    1. Sample latent points z in manifold_dim dimensions.
    2. Embed them non-linearly in n_features dimensions: X = tanh(z W).
    3. Label them with a small random neural network acting on z.
    Labels are balanced by thresholding at the median.
    """
    rng = np.random.default_rng(seed)
    m = min(manifold_dim, n_features)
    z = rng.normal(size=(n_samples, m))
    W_embed = rng.normal(size=(m, n_features))
    X = np.tanh(z @ W_embed)
    # random 1-hidden-layer teacher network
    W1 = rng.normal(size=(m, 8))
    w2 = rng.normal(size=8)
    score = np.tanh(z @ W1) @ w2
    y = (score > np.median(score)).astype(int)
    return X, y
