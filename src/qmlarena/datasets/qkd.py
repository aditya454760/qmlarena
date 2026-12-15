"""Attack detection on a quantum key distribution (QKD) link.

A small, self-contained model of an entanglement-based (BBM92) link that is
monitored in time windows. Each sample is one window of measured link
statistics; the label says whether an eavesdropper was active (1) or not (0).
The task is the one studied in

    A. Narayan et al., "Physics-grounded multi-metric attack monitoring for
    100 km entanglement-based QKD", Research Square preprint (2025),
    doi:10.21203/rs.3.rs-10789136/v1

but the generator here is a deliberately simple textbook model written for
this benchmark. It is not that paper's simulator and does not reproduce its
numbers. All quantities use standard relations:

* visibility ``V`` sets the quantum bit error rate ``QBER = (1 - V) / 2``
  plus a background term, and the Bell-CHSH value ``S = 2 sqrt(2) V``;
* counts are Poisson / binomial, so short windows are noisy;
* photon arrival times have Gaussian jitter around the expected delay.

Benign windows include slow drift of visibility, loss and delay, which is
what makes monitoring hard in practice. Attack windows use one of three
families at a random, mostly *weak*, strength:

* ``intercept_resend`` on a fraction ``f`` of pairs: breaks entanglement for
  those pairs, so QBER rises by about ``f / 4`` and ``S`` falls towards the
  classical value;
* ``time_shift``: Eve shifts detection times by ``+/- dt`` to exploit detector
  efficiency mismatch; QBER barely moves but the arrival-time distribution
  widens and its centroid moves;
* ``blinding`` (faked states) on a fraction ``f``: Eve's forced clicks carry
  classical correlations, so ``S`` drops, QBER rises slightly and the
  coincidence rate changes.

Feature columns, in order (``n_features`` takes the first ones):

0. ``qber``        sifted quantum bit error rate
1. ``chsh_s``      Bell-CHSH value from the test rounds
2. ``t_width``     standard deviation of coincidence arrival times (ns)
3. ``t_centroid``  mean coincidence arrival time minus expected delay (ns)
4. ``rate``        coincidences per window, relative to the nominal rate
5. ``t_entropy``   normalised Shannon entropy of the arrival-time histogram
"""

from __future__ import annotations

import numpy as np

from qmlarena.registry import register_dataset

QKD_FEATURES = ["qber", "chsh_s", "t_width", "t_centroid", "rate", "t_entropy"]
ATTACKS = ["intercept_resend", "time_shift", "blinding"]

_SQRT2 = np.sqrt(2.0)


def _window(rng, attack: str | None, strength: float, n_pairs: float, jitter: float):
    """Simulate one monitoring window and return its feature vector."""
    # --- slow benign drift (differs window to window) ---
    V = np.clip(rng.normal(0.95, 0.01), 0.85, 0.995)          # visibility
    loss = np.exp(rng.normal(0.0, 0.05))                        # transmission drift
    delay = rng.normal(0.0, 0.05)                               # clock drift (ns)
    bg = 0.005                                                  # background error rate

    mean_pairs = n_pairs * loss
    centroid_shift, width = 0.0, jitter
    S_ideal = 2 * _SQRT2 * V
    qber_ideal = (1 - V) / 2 + bg

    if attack == "intercept_resend":
        f = strength
        qber_ideal += f / 4
        S_ideal = (1 - f) * S_ideal + f * _SQRT2 * V           # separable pairs: |S| <= sqrt(2)
    elif attack == "time_shift":
        dt = strength * 1.5 * jitter                            # shift in units of the jitter
        frac = 0.5
        qber_ideal += 0.01 * strength                           # small mismatch-induced error
        # equal mixture shifted by +/- dt, slightly unbalanced (efficiency mismatch)
        centroid_shift = 0.15 * dt
        width = np.sqrt(jitter**2 + frac * dt**2)
    elif attack == "blinding":
        f = strength
        qber_ideal += 0.03 * f
        S_ideal = (1 - f) * S_ideal + f * 0.5 * _SQRT2          # faked clicks: classical correlations
        mean_pairs *= 1 + rng.choice([-1, 1]) * 0.15 * f        # Eve re-tunes the click rate
        width = jitter * (1 - 0.2 * f)                           # faked clicks are sharper

    n = rng.poisson(mean_pairs)
    n = max(n, 50)
    n_sift = rng.binomial(n, 0.45)
    n_test = n - n_sift
    qber = rng.binomial(n_sift, min(qber_ideal, 0.5)) / max(n_sift, 1)
    # S sums four correlators, each estimated from ~n_test/4 pairs: s.d. ~ 4 / sqrt(n_test)
    S = S_ideal + rng.normal(0.0, 2.0 * np.sqrt(4.0 / max(n_test, 1)))

    times = rng.normal(delay + centroid_shift, width, size=min(n, 4000))
    t_width = times.std()
    t_centroid = times.mean()
    hist, _ = np.histogram(times, bins=16, range=(-4 * jitter, 4 * jitter))
    p = hist[hist > 0] / hist.sum()
    t_entropy = float(-(p * np.log(p)).sum() / np.log(16))
    rate = n / n_pairs
    return np.array([qber, S, t_width, t_centroid, rate, t_entropy])


@register_dataset("qkd_attack", description="QKD link windows: benign vs eavesdropping (BBM92 toy model)")
def qkd_attack(
    n_samples: int = 200,
    n_features: int = 4,
    seed: int = 0,
    attacks: tuple[str, ...] = tuple(ATTACKS),
    n_pairs: float = 3000.0,
    jitter: float = 0.5,
    max_strength: float = 0.4,
):
    """Balanced benign / attacked windows of a monitored entanglement-based QKD link.

    ``n_pairs`` is the expected number of detected pairs per window (smaller
    means noisier statistics), ``jitter`` the detector timing jitter in ns and
    ``max_strength`` the largest attack strength; strengths are drawn uniformly
    from (0.05, max_strength), so many attacks are weak and hard to see.
    """
    if not 1 <= n_features <= len(QKD_FEATURES):
        raise ValueError(f"qkd_attack has {len(QKD_FEATURES)} features; got n_features={n_features}")
    unknown = set(attacks) - set(ATTACKS)
    if unknown:
        raise ValueError(f"unknown attacks {sorted(unknown)}; choose from {ATTACKS}")
    rng = np.random.default_rng(seed)
    n_attack = n_samples // 2
    y = np.array([0] * (n_samples - n_attack) + [1] * n_attack)
    rows = []
    for label in y:
        if label == 0:
            rows.append(_window(rng, None, 0.0, n_pairs, jitter))
        else:
            attack = attacks[rng.integers(len(attacks))]
            strength = rng.uniform(0.05, max_strength)
            rows.append(_window(rng, attack, strength, n_pairs, jitter))
    X = np.vstack(rows)[:, :n_features]
    perm = rng.permutation(n_samples)
    return X[perm], y[perm]
