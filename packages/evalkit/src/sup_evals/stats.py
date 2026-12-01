"""Statistics: bootstrap confidence intervals, a paired bootstrap for A/B deltas, percentiles, and
Cohen's kappa (unweighted and quadratic-weighted) with bootstrap CIs.

Why a bootstrap: eval sets are small (tens to hundreds of cases) and per-case scores are binary or
bounded, so normal-approximation intervals are wrong at the edges. A *paired* bootstrap over cases
removes between-case variance from the delta: the same hard cases are hard for both runs.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

N_BOOT = 10_000
SEED = 1234


@dataclass(frozen=True)
class CI:
    value: float
    lo: float
    hi: float
    n: int

    def fmt(self, pct: bool = True) -> str:
        if pct:
            return f"{self.value * 100:.1f} [{self.lo * 100:.1f}, {self.hi * 100:.1f}]"
        return f"{self.value:.3g} [{self.lo:.3g}, {self.hi:.3g}]"


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = SEED,
) -> CI:
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return CI(float("nan"), float("nan"), float("nan"), 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.array([stat(x[i]) for i in idx]) if stat is not np.mean else x[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return CI(float(stat(x)), float(lo), float(hi), len(x))


def p95(values: Sequence[float]) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), 95))


def p95_ci(values: Sequence[float], n_boot: int = 2000, seed: int = SEED) -> CI:
    return bootstrap_ci(values, stat=lambda a: float(np.percentile(a, 95)), n_boot=n_boot, seed=seed)


def paired_delta(
    base: Mapping[str, float],
    new: Mapping[str, float],
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = SEED,
) -> CI:
    """Mean(new - base) over cases present in both, with a paired bootstrap CI."""
    keys = sorted(set(base) & set(new), key=str)
    d = np.array([new[k] - base[k] for k in keys], dtype=float)
    return bootstrap_ci(d, n_boot=n_boot, alpha=alpha, seed=seed)


# ------------------------------------------------------------------ agreement


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable], weights: str | None = None) -> float:
    """Cohen's kappa for two raters over the same items. `weights="quadratic"` for ordinal labels
    (labels must then be numeric). Returns 1.0 when both raters use a single identical label."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label sequences")
    cats = sorted(set(a) | set(b), key=str)
    if len(cats) == 1:
        return 1.0
    ix = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    obs = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        obs[ix[x], ix[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    if weights is None:
        w = 1 - np.eye(k)
    elif weights == "quadratic":
        vals = np.array([float(c) for c in cats])  # type: ignore[arg-type]
        span = vals.max() - vals.min()
        w = ((vals[:, None] - vals[None, :]) / span) ** 2
    else:
        raise ValueError("weights must be None or 'quadratic'")
    denom = float((w * exp).sum())
    if denom == 0:
        return 1.0
    return float(1 - (w * obs).sum() / denom)


def kappa_ci(
    a: Sequence[Hashable], b: Sequence[Hashable], weights: str | None = None, n_boot: int = 2000, seed: int = SEED
) -> CI:
    rng = np.random.default_rng(seed)
    n = len(a)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, size=n)
        boots.append(cohen_kappa([a[j] for j in i], [b[j] for j in i], weights))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return CI(cohen_kappa(a, b, weights), float(lo), float(hi), n)


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
