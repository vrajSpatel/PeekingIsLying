"""Group sequential testing with O'Brien-Fleming type boundaries.

The 5% false positive allowance is treated as a budget spread over the planned looks. The
Lan-DeMets version of O'Brien-Fleming spends almost nothing early and most of it at the end,
so early stops need overwhelming evidence and the last look is close to a normal test.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import simpson
from scipy.optimize import brentq
from scipy.stats import norm

MAX_Z = 8.0  # beyond this the tail probability is too small to integrate reliably
GRID_POINTS = 801


@dataclass(frozen=True)
class SequentialResult:
    reject: bool
    stopped_at: int | None
    """1-based look where the boundary was first crossed, or None."""


def obrien_fleming_bounds(looks: int | Sequence[float], alpha: float = 0.05) -> np.ndarray:
    """Two-sided |z| boundary for every look.

    `looks` is either a number of equally spaced looks, or the share of the planned sample
    collected by each look, for example [0.25, 0.5, 1.0].
    """
    if isinstance(looks, int | np.integer):
        t = np.arange(1, looks + 1) / looks
    else:
        t = np.asarray(looks, float)
    if len(t) == 0 or t[0] <= 0 or t[-1] > 1 + 1e-9 or (np.diff(t) <= 0).any():
        raise ValueError("looks must increase and stay between 0 and 1")

    # Alpha that may be used up by each look, counting both tails.
    spent = 4 * norm.sf(norm.ppf(1 - alpha / 4) / np.sqrt(t))
    to_spend = np.diff(spent, prepend=0)

    # B = z * sqrt(t) moves like a random walk with independent steps. Follow the density of
    # the paths that have not crossed yet, and place each boundary so that exactly
    # to_spend[k] of the probability crosses at look k.
    bounds = np.empty(len(t))
    bounds[0] = min(norm.isf(to_spend[0] / 2), MAX_Z)
    edge = bounds[0] * np.sqrt(t[0])
    grid = np.linspace(-edge, edge, GRID_POINTS)
    density = norm.pdf(grid, scale=np.sqrt(t[0]))

    for k in range(1, len(t)):
        step_sd = np.sqrt(t[k] - t[k - 1])
        root_t = np.sqrt(t[k])

        def excess(z, grid=grid, density=density, step_sd=step_sd, root_t=root_t, k=k):
            crossing = 2 * simpson(density * norm.sf((z * root_t - grid) / step_sd), x=grid)
            return crossing - to_spend[k]

        bounds[k] = MAX_Z if excess(MAX_Z) >= 0 else brentq(excess, 0, MAX_Z)
        edge = bounds[k] * root_t
        new_grid = np.linspace(-edge, edge, GRID_POINTS)
        steps = norm.pdf(new_grid[:, None], loc=grid, scale=step_sd)
        density = simpson(steps * density, x=grid, axis=1)
        grid = new_grid
    return bounds


def sequential_test(z_stats: ArrayLike, bounds: ArrayLike) -> SequentialResult:
    """Compare the z statistics seen so far with the boundaries planned up front."""
    z, b = np.asarray(z_stats, float), np.asarray(bounds, float)
    if len(z) > len(b):
        raise ValueError("more looks than were planned")
    crossed = np.flatnonzero(np.abs(z) >= b[: len(z)])
    if len(crossed) == 0:
        return SequentialResult(False, None)
    return SequentialResult(True, int(crossed[0]) + 1)
