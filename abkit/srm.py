import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2


class SRMWarning(UserWarning):
    pass


@dataclass(frozen=True)
class SRMResult:
    p_value: float
    mismatch: bool


def srm_check(
    counts: Sequence[int], expected: Sequence[float] | None = None, threshold: float = 0.001
) -> SRMResult:
    """Chi-square check that group sizes match the planned split.

    `expected` holds the planned weights (equal by default). The threshold is stricter than
    0.05 because this runs on every experiment and a false alarm throws away good data.
    """
    observed = np.asarray(counts, float)
    weights = np.ones(len(observed)) if expected is None else np.asarray(expected, float)
    if len(observed) < 2 or len(weights) != len(observed):
        raise ValueError("need at least two groups and one weight per group")
    if observed.sum() == 0 or (weights <= 0).any():
        raise ValueError("counts cannot all be zero and weights must be positive")

    planned = observed.sum() * weights / weights.sum()
    statistic = ((observed - planned) ** 2 / planned).sum()
    p = float(chi2.sf(statistic, len(observed) - 1))
    if p < threshold:
        warnings.warn(
            f"SAMPLE RATIO MISMATCH (p={p:.2g}): the groups are not the size you planned. "
            "Find the assignment or logging bug before reading any results.",
            SRMWarning,
            stacklevel=2,
        )
    return SRMResult(p, p < threshold)
