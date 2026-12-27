"""Two-group comparisons. Every difference is treatment minus control."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class Result:
    control: float
    treatment: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float
    statistic: float

    @property
    def lift(self) -> float:
        """Difference as a fraction of the control value."""
        return self.diff / self.control


def welch_ttest(control: ArrayLike, treatment: ArrayLike, alpha: float = 0.05) -> Result:
    """Compare two means without assuming the groups have equal variance."""
    c, t = np.asarray(control, float), np.asarray(treatment, float)
    vc, vt = c.var(ddof=1) / len(c), t.var(ddof=1) / len(t)
    se = math.sqrt(vc + vt)
    df = (vc + vt) ** 2 / (vc**2 / (len(c) - 1) + vt**2 / (len(t) - 1))
    diff = t.mean() - c.mean()
    margin = stats.t.ppf(1 - alpha / 2, df) * se
    p = 2 * stats.t.sf(abs(diff / se), df)
    return Result(c.mean(), t.mean(), diff, diff - margin, diff + margin, p, diff / se)


def two_proportion_ztest(
    control_successes: int,
    control_n: int,
    treatment_successes: int,
    treatment_n: int,
    alpha: float = 0.05,
) -> Result:
    """Compare two conversion rates.

    The p-value uses the pooled rate (the null says both groups share one rate). The
    interval uses separate rates, because it has to hold when they differ.
    """
    pc, pt = control_successes / control_n, treatment_successes / treatment_n
    pooled = (control_successes + treatment_successes) / (control_n + treatment_n)
    se_null = math.sqrt(pooled * (1 - pooled) * (1 / control_n + 1 / treatment_n))
    if se_null == 0:
        raise ValueError("both groups have a conversion rate of 0% or 100%")
    se = math.sqrt(pc * (1 - pc) / control_n + pt * (1 - pt) / treatment_n)
    diff = pt - pc
    margin = stats.norm.ppf(1 - alpha / 2) * se
    z = diff / se_null
    return Result(pc, pt, diff, diff - margin, diff + margin, 2 * stats.norm.sf(abs(z)), z)


def _ratio_and_variance(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    ratio = num.mean() / den.mean()
    residual = num - ratio * den
    return ratio, residual.var(ddof=1) / len(num) / den.mean() ** 2


def ratio_delta(
    control_num: ArrayLike,
    control_den: ArrayLike,
    treatment_num: ArrayLike,
    treatment_den: ArrayLike,
    alpha: float = 0.05,
) -> Result:
    """Compare sum(num) / sum(den) between groups using the delta method.

    Use this when the denominator is random too, such as revenue per ride when riders
    were randomized. Each array holds one value per randomized user.
    """
    rc, vc = _ratio_and_variance(np.asarray(control_num, float), np.asarray(control_den, float))
    rt, vt = _ratio_and_variance(np.asarray(treatment_num, float), np.asarray(treatment_den, float))
    se = math.sqrt(vc + vt)
    diff = rt - rc
    margin = stats.norm.ppf(1 - alpha / 2) * se
    p = 2 * stats.norm.sf(abs(diff / se))
    return Result(rc, rt, diff, diff - margin, diff + margin, p, diff / se)


def _bootstrap_ratios(
    num: np.ndarray, den: np.ndarray, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    ratios = np.empty(n_boot)
    for i in range(n_boot):
        rows = rng.integers(0, len(num), len(num))
        ratios[i] = num[rows].sum() / den[rows].sum()
    return ratios


def ratio_bootstrap(
    control_num: ArrayLike,
    control_den: ArrayLike,
    treatment_num: ArrayLike,
    treatment_den: ArrayLike,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the difference in sum(num) / sum(den).

    Whole users are resampled, so a user's numerator and denominator stay together.
    """
    rng = np.random.default_rng(seed)
    c = _bootstrap_ratios(np.asarray(control_num, float), np.asarray(control_den), n_boot, rng)
    t = _bootstrap_ratios(np.asarray(treatment_num, float), np.asarray(treatment_den), n_boot, rng)
    low, high = np.quantile(t - c, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)
