"""Sample size and minimum detectable effect for two equal-sized groups.

All functions assume a two-sided test and return or take the size of ONE group.
"""

import math

from scipy.optimize import brentq
from scipy.stats import norm


def sample_size_mean(effect: float, sd: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per group needed to detect an absolute difference in means of `effect`."""
    if effect == 0:
        raise ValueError("effect must be non-zero")
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return math.ceil(2 * (z * sd / effect) ** 2)


def mde_mean(n: int, sd: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute difference in means that `n` users per group can detect."""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return z * sd * math.sqrt(2 / n)


def _proportion_n(baseline: float, effect: float, alpha: float, power: float) -> float:
    treated = baseline + effect
    pooled = (baseline + treated) / 2
    sd_null = math.sqrt(2 * pooled * (1 - pooled))
    sd_alt = math.sqrt(baseline * (1 - baseline) + treated * (1 - treated))
    z_alpha, z_power = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return ((z_alpha * sd_null + z_power * sd_alt) / effect) ** 2


def sample_size_proportion(
    baseline: float, effect: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Users per group needed to detect a change from `baseline` to `baseline + effect`."""
    if effect == 0:
        raise ValueError("effect must be non-zero")
    if not (0 < baseline < 1 and 0 < baseline + effect < 1):
        raise ValueError("baseline and baseline + effect must be between 0 and 1")
    return math.ceil(_proportion_n(baseline, effect, alpha, power))


def mde_proportion(n: int, baseline: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute increase over `baseline` that `n` users per group can detect."""
    if not 0 < baseline < 1:
        raise ValueError("baseline must be between 0 and 1")
    largest = (1 - baseline) * (1 - 1e-9)
    if _proportion_n(baseline, largest, alpha, power) > n:
        raise ValueError("n is too small to detect any increase over this baseline")
    return brentq(lambda d: _proportion_n(baseline, d, alpha, power) - n, 1e-9, largest)
