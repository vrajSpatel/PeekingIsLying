from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class CupedResult:
    control: np.ndarray
    treatment: np.ndarray
    theta: float
    variance_reduction: float

    @property
    def sample_size_gain(self) -> float:
        """How many times more users the unadjusted metric would need for the same precision."""
        return 1 / (1 - self.variance_reduction)


def cuped(
    control: ArrayLike, treatment: ArrayLike, control_pre: ArrayLike, treatment_pre: ArrayLike
) -> CupedResult:
    """Remove the part of a metric that pre-experiment behaviour already explains.

    adjusted = y - theta * (x - mean(x)), with theta = cov(x, y) / var(x)

    `*_pre` must be measured before the experiment starts. A covariate the treatment can
    move would remove some of the real effect. Theta and mean(x) are shared by both groups,
    so the expected difference between the groups does not change.
    """
    yc, yt = np.asarray(control, float), np.asarray(treatment, float)
    xc, xt = np.asarray(control_pre, float), np.asarray(treatment_pre, float)
    if len(yc) != len(xc) or len(yt) != len(xt):
        raise ValueError("each user needs both a metric and a pre-experiment value")

    # Center within each group so a real treatment effect does not leak into theta.
    x_centered = np.concatenate([xc - xc.mean(), xt - xt.mean()])
    y_centered = np.concatenate([yc - yc.mean(), yt - yt.mean()])
    x_ss = (x_centered**2).sum()
    if x_ss == 0:
        raise ValueError("the pre-experiment values are all the same")
    theta = float((x_centered * y_centered).sum() / x_ss)

    x_mean = np.concatenate([xc, xt]).mean()
    adjusted_c = yc - theta * (xc - x_mean)
    adjusted_t = yt - theta * (xt - x_mean)
    before = yc.var(ddof=1) / len(yc) + yt.var(ddof=1) / len(yt)
    after = adjusted_c.var(ddof=1) / len(yc) + adjusted_t.var(ddof=1) / len(yt)
    return CupedResult(adjusted_c, adjusted_t, theta, float(1 - after / before))
