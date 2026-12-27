import numpy as np
import pytest

from abkit import cuped, welch_ttest


def test_variance_reduction_equals_squared_correlation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 50_000))
    y = 0.8 * x + 0.6 * rng.normal(size=x.shape)
    result = cuped(y[0], y[1], x[0], x[1])
    assert result.theta == pytest.approx(0.8, abs=0.01)
    assert result.variance_reduction == pytest.approx(0.64, abs=0.01)
    assert result.sample_size_gain == pytest.approx(1 / 0.36, rel=0.03)


def test_uncorrelated_covariate_does_not_hurt():
    rng = np.random.default_rng(1)
    for _ in range(200):
        y, x = rng.normal(size=(2, 500)), rng.normal(size=(2, 500))
        assert cuped(y[0], y[1], x[0], x[1]).variance_reduction > -0.005


def test_effect_is_unbiased_and_false_positives_stay_at_five_percent():
    rng = np.random.default_rng(2)
    effects, null_p = [], []
    for _ in range(3000):
        x = rng.normal(size=(2, 300))
        y = x + rng.normal(size=x.shape)
        null = cuped(y[0], y[1], x[0], x[1])
        null_p.append(welch_ttest(null.control, null.treatment).p_value)
        shifted = cuped(y[0], y[1] + 0.5, x[0], x[1])
        effects.append(welch_ttest(shifted.control, shifted.treatment).diff)
    assert np.mean(effects) == pytest.approx(0.5, abs=0.01)
    assert np.mean(np.array(null_p) < 0.05) == pytest.approx(0.05, abs=0.012)


def test_bad_inputs():
    with pytest.raises(ValueError):
        cuped([1, 2, 3], [1, 2, 3], [1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        cuped([1, 2, 3], [1, 2, 3], [5, 5, 5], [5, 5, 5])
