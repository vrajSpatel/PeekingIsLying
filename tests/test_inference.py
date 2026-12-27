import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from abkit import ratio_bootstrap, ratio_delta, two_proportion_ztest, welch_ttest


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    c, t = rng.normal(10, 2, 80), rng.normal(11, 5, 130)
    expected = stats.ttest_ind(t, c, equal_var=False)
    interval = expected.confidence_interval()
    result = welch_ttest(c, t)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.statistic == pytest.approx(expected.statistic)
    assert (result.ci_low, result.ci_high) == pytest.approx((interval.low, interval.high))


def test_two_proportion_matches_statsmodels():
    z, p = proportions_ztest([260, 200], [2100, 2000])
    result = two_proportion_ztest(200, 2000, 260, 2100)
    assert result.statistic == pytest.approx(z)
    assert result.p_value == pytest.approx(p)


def test_two_proportion_rejects_constant_outcome():
    with pytest.raises(ValueError):
        two_proportion_ztest(0, 100, 0, 100)


def test_fixed_horizon_false_positive_rate():
    rng = np.random.default_rng(7)
    p = [welch_ttest(rng.normal(size=200), rng.normal(size=200)).p_value for _ in range(5000)]
    assert np.mean(np.array(p) < 0.05) == pytest.approx(0.05, abs=0.01)


def rides_and_revenue(rng, n, fare):
    rides = rng.poisson(rng.gamma(2, 2, n))
    return rng.gamma(4 * rides, fare / 4), rides


def test_ratio_with_constant_denominator_is_a_mean_comparison():
    rng = np.random.default_rng(2)
    c, t = rng.normal(5, 1, 5000), rng.normal(5.1, 1, 5000)
    ratio = ratio_delta(c, np.ones(5000), t, np.ones(5000))
    welch = welch_ttest(c, t)
    assert ratio.diff == pytest.approx(welch.diff)
    assert ratio.statistic == pytest.approx(welch.statistic)


def test_delta_method_covers_the_true_difference():
    rng = np.random.default_rng(4)
    covered = 0
    for _ in range(2000):
        r = ratio_delta(*rides_and_revenue(rng, 800, 15), *rides_and_revenue(rng, 800, 16))
        covered += r.ci_low <= 1 <= r.ci_high
    assert covered / 2000 == pytest.approx(0.95, abs=0.015)


def test_bootstrap_agrees_with_delta_method():
    rng = np.random.default_rng(5)
    data = *rides_and_revenue(rng, 3000, 15), *rides_and_revenue(rng, 3000, 16)
    delta = ratio_delta(*data)
    low, high = ratio_bootstrap(*data, seed=0)
    width = delta.ci_high - delta.ci_low
    assert low == pytest.approx(delta.ci_low, abs=0.1 * width)
    assert high == pytest.approx(delta.ci_high, abs=0.1 * width)
