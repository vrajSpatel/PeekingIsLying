import numpy as np
import pytest
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import power_proportions_2indep

from abkit import (
    mde_mean,
    mde_proportion,
    sample_size_mean,
    sample_size_proportion,
    welch_ttest,
)


@pytest.mark.parametrize("effect, sd", [(0.1, 1.0), (0.5, 4.0), (-2.0, 15.0)])
def test_sample_size_mean_matches_statsmodels(effect, sd):
    expected = NormalIndPower().solve_power(abs(effect) / sd, alpha=0.05, power=0.8)
    assert sample_size_mean(effect, sd) == np.ceil(expected)


@pytest.mark.parametrize("baseline, effect", [(0.10, 0.01), (0.5, -0.03), (0.02, 0.005)])
def test_sample_size_proportion_reaches_target_power(baseline, effect):
    n = sample_size_proportion(baseline, effect)
    assert power_proportions_2indep(effect, baseline, n).power == pytest.approx(0.8, abs=0.001)


def test_mde_is_the_inverse_of_sample_size():
    assert mde_mean(sample_size_mean(0.2, 3.0), 3.0) == pytest.approx(0.2, rel=1e-3)
    assert mde_proportion(sample_size_proportion(0.1, 0.01), 0.1) == pytest.approx(0.01, rel=1e-3)


def test_planned_power_is_reached_in_simulation():
    rng = np.random.default_rng(3)
    n = sample_size_mean(0.3, 1.0)
    wins = [
        welch_ttest(rng.normal(0, 1, n), rng.normal(0.3, 1, n)).p_value < 0.05 for _ in range(3000)
    ]
    assert np.mean(wins) == pytest.approx(0.8, abs=0.025)


def test_bad_inputs():
    with pytest.raises(ValueError):
        sample_size_mean(0, 1)
    with pytest.raises(ValueError):
        sample_size_proportion(0.99, 0.05)
    with pytest.raises(ValueError):
        mde_proportion(2, 0.9)
