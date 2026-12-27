import numpy as np
import pytest

from abkit import obrien_fleming_bounds, sequential_test
from abkit.simulate import daily_z_stats


# Lan-DeMets O'Brien-Fleming boundaries as published for alpha = 0.05, two-sided.
@pytest.mark.parametrize(
    "looks, published",
    [
        (1, [1.960]),
        (2, [2.963, 1.969]),
        (3, [3.710, 2.511, 1.993]),
        (4, [4.333, 2.963, 2.359, 2.014]),
        (5, [4.877, 3.357, 2.680, 2.290, 2.031]),
    ],
)
def test_bounds_match_published_values(looks, published):
    assert obrien_fleming_bounds(looks) == pytest.approx(published, abs=0.002)


def test_daily_looks_keep_false_positives_near_five_percent():
    z = np.abs(daily_z_stats(20_000, seed=11))
    fixed = (z[:, -1] >= 1.96).mean()
    peeking = (z >= 1.96).any(axis=1).mean()
    sequential = (z >= obrien_fleming_bounds(28)).any(axis=1).mean()
    assert fixed == pytest.approx(0.05, abs=0.006)
    assert sequential == pytest.approx(0.05, abs=0.006)
    assert peeking > 0.2


def test_uneven_looks_keep_false_positives_near_five_percent():
    looks = np.array([3, 5, 14, 20, 28])
    z = np.abs(daily_z_stats(20_000, seed=12))[:, looks - 1]
    assert (z >= obrien_fleming_bounds(looks / 28)).any(axis=1).mean() == pytest.approx(
        0.05, abs=0.006
    )


def test_stops_at_first_crossing():
    bounds = obrien_fleming_bounds(4)
    result = sequential_test([1.0, -3.2, 2.9], bounds)
    assert result.reject and result.stopped_at == 2
    # 2.2 beats 1.96 but not the boundary at look 3
    assert not sequential_test([1.0, 1.5, 2.2], bounds).reject


def test_bad_inputs():
    with pytest.raises(ValueError):
        obrien_fleming_bounds([0.5, 0.4, 1.0])
    with pytest.raises(ValueError):
        sequential_test([1, 1, 1], [3, 2])
