import warnings

import pytest
from scipy.stats import chisquare

from abkit import SRMWarning, srm_check


def test_flags_52_48_split():
    with pytest.warns(SRMWarning, match="SAMPLE RATIO MISMATCH"):
        assert srm_check([52_000, 48_000]).mismatch


def test_passes_even_split_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not srm_check([50_080, 49_920]).mismatch


def test_uneven_plan_matches_scipy():
    result = srm_check([905, 95], expected=[9, 1])
    assert result.p_value == pytest.approx(chisquare([905, 95], [900, 100]).pvalue)


def test_bad_inputs():
    with pytest.raises(ValueError):
        srm_check([100])
    with pytest.raises(ValueError):
        srm_check([100, 100], expected=[1, 0])
