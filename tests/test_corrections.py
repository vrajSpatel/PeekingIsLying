import pytest
from statsmodels.stats.multitest import multipletests

from abkit import benjamini_hochberg, holm

P_VALUES = [0.04, 0.001, 0.03, 0.2, 0.012, 0.9]


@pytest.mark.parametrize("ours, method", [(holm, "holm"), (benjamini_hochberg, "fdr_bh")])
def test_matches_statsmodels(ours, method):
    assert ours(P_VALUES) == pytest.approx(multipletests(P_VALUES, method=method)[1])
