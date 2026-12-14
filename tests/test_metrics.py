import numpy as np
from scipy.stats import chi2

from evaluation.metrics import chi2_mean_interval, quad_form, summarize_errors


def test_chi2_interval_brackets_dof_and_shrinks():
    lo1, hi1 = chi2_mean_interval(10, 2.0)
    lo2, hi2 = chi2_mean_interval(1000, 2.0)
    assert lo1 < 2.0 < hi1 and lo2 < 2.0 < hi2 and (hi2 - lo2) < (hi1 - lo1)
    assert np.isnan(chi2_mean_interval(0, 2.0)[0])


def test_quad_form_matches_chi2_statistics():
    rng = np.random.default_rng(0)
    C = np.array([[4.0, 1.5], [1.5, 1.0]])
    e = rng.multivariate_normal([0, 0], C, size=20000)
    q = quad_form(e, np.broadcast_to(C, (20000, 2, 2)))
    assert abs(q.mean() - 2.0) < 0.06 and abs(np.mean(q <= chi2.ppf(0.95, 2)) - 0.95) < 0.01
    assert np.isnan(quad_form(np.array([[1.0, np.nan]]), C[None])[0])


def test_summarize_errors_ignores_nan():
    s = summarize_errors(np.array([1.0, 3.0, np.nan]))
    assert s["n"] == 2 and s["mean"] == 2.0 and np.isclose(s["rmse"], np.sqrt(5.0))
