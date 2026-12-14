from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.stats import chi2


def chi2_mean_interval(n_samples: int, dof_each: float, conf: float = 0.95) -> Tuple[float, float]:
    """Two-sided confidence interval for the mean of n_samples independent chi^2(dof_each) variables."""
    if n_samples <= 0:
        return float("nan"), float("nan")
    a = 0.5 * (1.0 - conf)
    d = n_samples * dof_each
    return float(chi2.ppf(a, d) / n_samples), float(chi2.ppf(1.0 - a, d) / n_samples)


def quad_form(err: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Compute e' Sigma^-1 e over batches: err (..., d), cov (..., d, d). Returns NaN for singular Sigma."""
    out = np.full(err.shape[:-1], np.nan)
    flat_e = err.reshape(-1, err.shape[-1])
    flat_c = cov.reshape(-1, *cov.shape[-2:])
    res = out.reshape(-1)
    for i in range(flat_e.shape[0]):
        e = flat_e[i]
        if not np.all(np.isfinite(e)):
            continue
        try:
            res[i] = float(e @ np.linalg.solve(flat_c[i], e))
        except np.linalg.LinAlgError:
            pass
    return res.reshape(out.shape)


def summarize_errors(e_pos: np.ndarray) -> Dict[str, float]:
    """Summarize position error magnitudes e_pos: (n,) in meters."""
    e = e_pos[np.isfinite(e_pos)]
    if e.size == 0:
        return {"n": 0, "mean": np.nan, "rmse": np.nan, "median": np.nan, "p90": np.nan}
    return {"n": int(e.size), "mean": float(e.mean()), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "median": float(np.median(e)), "p90": float(np.percentile(e, 90))}
