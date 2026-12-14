from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .ekf import Tracker
from .geo import GeoFrame
from .io_schema import DT_S, N_ROWS, PredictionTable
from .models import MotionModel


@dataclass
class ENUPrediction:
    """Open-loop prediction in local ENU coordinates [m, m/s]. Each array has N rows and [E, N, U] columns."""

    t_ref_s: float
    t_s: np.ndarray                 # (N,)
    p_enu: np.ndarray               # (N, 3)
    v_enu: np.ndarray               # (N, 3)
    sigma_p_enu: np.ndarray         # (N, 3) marginal 1-sigma
    sigma_v_enu: np.ndarray         # (N, 3)
    cov_pv_en: np.ndarray           # (N, 4, 4) full covariance of [pE, pN, vE, vN]
    psi_rad: np.ndarray             # (N,) heading psi (NaN if undefined by model)
    model: str
    alt_valid: bool = True          # False if no altitude measurements yet (prior U = 0, large sigma)
    clock: str = "GPST"

    def __len__(self) -> int:
        return self.t_s.shape[0]

    def save_npz(self, path: Union[str, Path]) -> None:
        """Save full covariance and state arrays to NPZ (CSV only stores marginal sigmas)."""
        np.savez(path, t_ref_s=self.t_ref_s, t_s=self.t_s, p_enu=self.p_enu, v_enu=self.v_enu,
                 cov_pv_en=self.cov_pv_en, psi_rad=self.psi_rad, model=self.model, clock=self.clock)


class TrajectoryPredictor:
    """Generate open-loop trajectory predictions from an initialized Tracker without mutating its state."""

    def __init__(self, n_rows: int = N_ROWS, dt_s: float = DT_S,
                 bias_sigma_pos_m: float = 0.5, bias_sigma_vel_mps: float = 0.1,
                 v_max_mps: Optional[float] = 40.0) -> None:
        """Initialize predictor settings.

        bias_sigma_*: systematic error floor added in quadrature to output variances.
        v_max_mps: physical horizontal speed bound used to cap output covariance growth (None disables).
        """
        if n_rows < 1 or not dt_s > 0.0:
            raise ValueError("n_rows must be >= 1 and dt_s > 0")
        if v_max_mps is not None and not v_max_mps > 0.0:
            raise ValueError("v_max_mps must be > 0 or None")
        self.v_max_mps = v_max_mps
        self.n_rows = n_rows
        self.dt_s = dt_s
        self.bias_sigma_pos_m = bias_sigma_pos_m
        self.bias_sigma_vel_mps = bias_sigma_vel_mps

    def add_bias_floor(self, cov_pv: np.ndarray) -> np.ndarray:
        """Add diagonal systematic bias variance floor to (..., 4, 4) [pE, pN, vE, vN] covariance."""
        out = np.array(cov_pv, dtype=float, copy=True)
        out[..., 0, 0] += self.bias_sigma_pos_m ** 2
        out[..., 1, 1] += self.bias_sigma_pos_m ** 2
        out[..., 2, 2] += self.bias_sigma_vel_mps ** 2
        out[..., 3, 3] += self.bias_sigma_vel_mps ** 2
        return out

    @staticmethod
    def _shrink(C: np.ndarray, cap2: float) -> np.ndarray:
        """Return 2x2 congruence matrix T such that T C T^T caps eigenvalues at cap2 along C's eigenvectors."""
        lam, V = np.linalg.eigh(0.5 * (C + C.T))
        f = np.ones(2)
        big = lam > cap2
        f[big] = np.sqrt(cap2 / lam[big])
        return (V * f) @ V.T

    def cap_physical(self, cov_pv: np.ndarray, h_s: np.ndarray, P_pos0: np.ndarray) -> np.ndarray:
        """Cap horizontal [pE, pN, vE, vN] covariance eigenvalues by physical reach v_max * h via congruence T P T^T."""
        if self.v_max_mps is None:
            return cov_pv
        out = np.array(cov_pv, dtype=float, copy=True)
        lam0 = float(np.linalg.eigvalsh(0.5 * (P_pos0 + P_pos0.T)).max())
        cap_v2 = (0.5 * self.v_max_mps) ** 2
        for k in range(out.shape[0]):
            cap_p2 = lam0 + (0.5 * self.v_max_mps * h_s[k]) ** 2
            T = np.zeros((4, 4))
            T[:2, :2] = self._shrink(out[k, :2, :2], cap_p2)
            T[2:, 2:] = self._shrink(out[k, 2:, 2:], cap_v2)
            c = T @ out[k] @ T.T
            out[k] = 0.5 * (c + c.T)
        return out

    def predict_enu(self, tracker: Tracker, t_ref_s: Optional[float] = None,
                    model: Optional[MotionModel] = None) -> ENUPrediction:
        """Predict N future steps after t_ref (defaults to tracker.t; clamps earlier t_ref up to tracker.t)."""
        if not tracker.initialized:
            raise RuntimeError("tracker not initialized (insufficient measurements)")
        ekf = tracker.ekf
        model = model or tracker.pred_model              # Optional separate process-noise model for open-loop prediction
        t_ref = ekf.t if t_ref_s is None else max(float(t_ref_s), ekf.t)
        x, P = ekf.state_at(t_ref)
        x = model.prediction_start(x, P)                 # Shrink noisy turn-rate / acceleration estimates toward 0
        H0 = model.H(x)
        P_pos0 = (H0 @ P @ H0.T)[:2, :2]

        N, n = self.n_rows, self.dt_s
        t = t_ref + n * np.arange(1, N + 1)
        pv = np.empty((N, 4))
        cov = np.empty((N, 4, 4))
        psi = np.full(N, np.nan)
        for k in range(N):
            F = model.F(x, n)
            P = F @ P @ F.T + model.Q(x, n)
            P = 0.5 * (P + P.T)
            x = model.normalize(model.f(x, n))
            P = model.regularize(x, P)
            H = model.H(x)
            pv[k] = model.h(x)
            cov[k] = H @ P @ H.T
            hd = model.heading(x)
            if hd is not None:
                psi[k] = hd
        cov = self.cap_physical(0.5 * (cov + np.swapaxes(cov, 1, 2)), t - t_ref, P_pos0)
        cov = self.add_bias_floor(cov)

        # 1D altitude propagation; fall back to prior if uninitialized
        alt = tracker.alt
        if alt.initialized:
            U, vU, sU, svU = np.empty(N), np.empty(N), np.empty(N), np.empty(N)
            for k in range(N):
                tk = t[k]
                xk, Pk = alt.state_at(max(tk, alt.t))
                U[k], vU[k] = xk
                sU[k], svU[k] = np.sqrt(max(Pk[0, 0], 0.0)), np.sqrt(max(Pk[1, 1], 0.0))
            alt_valid = True
        else:
            ca = tracker.cfg.alt
            U, vU = np.zeros(N), np.zeros(N)
            sU, svU = np.full(N, ca.prior_sigma_up_m), np.full(N, ca.default_sigma_vup_mps)
            alt_valid = False

        sig_pv = np.sqrt(np.clip(np.diagonal(cov, axis1=1, axis2=2), 0.0, None))
        return ENUPrediction(
            t_ref_s=float(t_ref), t_s=t,
            p_enu=np.column_stack([pv[:, 0], pv[:, 1], U]),
            v_enu=np.column_stack([pv[:, 2], pv[:, 3], vU]),
            sigma_p_enu=np.column_stack([sig_pv[:, 0], sig_pv[:, 1], sU]),
            sigma_v_enu=np.column_stack([sig_pv[:, 2], sig_pv[:, 3], svU]),
            cov_pv_en=cov, psi_rad=psi, model=model.name, alt_valid=alt_valid, clock=tracker.clock or "GPST",
        )

    @staticmethod
    def to_table(pred: ENUPrediction, frame: GeoFrame) -> PredictionTable:
        return PredictionTable.from_enu(
            t_s=pred.t_s, p_enu=pred.p_enu, v_enu=pred.v_enu,
            sigma_p_enu=pred.sigma_p_enu, sigma_v_enu=pred.sigma_v_enu,
            frame=frame, t_ref_s=pred.t_ref_s, clock=pred.clock, model=pred.model,
        )

    def predict(self, tracker: Tracker, frame: GeoFrame, t_ref_s: Optional[float] = None) -> PredictionTable:
        """Predict a geodetic/NED PredictionTable from the tracker state."""
        return self.to_table(self.predict_enu(tracker, t_ref_s), frame)


def write_csv(table: PredictionTable, path: Union[str, Path]) -> None:
    """Write PredictionTable to CSV with `# key=value` metadata headers."""
    table.to_csv(path)
