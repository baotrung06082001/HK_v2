from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .geo import wrap_pi

Z_DIM = 4                    # z = [pE, pN, vE, vN]
POS_ROWS = (0, 1)
VEL_ROWS = (2, 3)


class MotionModel(ABC):
    """Base 2D motion model interface. Horizontal position (pE, pN) is always at state indices 0 and 1."""

    name: str = "base"
    state_names: Tuple[str, ...] = ()
    angle_indices: Tuple[int, ...] = ()          # Angular state indices wrapped on subtraction / normalization

    @property
    def n(self) -> int:
        return len(self.state_names)

    @abstractmethod
    def f(self, x: np.ndarray, dt: float) -> np.ndarray: ...

    @abstractmethod
    def F(self, x: np.ndarray, dt: float) -> np.ndarray: ...

    @abstractmethod
    def Q(self, x: np.ndarray, dt: float) -> np.ndarray: ...

    @abstractmethod
    def h(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def H(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def initial_state(
        self,
        pos_en: np.ndarray,
        vel_en: Optional[np.ndarray],
        R_pos: np.ndarray,
        R_vel: Optional[np.ndarray],
        prior: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build (x0, P0) from position [E, N] (required), optional velocity [vE, vN], and 2x2 covariances.
        When reinitializing, `prior` = previous (x, P) to preserve unobservable states (e.g., stopped heading)."""

    def normalize(self, x: np.ndarray) -> np.ndarray:
        x = np.array(x, dtype=float, copy=True)
        for i in self.angle_indices:
            x[i] = wrap_pi(x[i])
        return x

    def residual(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
        for i in self.angle_indices:
            d[i] = wrap_pi(d[i])
        return d

    def heading(self, x: np.ndarray) -> Optional[float]:
        """Return ENU heading psi [rad] if defined by the state, else None."""
        return None

    def regularize(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Optionally adjust covariance P after each predict/update step (default: unchanged)."""
        return P

    def significant(self, x: np.ndarray, P: np.ndarray) -> bool:
        """True if higher-order dynamics beyond CV (e.g., CTRV omega, CA along-track accel) are statistically significant."""
        return True

    def prediction_start(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Initial state for open-loop prediction; subclasses may shrink noisy higher-order states toward zero."""
        return x

    def is_degenerate(self, x: np.ndarray, P: np.ndarray) -> bool:
        """True if linearization around x is no longer valid (e.g., heading uncertainty too large) and EKF should reinit."""
        return False


def shrink_factor(d2: float, d_lo: float = 1.0, d_hi: float = 2.5) -> float:
    """Smoothstep shrinkage by Mahalanobis SNR d = sqrt(d2): 0 for d <= d_lo, 1 for d >= d_hi."""
    if not d2 > 0:
        return 0.0
    u = min(max((math.sqrt(d2) - d_lo) / (d_hi - d_lo), 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


@dataclass(frozen=True)
class CVParams:
    sigma_a_mps2: float = 3.0          # White acceleration noise density sigma_a (1-sigma of delta_v after 1 s)
    init_sigma_vel_mps: float = 10.0   # Initial velocity std when first measurement has no velocity

    def __post_init__(self) -> None:
        if not self.sigma_a_mps2 > 0.0:
            raise ValueError("sigma_a_mps2 must be > 0")


class ConstantVelocity(MotionModel):
    """2D constant-velocity model x = [pE, pN, vE, vN] with continuous white-noise acceleration (CWNA)."""

    name = "CV"
    state_names = ("pE", "pN", "vE", "vN")

    def __init__(self, params: Optional[CVParams] = None) -> None:
        self.p = params or CVParams()

    def f(self, x, dt):
        x = np.asarray(x, dtype=float)
        return np.array([x[0] + x[2] * dt, x[1] + x[3] * dt, x[2], x[3]])

    def F(self, x, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        return F

    def Q(self, x, dt):
        q = self.p.sigma_a_mps2 ** 2
        Q = np.zeros((4, 4))
        for a, b in ((0, 2), (1, 3)):
            Q[a, a] = q * dt ** 3 / 3.0
            Q[a, b] = Q[b, a] = q * dt ** 2 / 2.0
            Q[b, b] = q * dt
        return Q

    def h(self, x):
        return np.asarray(x, dtype=float).copy()

    def H(self, x):
        return np.eye(4)

    def initial_state(self, pos_en, vel_en, R_pos, R_vel, prior=None):
        P = np.zeros((4, 4))
        P[:2, :2] = R_pos
        if vel_en is None or R_vel is None:
            x = np.array([pos_en[0], pos_en[1], 0.0, 0.0])
            P[2, 2] = P[3, 3] = self.p.init_sigma_vel_mps ** 2
        else:
            x = np.array([pos_en[0], pos_en[1], vel_en[0], vel_en[1]])
            P[2:, 2:] = R_vel
        return x, P

    def heading(self, x):
        v = math.hypot(x[2], x[3])
        return float(math.atan2(x[3], x[2])) if v > 0.5 else None


@dataclass(frozen=True)
class CAParams:
    """Parameters for constant-acceleration / Singer model: p_dot = v, v_dot = a, a_dot = -a / tau_a + w.
    tau_a = None gives pure CA (white jerk); finite tau_a gives exponentially decaying acceleration."""

    sigma_j_mps3: float = 1.0            # White jerk noise density sigma_j (1-sigma of delta_a after 1 s)
    tau_a_s: Optional[float] = None
    init_sigma_acc_mps2: float = 2.0
    init_sigma_vel_mps: float = 10.0
    # Lower significance threshold for along-track acceleration (does not induce lateral sway)
    significance_z: float = 1.0
    shrink_d_lo: float = 0.5
    shrink_d_hi: float = 1.5

    def __post_init__(self) -> None:
        if not self.sigma_j_mps3 > 0.0:
            raise ValueError("sigma_j_mps3 must be > 0")
        if self.tau_a_s is not None and not self.tau_a_s > 0.0:
            raise ValueError("tau_a_s must be > 0 or None")


class ConstantAcceleration(MotionModel):
    """2D constant-acceleration / Singer model x = [pE, pN, vE, vN, aE, aN] with exact Van Loan discretization."""

    name = "CA"
    state_names = ("pE", "pN", "vE", "vN", "aE", "aN")

    def __init__(self, params: Optional[CAParams] = None) -> None:
        self.p = params or CAParams()
        self._cache: dict = {}

    def _axis(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact 3x3 (F1, Q1) blocks for a single [p, v, a] axis via matrix exponential."""
        key = round(float(dt), 12)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        from scipy.linalg import expm
        alpha = 0.0 if self.p.tau_a_s is None else 1.0 / self.p.tau_a_s
        A = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -alpha]])
        Gq = np.zeros((3, 3))
        Gq[2, 2] = self.p.sigma_j_mps3 ** 2
        M = np.zeros((6, 6))
        M[:3, :3], M[:3, 3:], M[3:, 3:] = -A, Gq, A.T
        E = expm(M * dt)
        F1 = E[3:, 3:].T
        Q1 = F1 @ E[:3, 3:]
        Q1 = 0.5 * (Q1 + Q1.T)
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[key] = (F1, Q1)
        return F1, Q1

    @staticmethod
    def _expand(B: np.ndarray) -> np.ndarray:
        """Expand a 3x3 single-axis [p, v, a] block to 6x6 [pE, pN, vE, vN, aE, aN]."""
        out = np.zeros((6, 6))
        for ax in (0, 1):
            idx = [ax, 2 + ax, 4 + ax]
            out[np.ix_(idx, idx)] = B
        return out

    def f(self, x, dt):
        return self.F(x, dt) @ np.asarray(x, dtype=float)

    def F(self, x, dt):
        return self._expand(self._axis(dt)[0])

    def Q(self, x, dt):
        return self._expand(self._axis(dt)[1])

    def h(self, x):
        return np.asarray(x, dtype=float)[:4].copy()

    def H(self, x):
        return np.eye(4, 6)

    def initial_state(self, pos_en, vel_en, R_pos, R_vel, prior=None):
        P = np.zeros((6, 6))
        P[:2, :2] = R_pos
        P[4, 4] = P[5, 5] = self.p.init_sigma_acc_mps2 ** 2
        if vel_en is None or R_vel is None:
            x = np.array([pos_en[0], pos_en[1], 0.0, 0.0, 0.0, 0.0])
            P[2, 2] = P[3, 3] = self.p.init_sigma_vel_mps ** 2
        else:
            x = np.array([pos_en[0], pos_en[1], vel_en[0], vel_en[1], 0.0, 0.0])
            P[2:4, 2:4] = R_vel
        return x, P

    def heading(self, x):
        return float(math.atan2(x[3], x[2])) if math.hypot(x[2], x[3]) > 0.5 else None

    def _along(self, x, P):
        """Return (unit_vel, a_along, var_along) for acceleration along velocity; lateral turns are left to CTRV."""
        v = np.asarray(x[2:4], float)
        sp = float(np.hypot(*v))
        if sp < 0.5:
            return None, 0.0, 0.0
        u = v / sp
        return u, float(u @ np.asarray(x[4:6], float)), float(u @ P[4:6, 4:6] @ u)

    def significant(self, x, P):
        u, al, var = self._along(x, P)
        return u is not None and var > 0 and al * al / var > self.p.significance_z ** 2

    def prediction_start(self, x, P):
        x = np.array(x, dtype=float, copy=True)
        u, al, var = self._along(x, P)
        x[4:6] = 0.0 if u is None or var <= 0 else shrink_factor(al * al / var, self.p.shrink_d_lo, self.p.shrink_d_hi) * al * u
        return x


@dataclass(frozen=True)
class CTRVParams:
    """Parameters for the Constant Turn Rate and Velocity (CTRV) model."""

    sigma_a_mps2: float = 1.5            # Longitudinal white acceleration noise std (1-sigma of delta_v after 1 s)
    sigma_alpha_rad_s2: float = 0.02     # Angular acceleration noise std (1-sigma of delta_omega after 1 s)
    sigma_psi_stop_rad: float = 0.05     # Heading random-walk std rate [rad/sqrt(s)] while v < v_freeze_mps
    v_freeze_mps: float = 0.5            # Speed threshold below which heading is treated as unobservable
    sigma_start_mps2: float = 0.0        # Optional isotropic start-up position noise std when v < v_freeze_mps
    tau_omega_s: Optional[float] = None  # None = pure CTRV; positive = exponential turn-rate decay exp(-dt/tau)
    init_sigma_omega_rad_s: float = 0.1
    init_sigma_v_unknown_mps: float = 10.0
    init_sigma_psi_unknown_rad: float = math.pi
    reinit_sigma_psi_rad: float = 1.0    # Reinitialize EKF if moving heading std exceeds this threshold
    theta_series_eps: float = 1e-4       # Taylor expansion threshold for |omega * dt / 2| -> 0
    # Higher significance threshold so noisy turn-rate estimates do not extrapolate into false arcs
    significance_z: float = 2.5
    shrink_d_lo: float = 1.0
    shrink_d_hi: float = 2.5

    def __post_init__(self) -> None:
        for name in ("sigma_a_mps2", "sigma_alpha_rad_s2", "sigma_psi_stop_rad", "v_freeze_mps"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0")
        if self.tau_omega_s is not None and not self.tau_omega_s > 0.0:
            raise ValueError("tau_omega_s must be > 0 or None")


def _sinc_terms(theta: float, eps: float) -> Tuple[float, float]:
    """Compute S(theta) = sin(theta)/theta and S'(theta) smoothly around theta = 0."""
    if abs(theta) < eps:
        t2 = theta * theta
        return 1.0 - t2 / 6.0 + t2 * t2 / 120.0, -theta / 3.0 + theta * t2 / 30.0
    s = math.sin(theta)
    return s / theta, (theta * math.cos(theta) - s) / (theta * theta)


class CTRV(MotionModel):
    """Constant Turn Rate and Velocity model x = [pE, pN, v, psi, omega] with v >= 0.

    Propagates exact circular arcs (smooth as omega -> 0) with optional exponential turn-rate decay tau_omega_s.
    When v < v_freeze_mps, heading is frozen, omega resets to 0, H's heading column is zeroed to prevent
    velocity noise from spinning psi, and cross-covariances with psi are cleared in regularize().
    """

    name = "CTRV"
    state_names = ("pE", "pN", "v", "psi", "omega")
    angle_indices = (3,)

    def __init__(self, params: Optional[CTRVParams] = None) -> None:
        self.p = params or CTRVParams()

    def _decay(self, dt: float) -> Tuple[float, float]:
        """Return (lambda, g) for exponential omega decay and integrated heading factor."""
        tau = self.p.tau_omega_s
        if tau is None:
            return 1.0, 1.0
        a = dt / tau
        lam = math.exp(-a)
        g = 1.0 - 0.5 * a + a * a / 6.0 if a < 1e-4 else -math.expm1(-a) / a
        return lam, g

    def is_frozen(self, x: np.ndarray) -> bool:
        return abs(x[2]) < self.p.v_freeze_mps

    def f(self, x, dt):
        pE, pN, v, psi, om = (float(a) for a in x)
        if self.is_frozen(x):
            c, s = math.cos(psi), math.sin(psi)
            return np.array([pE + v * dt * c, pN + v * dt * s, v, psi, 0.0])
        lam, g = self._decay(dt)
        theta = 0.5 * om * dt * g
        S, _ = _sinc_terms(theta, self.p.theta_series_eps)
        phi = psi + theta
        return np.array([
            pE + v * dt * S * math.cos(phi),
            pN + v * dt * S * math.sin(phi),
            v,
            float(wrap_pi(psi + 2.0 * theta)),
            lam * om,
        ])

    def F(self, x, dt):
        pE, pN, v, psi, om = (float(a) for a in x)
        F = np.eye(5)
        if self.is_frozen(x):
            c, s = math.cos(psi), math.sin(psi)
            F[0, 2], F[0, 3] = dt * c, -v * dt * s
            F[1, 2], F[1, 3] = dt * s, v * dt * c
            F[4, 4] = 0.0
            return F
        lam, g = self._decay(dt)
        theta = 0.5 * om * dt * g
        S, dS = _sinc_terms(theta, self.p.theta_series_eps)
        phi = psi + theta
        c, s = math.cos(phi), math.sin(phi)
        dth = 0.5 * dt * g                                  # d(theta)/d(omega)
        F[0, 2], F[0, 3], F[0, 4] = dt * S * c, -v * dt * S * s, v * dt * dth * (dS * c - S * s)
        F[1, 2], F[1, 3], F[1, 4] = dt * S * s, v * dt * S * c, v * dt * dth * (dS * s + S * c)
        F[3, 4] = dt * g
        F[4, 4] = lam
        return F

    def Q(self, x, dt):
        v, psi = abs(float(x[2])), float(x[3])
        c, s = math.cos(psi), math.sin(psi)
        e = np.array([c, s])
        n = np.array([-s, c])
        qa = self.p.sigma_a_mps2 ** 2
        Q = np.zeros((5, 5))
        Q[:2, :2] += qa * dt ** 3 / 3.0 * np.outer(e, e)
        Q[:2, 2] += qa * dt ** 2 / 2.0 * e
        Q[2, :2] += qa * dt ** 2 / 2.0 * e
        Q[2, 2] += qa * dt
        if self.is_frozen(x):
            Q[3, 3] += self.p.sigma_psi_stop_rad ** 2 * dt
            # Reset omega variance to its prior while stopped so the filter can respond when motion resumes
            Q[4, 4] += self.p.init_sigma_omega_rad_s ** 2
            Q[0, 0] += self.p.sigma_start_mps2 ** 2 * dt ** 3 / 3.0
            Q[1, 1] += self.p.sigma_start_mps2 ** 2 * dt ** 3 / 3.0
            return Q
        qal = self.p.sigma_alpha_rad_s2 ** 2
        Q[:2, :2] += qal * v * v * dt ** 5 / 20.0 * np.outer(n, n)
        Q[:2, 3] += qal * v * dt ** 4 / 8.0 * n
        Q[3, :2] += qal * v * dt ** 4 / 8.0 * n
        Q[:2, 4] += qal * v * dt ** 3 / 6.0 * n
        Q[4, :2] += qal * v * dt ** 3 / 6.0 * n
        Q[3, 3] += qal * dt ** 3 / 3.0
        Q[3, 4] += qal * dt ** 2 / 2.0
        Q[4, 3] += qal * dt ** 2 / 2.0
        Q[4, 4] += qal * dt
        return Q

    def h(self, x):
        pE, pN, v, psi = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        return np.array([pE, pN, v * math.cos(psi), v * math.sin(psi)])

    def H(self, x):
        v, psi = float(x[2]), float(x[3])
        c, s = math.cos(psi), math.sin(psi)
        H = np.zeros((4, 5))
        H[0, 0] = H[1, 1] = 1.0
        H[2, 2], H[3, 2] = c, s
        if not self.is_frozen(x):
            H[2, 3], H[3, 3] = -v * s, v * c
        return H

    def initial_state(self, pos_en, vel_en, R_pos, R_vel, prior=None):
        p = self.p
        P = np.zeros((5, 5))
        P[:2, :2] = R_pos
        P[4, 4] = p.init_sigma_omega_rad_s ** 2
        if vel_en is None or R_vel is None:
            x = np.array([pos_en[0], pos_en[1], 0.0, 0.0, 0.0])
            P[2, 2] = p.init_sigma_v_unknown_mps ** 2
            P[3, 3] = p.init_sigma_psi_unknown_rad ** 2
            return x, P
        vE, vN = float(vel_en[0]), float(vel_en[1])
        v = math.hypot(vE, vN)
        x = np.array([pos_en[0], pos_en[1], v, math.atan2(vN, vE), 0.0])
        if v < max(p.v_freeze_mps, 1e-6):
            P[2, 2] = max(float(np.trace(R_vel)), 0.05 ** 2)
            if prior is not None:                       # Preserve previous heading when reinitializing while stopped
                x[3] = prior[0][3]
                P[3, 3] = min(max(float(prior[1][3, 3]), 0.1 ** 2), p.init_sigma_psi_unknown_rad ** 2)
            else:
                P[3, 3] = p.init_sigma_psi_unknown_rad ** 2
        else:
            # Propagate Cartesian velocity covariance to polar (v, psi)
            Jv = np.array([vE, vN]) / v
            Jp = np.array([-vN, vE]) / (v * v)
            P[2, 2] = max(float(Jv @ R_vel @ Jv), 0.05 ** 2)
            P[3, 3] = min(max(float(Jp @ R_vel @ Jp), 0.02 ** 2), p.init_sigma_psi_unknown_rad ** 2)
        return x, P

    def normalize(self, x):
        x = super().normalize(x)
        if x[2] < 0.0:
            x[2] = 0.0                      # Enforce non-negative ground speed
        return x

    def heading(self, x):
        return float(x[3])

    def regularize(self, x, P):
        """Zero out cross-covariances between unobservable heading psi and (pE, pN, v) while stopped
        (PSD-preserving block pinching) so position noise cannot cause heading drift."""
        if not self.is_frozen(x):
            return P
        P = P.copy()
        P[3, [0, 1, 2]] = 0.0
        P[[0, 1, 2], 3] = 0.0
        return P

    def is_degenerate(self, x, P):
        return (not self.is_frozen(x)) and P[3, 3] > self.p.reinit_sigma_psi_rad ** 2

    def _omega_d2(self, x, P) -> float:
        return float(x[4] ** 2 / P[4, 4]) if P[4, 4] > 0 else 0.0

    def significant(self, x, P):
        return (not self.is_frozen(x)) and self._omega_d2(x, P) > self.p.significance_z ** 2

    def prediction_start(self, x, P):
        x = np.array(x, dtype=float, copy=True)
        x[4] *= shrink_factor(self._omega_d2(x, P), self.p.shrink_d_lo, self.p.shrink_d_hi)
        return x
