from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import chi2

from .io_schema import MeasurementENU
from .models import (CTRV, CAParams, ConstantAcceleration, ConstantVelocity, CTRVParams, CVParams, MotionModel, POS_ROWS,
                     VEL_ROWS)

_CHI2_CACHE: Dict[Tuple[float, int], float] = {}


def chi2_gate(prob: float, dof: int) -> float:
    key = (prob, dof)
    if key not in _CHI2_CACHE:
        _CHI2_CACHE[key] = float(chi2.ppf(prob, dof))
    return _CHI2_CACHE[key]


@dataclass(frozen=True)
class EKFConfig:
    lag_s: float = 2.0                     # Out-of-sequence replay buffer horizon; older measurements are dropped
    max_step_s: float = 0.5                # Subdivide propagation intervals longer than this step
    gate_prob: float = 0.999               # Chi-squared Mahalanobis gating probability
    max_consecutive_rejects: int = 10      # Reinitialize filter after this many consecutive gated updates
    default_sigma_pos_m: float = 10.0      # Fallback position std when absent from measurement
    default_sigma_vel_mps: float = 2.0
    r_pos_scale: float = 1.0               # Multiplicative scale factor on reported position variance
    r_vel_scale: float = 1.0
    r_pos_floor_m: float = 0.0             # Additive variance floor (in quadrature) for unmodeled slow bias
    r_vel_floor_mps: float = 0.0
    use_velocity: bool = True
    min_init_dt_s: float = 0.3             # Minimum gap between two position-only fixes to finite-difference velocity
    max_init_dt_s: float = 3.0             # Maximum gap between two position-only fixes for initialization


@dataclass(frozen=True)
class AltitudeConfig:
    sigma_a_up_mps2: float = 0.3           # Vertical white acceleration noise std (1-sigma of delta_vU after 1 s)
    default_sigma_up_m: float = 5.0
    default_sigma_vup_mps: float = 1.0
    init_sigma_vup_mps: float = 2.0
    prior_sigma_up_m: float = 10.0         # Reported sigma before any altitude measurement arrives
    gate_prob: float = 0.999
    lag_s: float = 2.0
    max_consecutive_rejects: int = 10
    use_velocity: bool = True


@dataclass(frozen=True)
class AutoConfig:
    """Automatic model-selection bank (`model="auto"`): runs one EKF per motion model in parallel.

    Updates mode probabilities via Markov transition (Pi_ii = exp(-dt / tau_switch_s)) and clipped
    measurement likelihoods without state mixing. Switches active model with hysteresis.
    """

    models: Tuple[str, ...] = ("cv", "ca", "ctrv")
    # Tighter per-mode process noise inside the bank so likelihoods discriminate maneuvers from cruise
    cv: CVParams = field(default_factory=lambda: CVParams(sigma_a_mps2=0.3))
    ca: CAParams = field(default_factory=lambda: CAParams(sigma_j_mps3=2.0))
    ctrv: CTRVParams = field(default_factory=lambda: CTRVParams(sigma_a_mps2=0.3, sigma_alpha_rad_s2=0.05))
    tau_switch_s: float = 5.0
    hysteresis: float = 0.2
    prob_floor: float = 1e-4

    def __post_init__(self) -> None:
        if len(self.models) < 2 or len(set(self.models)) != len(self.models) or "auto" in self.models:
            raise ValueError("auto.models: requires >= 2 distinct models, excluding 'auto'")
        if not (self.tau_switch_s > 0 and 0 <= self.hysteresis < 1 and 0 < self.prob_floor < 0.1):
            raise ValueError("tau_switch_s > 0, hysteresis ∈ [0, 1), prob_floor ∈ (0, 0.1)")


@dataclass(frozen=True)
class TrackerConfig:
    model: str = "ctrv"                    # "cv" | "ca" | "ctrv" | "auto"
    ekf: EKFConfig = field(default_factory=EKFConfig)
    alt: AltitudeConfig = field(default_factory=AltitudeConfig)
    ctrv: CTRVParams = field(default_factory=CTRVParams)
    cv: CVParams = field(default_factory=CVParams)
    ca: CAParams = field(default_factory=CAParams)
    auto: AutoConfig = field(default_factory=AutoConfig)
    # Dedicated open-loop prediction noise parameters (None shares the filter's Q)
    pred_ctrv: Optional[CTRVParams] = field(default_factory=lambda: CTRVParams(
        sigma_a_mps2=3.0, sigma_alpha_rad_s2=0.10, sigma_start_mps2=3.0))
    pred_cv: Optional[CVParams] = field(default_factory=lambda: CVParams(sigma_a_mps2=3.0))
    pred_ca: Optional[CAParams] = field(default_factory=lambda: CAParams(sigma_j_mps3=1.0, tau_a_s=3.0))

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "TrackerConfig":
        d = dict(d or {})
        kw: Dict[str, Any] = {}
        types = {"ekf": EKFConfig, "alt": AltitudeConfig, "ctrv": CTRVParams, "cv": CVParams, "ca": CAParams,
                 "pred_ctrv": CTRVParams, "pred_cv": CVParams, "pred_ca": CAParams, "auto": AutoConfig}
        for f in fields(cls):
            if f.name not in d:
                continue
            v = d.pop(f.name)
            if f.name == "model":
                kw[f.name] = str(v).lower()
            elif v is not None and f.name == "auto":
                v = dict(v)
                if "models" in v:
                    v["models"] = tuple(str(x).lower() for x in v["models"])
                for k, typ in (("cv", CVParams), ("ca", CAParams), ("ctrv", CTRVParams)):
                    if isinstance(v.get(k), dict):
                        v[k] = typ(**v[k])
                kw[f.name] = AutoConfig(**v)
            elif v is not None:
                kw[f.name] = types[f.name](**v)
            elif f.name.startswith("pred_"):
                kw[f.name] = None                       # Explicit null: share filter Q for prediction
        if d:
            raise ValueError(f"unknown keys in TrackerConfig: {sorted(d)}")
        return cls(**kw)

    @classmethod
    def from_yaml(cls, path) -> "TrackerConfig":
        import yaml
        from pathlib import Path
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def make_model(self, name: Optional[str] = None, bank: bool = False) -> MotionModel:
        """Instantiate a motion model; bank=True uses AutoConfig process noise parameters."""
        name = name or self.model
        src = self.auto if bank else self
        if name == "cv":
            return ConstantVelocity(src.cv)
        if name == "ca":
            return ConstantAcceleration(src.ca)
        if name == "ctrv":
            return CTRV(src.ctrv)
        raise ValueError(f"unknown model: {name!r}" + (" (auto: use Tracker)" if name == "auto" else ""))

    def make_pred_model(self, name: Optional[str] = None) -> MotionModel:
        """Instantiate the open-loop prediction model with matching state layout and prediction Q."""
        name = name or self.model
        pred = {"cv": (ConstantVelocity, self.pred_cv), "ca": (ConstantAcceleration, self.pred_ca),
                "ctrv": (CTRV, self.pred_ctrv)}.get(name)
        if pred is not None and pred[1] is not None:
            return pred[0](pred[1])
        return self.make_model(name)


@dataclass
class UpdateInfo:
    """Diagnostics for one measurement update.
    status: updated | partial | gated | init | pending_init | reinit | too_old | empty | uninit.
    """

    t_s: float
    status: str
    oosm: bool = False
    dof: int = 0
    nis: Optional[float] = None            # Full-measurement NIS before gating
    nis_pos: Optional[float] = None        # Position-block NIS (dof 2) during partial gating fallback
    nis_vel: Optional[float] = None
    loglik: Optional[float] = None         # Clipped log-likelihood log N(nu; 0, S) for model selection
    used_pos: bool = False
    used_vel: bool = False
    n_replayed: int = 0


@dataclass
class _Rec:
    t: float
    meas: Any
    x: np.ndarray
    P: np.ndarray
    rej: int = 0                # Consecutive reject count after this measurement (restored on OOSM rollback)


class _FixedLagFilter:
    """Base fixed-lag filter managing timestamps, out-of-sequence replay, and reinitialization on rejects."""

    def __init__(self, lag_s: float, max_rejects: int) -> None:
        self.lag_s = lag_s
        self.max_rejects = max_rejects
        self.reset()

    def reset(self) -> None:
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.t: Optional[float] = None
        self._base: Optional[Tuple[float, np.ndarray, np.ndarray, int]] = None   # (t, x, P, rej) immediately before hist[0]
        self._hist: List[_Rec] = []
        self._rejects = 0
        self.n_too_old = 0
        self.n_oosm = 0
        self.n_gated = 0

    @property
    def initialized(self) -> bool:
        return self.x is not None

    def _propagate(self, x, P, dt):                    # pragma: no cover
        raise NotImplementedError

    def _correct(self, x, P, m, info: UpdateInfo):     # pragma: no cover
        raise NotImplementedError

    def _init_from(self, m):                           # pragma: no cover
        raise NotImplementedError

    def _meas_time(self, m) -> float:
        return m.t_meas_s

    def _needs_reinit(self, x, P, m) -> bool:
        return False

    def _set_initial(self, t, x, P) -> None:
        self.x, self.P, self.t = x, P, t
        self._base = (t, x.copy(), P.copy(), 0)
        self._hist = []
        self._rejects = 0

    def ingest(self, m) -> UpdateInfo:
        tm = self._meas_time(m)
        info = UpdateInfo(t_s=tm, status="uninit")
        if not self.initialized:
            res = self._init_from(m)
            if res is None:
                info.status = "pending_init" if getattr(self, "_pending", None) is not None else "uninit"
                return info
            self._set_initial(tm, *res)
            info.status = "init"
            return info

        if tm < self._base[0] - 1e-9:                  # Older than buffer base or initialization time
            self.n_too_old += 1
            info.status = "too_old"
            return info

        if tm >= self.t - 1e-9:                        # In-order measurement
            self._step(m, info)
            self._trim()
            return info

        # Out-of-sequence measurement: roll back to just before tm and replay subsequent measurements
        self.n_oosm += 1
        info.oosm = True
        i = bisect.bisect_right([r.t for r in self._hist], tm)
        t0, x0, P0, rej0 = (self._base if i == 0
                            else (self._hist[i - 1].t, self._hist[i - 1].x, self._hist[i - 1].P, self._hist[i - 1].rej))
        later = [r.meas for r in self._hist[i:]]
        self._hist = self._hist[:i]
        self.t, self.x, self.P, self._rejects = t0, x0.copy(), P0.copy(), rej0
        self._step(m, info)
        for mm in later:
            self._step(mm, UpdateInfo(t_s=self._meas_time(mm), status="uninit"), replay=True)
        info.n_replayed = len(later)
        self._trim()
        return info

    def _step(self, m, info: UpdateInfo, replay: bool = False) -> None:
        tm = self._meas_time(m)
        x, P = self._propagate(self.x, self.P, max(tm - self.t, 0.0))
        if self._needs_reinit(x, P, m):                 # Reinitialize when linearization has become degenerate
            res = self._init_from(m, force=True)
            if res is not None:
                self._set_initial(tm, *res)
                info.status = "reinit"
                return
        x, P = self._correct(x, P, m, info)
        used = info.used_pos or info.used_vel
        if info.status == "gated" and not replay:
            self.n_gated += 1
        self._rejects = 0 if used else self._rejects + 1
        if self._rejects >= self.max_rejects and info.status == "gated":
            res = self._init_from(m, force=True)
            if res is not None:
                self._set_initial(tm, *res)
                info.status = "reinit"
                return
        self.x, self.P, self.t = x, P, tm
        self._hist.append(_Rec(tm, m, x.copy(), P.copy(), self._rejects))

    def _trim(self) -> None:
        horizon = self.t - self.lag_s
        while self._hist and self._hist[0].t < horizon:
            r = self._hist.pop(0)
            self._base = (r.t, r.x, r.P, r.rej)

    def state_at(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return propagated (x, P) at t >= self.t without mutating filter state."""
        if not self.initialized:
            raise RuntimeError("filter not initialized")
        if t < self.t - 1e-9:
            raise ValueError(f"t={t} < estimate time {self.t}; backward extrapolation not supported")
        return self._propagate(self.x, self.P, max(t - self.t, 0.0))


class EKF(_FixedLagFilter):
    """2D Extended Kalman Filter for a MotionModel with full or partial z = [pE, pN, vE, vN] measurements."""

    def __init__(self, model: MotionModel, cfg: Optional[EKFConfig] = None) -> None:
        self.model = model
        self.cfg = cfg or EKFConfig()
        self._pending: Optional[MeasurementENU] = None
        super().__init__(self.cfg.lag_s, self.cfg.max_consecutive_rejects)

    def reset(self) -> None:
        super().reset()
        self._pending = None

    def _propagate(self, x, P, dt):
        if dt <= 0.0:
            return x.copy(), P.copy()
        n = max(int(math.ceil(dt / self.cfg.max_step_s - 1e-9)), 1)
        h = dt / n
        m = self.model
        x, P = x.copy(), P.copy()
        for _ in range(n):
            F = m.F(x, h)
            Q = m.Q(x, h)
            P = F @ P @ F.T + Q
            P = 0.5 * (P + P.T)
            x = m.normalize(m.f(x, h))
            P = m.regularize(x, P)
        return x, P

    def propagate(self, x: np.ndarray, P: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """Pure prediction step without mutating filter state."""
        return self._propagate(np.asarray(x, float), np.asarray(P, float), dt)

    def _needs_reinit(self, x, P, m: MeasurementENU) -> bool:
        return (self.model.is_degenerate(x, P) and m.pos_en is not None
                and self.cfg.use_velocity and m.vel_en is not None)

    def _R_pos(self, m: MeasurementENU) -> np.ndarray:
        c = self.cfg
        R = m.R_pos_en if m.R_pos_en is not None else np.eye(2) * c.default_sigma_pos_m ** 2
        return R * c.r_pos_scale + np.eye(2) * c.r_pos_floor_m ** 2

    def _R_vel(self, m: MeasurementENU) -> np.ndarray:
        c = self.cfg
        R = m.R_vel_en if m.R_vel_en is not None else np.eye(2) * c.default_sigma_vel_mps ** 2
        return R * c.r_vel_scale + np.eye(2) * c.r_vel_floor_mps ** 2

    def _init_from(self, m: MeasurementENU, force: bool = False):
        pos = m.pos_en
        vel = m.vel_en if self.cfg.use_velocity else None
        if pos is None:
            return None
        Rp = self._R_pos(m)
        prior = (self.x, self.P) if force and self.x is not None else None
        if vel is not None:
            return self.model.initial_state(pos, vel, Rp, self._R_vel(m), prior)
        if force:                                       # Forced reinit with position only
            return self.model.initial_state(pos, None, Rp, None, prior)
        # Position-only initialization: wait for a second fix to estimate velocity by finite difference
        if (self._pending is None or m.t_meas_s - self._pending.t_meas_s < 0
                or m.t_meas_s - self._pending.t_meas_s > self.cfg.max_init_dt_s):
            self._pending = m
            return None
        p0 = self._pending
        dt = m.t_meas_s - p0.t_meas_s
        if dt < self.cfg.min_init_dt_s:
            return None
        v = (np.asarray(pos) - np.asarray(p0.pos_en)) / dt
        Rv = (Rp + self._R_pos(p0)) / dt ** 2
        x, P = self.model.initial_state(pos, v, Rp, Rv)
        self._pending = None
        return x, P

    def _correct(self, x, P, m: MeasurementENU, info: UpdateInfo):
        blocks: List[Tuple[str, Tuple[int, ...], np.ndarray, np.ndarray]] = []
        if m.pos_en is not None:
            blocks.append(("pos", POS_ROWS, np.asarray(m.pos_en, float), self._R_pos(m)))
        if self.cfg.use_velocity and m.vel_en is not None:
            blocks.append(("vel", VEL_ROWS, np.asarray(m.vel_en, float), self._R_vel(m)))
        if not blocks:
            info.status = "empty"
            return x, P
        idx = [i for _, rows, _, _ in blocks for i in rows]
        z = np.concatenate([b[2] for b in blocks])
        R = np.zeros((len(idx), len(idx)))
        o = 0
        for _, rows, _, Rb in blocks:
            R[o:o + len(rows), o:o + len(rows)] = Rb
            o += len(rows)
        info.dof = len(idx)

        nu, S, H = self._innovation(x, P, idx, z, R)
        info.nis = float(nu @ np.linalg.solve(S, nu))
        gate = chi2_gate(self.cfg.gate_prob, len(idx))
        _, logdet = np.linalg.slogdet(2.0 * math.pi * S)
        info.loglik = -0.5 * (min(info.nis, gate) + float(logdet))
        if info.nis <= gate:
            info.status = "updated"
            info.used_pos = any(b[0] == "pos" for b in blocks)
            info.used_vel = any(b[0] == "vel" for b in blocks)
            return self._apply(x, P, nu, S, H, R)

        if len(blocks) == 1:
            info.status = "gated"
            return x, P
        # Joint gate failed: test position and velocity blocks independently
        used = False
        for name, rows, zb, Rb in blocks:
            idb = list(rows)
            nub, Sb, Hb = self._innovation(x, P, idb, zb, Rb)
            nisb = float(nub @ np.linalg.solve(Sb, nub))
            setattr(info, "nis_" + name, nisb)
            if nisb <= chi2_gate(self.cfg.gate_prob, 2):
                x, P = self._apply(x, P, nub, Sb, Hb, Rb)
                setattr(info, "used_" + name, True)
                used = True
        info.status = "partial" if used else "gated"
        return x, P

    def _innovation(self, x, P, idx, z, R):
        m = self.model
        H = m.H(x)[idx]
        nu = z - m.h(x)[idx]
        S = H @ P @ H.T + R
        return nu, 0.5 * (S + S.T), H

    def _apply(self, x, P, nu, S, H, R):
        K = np.linalg.solve(S, H @ P).T                 # K = P H^T S^-1 (P symmetric)
        x = self.model.normalize(x + K @ nu)
        A = np.eye(P.shape[0]) - K @ H
        P = A @ P @ A.T + K @ R @ K.T                   # Joseph form
        return x, self.model.regularize(x, 0.5 * (P + P.T))

    def pos_vel(self, x: np.ndarray, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (z = h(x), Pz = H P H^T) for z = [pE, pN, vE, vN]."""
        H = self.model.H(x)
        return self.model.h(x), H @ P @ H.T


class AltitudeFilter(_FixedLagFilter):
    """Linear 1D constant-velocity Kalman filter for [U, vU] with independent scalar chi^2(1) gating."""

    def __init__(self, cfg: Optional[AltitudeConfig] = None) -> None:
        self.cfg = cfg or AltitudeConfig()
        super().__init__(self.cfg.lag_s, self.cfg.max_consecutive_rejects)

    def _propagate(self, x, P, dt):
        if dt <= 0.0:
            return x.copy(), P.copy()
        q = self.cfg.sigma_a_up_mps2 ** 2
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0], [dt ** 2 / 2.0, dt]])
        return F @ x, 0.5 * ((F @ P @ F.T + Q) + (F @ P @ F.T + Q).T)

    def _init_from(self, m: MeasurementENU, force: bool = False):
        if m.up is None:
            return None
        c = self.cfg
        su = m.sigma_up if m.sigma_up is not None else c.default_sigma_up_m
        if c.use_velocity and m.vel_up is not None:
            sv = m.sigma_vel_up if m.sigma_vel_up is not None else c.default_sigma_vup_mps
            return np.array([m.up, m.vel_up]), np.diag([su ** 2, sv ** 2])
        return np.array([m.up, 0.0]), np.diag([su ** 2, c.init_sigma_vup_mps ** 2])

    def _correct(self, x, P, m: MeasurementENU, info: UpdateInfo):
        c = self.cfg
        obs = []
        if m.up is not None:
            obs.append((0, m.up, m.sigma_up if m.sigma_up is not None else c.default_sigma_up_m))
        if c.use_velocity and m.vel_up is not None:
            obs.append((1, m.vel_up, m.sigma_vel_up if m.sigma_vel_up is not None else c.default_sigma_vup_mps))
        if not obs:
            info.status = "empty"
            return x, P
        used = 0
        x, P = x.copy(), P.copy()
        for i, zi, sig in obs:
            nu = zi - x[i]
            s = P[i, i] + sig ** 2
            nis = nu * nu / s
            info.dof += 1
            info.nis = nis if info.nis is None else info.nis + nis
            if nis <= chi2_gate(c.gate_prob, 1):
                k = P[:, i] / s
                x = x + k * nu
                P = P - np.outer(k, P[i, :])
                P[i, i] = max(P[i, i], 0.0)
                P = 0.5 * (P + P.T)
                used += 1
        info.used_pos = used > 0
        info.status = "updated" if used == len(obs) else ("partial" if used else "gated")
        return x, P


class Tracker:
    """Combines horizontal EKF (single model or auto bank) with the 1D AltitudeFilter."""

    def __init__(self, cfg: Optional[TrackerConfig] = None, clock: Optional[str] = None) -> None:
        self.cfg = cfg or TrackerConfig()
        names = self.cfg.auto.models if self.cfg.model == "auto" else (self.cfg.model,)
        self.bank: Dict[str, EKF] = {k: EKF(self.cfg.make_model(k, bank=self.cfg.model == "auto"), self.cfg.ekf)
                                     for k in names}
        self._pred_models: Dict[str, MotionModel] = {k: self.cfg.make_pred_model(k) for k in names}
        self.alt = AltitudeFilter(self.cfg.alt)
        self.clock = clock                                  # Latched on first measurement if None; mismatches raise
        self._reset_modes()

    @property
    def auto(self) -> bool:
        return self.cfg.model == "auto"

    def _reset_modes(self) -> None:
        names = list(self.bank)
        self.mode_probs: Dict[str, float] = {k: 1.0 / len(names) for k in names}
        self._t_mode: Optional[float] = None
        self.n_switches = 0
        self._activate(names[0])                            # Start in the simplest configured model

    def _activate(self, name: str) -> None:
        self.active_model = name
        self.ekf = self.bank[name]
        self.model = self.ekf.model
        self.pred_model = self._pred_models[name]

    def reset(self) -> None:
        for e in self.bank.values():
            e.reset()
        self.alt.reset()
        self._reset_modes()

    @property
    def initialized(self) -> bool:
        return self.ekf.initialized

    @property
    def t(self) -> Optional[float]:
        """Timestamp of the active horizontal EKF estimate."""
        return self.ekf.t

    def update(self, m: MeasurementENU) -> UpdateInfo:
        """Ingest one ENU measurement (in-order or out-of-sequence) and return horizontal EKF diagnostics."""
        if self.clock is None:
            self.clock = m.clock
        elif m.clock != self.clock:
            raise ValueError(f"measurement clock={m.clock!r} differs from tracker clock={self.clock!r}; cannot mix time scales")
        if m.up is not None or m.vel_up is not None:
            self.alt.ingest(m)
        if m.pos_en is None and m.vel_en is None:
            return UpdateInfo(t_s=m.t_meas_s, status="empty")
        if not self.auto:
            return self.ekf.ingest(m)
        infos = {k: e.ingest(m) for k, e in self.bank.items()}
        self._update_modes(m.t_meas_s, infos)
        return infos[self.active_model]

    def _update_modes(self, t: float, infos: Dict[str, UpdateInfo]) -> None:
        ac = self.cfg.auto
        names = list(self.bank)
        mu = np.array([self.mode_probs[k] for k in names])
        if self._t_mode is not None and t > self._t_mode:
            stay = math.exp(-(t - self._t_mode) / ac.tau_switch_s)
            n = len(names)
            mu = stay * mu + (1.0 - stay) * (1.0 - mu) / (n - 1)        # Markov transition with uniform off-diagonals
        self._t_mode = t if self._t_mode is None else max(self._t_mode, t)
        ll = [infos[k].loglik for k in names]
        if all(v is not None for v in ll) and len({infos[k].dof for k in names}) == 1:
            ll = np.array(ll)
            mu = mu * np.exp(ll - ll.max())
        mu = np.maximum(mu / mu.sum(), ac.prob_floor)
        mu /= mu.sum()
        self.mode_probs = {k: float(v) for k, v in zip(names, mu)}
        # Prefer the simplest base model unless a higher-order model's extra state is statistically significant
        ok = [k == names[0] or (self.bank[k].initialized and self.bank[k].model.significant(self.bank[k].x, self.bank[k].P))
              for k in names]
        cand = [k for k, g in zip(names, ok) if g]
        best = max(cand, key=lambda k: self.mode_probs[k])
        cur_ok = dict(zip(names, ok))[self.active_model]
        if best != self.active_model and self.bank[best].initialized and (
                not cur_ok or self.mode_probs[best] >= self.mode_probs[self.active_model] + ac.hysteresis):
            self._activate(best)
            self.n_switches += 1

    def update_measurement(self, meas, frame) -> UpdateInfo:
        """Convert a geodetic/NED Measurement to ENU and update the tracker."""
        return self.update(meas.to_enu(frame))
