from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Deque, Optional, Tuple
from collections import deque

import numpy as np

ZOOM_DEFAULT = 0.10          # Initial slider position (10% of image height)
ZOOM_MIN_FRAC = 0.005        # Lower bound for 0% slider (0 would imply infinite distance)

# Status labels for telemetry and GUI
Z_IDLE, Z_WAIT, Z_NO_BBOX, Z_HOLD, Z_ADJUST, Z_LIMIT_MIN, Z_LIMIT_MAX = (
    "idle", "waiting for follow phase", "no bbox", "hold", "adjusting", "limited by d_min", "limited by d_max")


@dataclass(frozen=True)
class ZoomConfig:
    tol: float = 0.05            # Hold distance when |h_meas / h_target - 1| <= tol
    window_s: float = 3.0        # Median window duration for bbox size samples
    min_samples: int = 5         # Minimum number of bbox samples in the window
    max_age_s: float = 0.5       # Discard bbox samples older than this relative to t_now
    min_span_s: float = 1.5      # Samples must span at least this duration before adjusting
    dwell_s: float = 3.0         # Minimum wait between consecutive distance updates
    step_gain: float = 0.7       # Fractional step toward target distance per update
    d_max_m: float = 300.0


def offset_norm(dx: float, dy: float, h: float) -> float:
    return math.sqrt(dx * dx + dy * dy + h * h)


def scale_offset_horizontal(dx: float, dy: float, h: float, d_new: float, rho_min: float = 0.5) -> Tuple[float, float, float]:
    """Achieve 3D distance d_new by scaling horizontal offset (dx, dy) while keeping altitude h fixed."""
    rho = math.hypot(dx, dy)
    if rho <= 1e-9:
        raise ValueError("follow offset has no horizontal component: cannot determine scaling direction")
    k = math.sqrt(max(d_new * d_new - h * h, rho_min * rho_min)) / rho
    return dx * k, dy * k, h


def scale_offset(dx: float, dy: float, h: float, d_new: float) -> Tuple[float, float, float]:
    """Uniformly scale the offset vector to length d_new while preserving viewing direction."""
    n = offset_norm(dx, dy, h)
    if n <= 1e-9:
        raise ValueError("follow offset is zero: cannot determine scaling direction")
    k = d_new / n
    return dx * k, dy * k, h * k


@dataclass
class ZoomController:
    cfg: ZoomConfig = field(default_factory=ZoomConfig)
    target: Optional[float] = None             # Desired bbox height / image height; None disables control
    state: str = Z_IDLE
    h_meas: float = math.nan                   # Latest median bbox height fraction
    n_updates: int = 0
    t_last_update: float = -math.inf
    _samples: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=600))       # (t, diag / img_h)
    _aspect: Deque[float] = field(default_factory=lambda: deque(maxlen=3000))                     # h / diag

    def set_target(self, frac: Optional[float]) -> None:
        """Set target bbox height fraction in [0, 1], or None to disable. Clears buffered samples."""
        if frac is None or not math.isfinite(frac) or frac < 0:
            self.target = None
            self.state = Z_IDLE
        else:
            self.target = float(min(max(frac, ZOOM_MIN_FRAC), 1.0))
        self._samples.clear()

    def add_bbox(self, t_img: float, bbox, img_h: float, img_w: float = 0.0) -> None:
        """Record bbox [x1, y1, x2, y2] in px on an image of height img_h. Drops boxes touching image borders."""
        if bbox is None or not img_h or img_h <= 0:
            return
        if bbox[0] <= 1 or bbox[1] <= 1 or bbox[3] >= img_h - 1 or (img_w and bbox[2] >= img_w - 1):
            return
        w, h = float(bbox[2]) - float(bbox[0]), float(bbox[3]) - float(bbox[1])
        diag = math.hypot(w, h)
        if math.isfinite(diag) and h > 0:
            self._samples.append((float(t_img), diag / float(img_h)))
            self._aspect.append(h / diag)

    def _recent(self) -> np.ndarray:
        """Return bbox samples within window_s of the newest sample."""
        if not self._samples:
            return np.zeros(0)
        t_last = self._samples[-1][0]
        return np.array([h for t, h in self._samples if t >= t_last - self.cfg.window_s], float)

    def update(self, t_now: float, d_cmd: float, settled: bool, d_min: float,
               d_act: Optional[float] = None, K_px_m: Optional[float] = None, img_h: float = 0.0) -> Optional[float]:
        """Compute an updated follow distance [m], or None if no change is needed.

        When K_px_m (bbox diagonal * range from VisualCorrector) and img_h are provided, estimates
        expected bbox height at d_act as K * median(h/diag) / (d_act * img_h); otherwise uses the
        recent median bbox height.
        """
        d_act = d_cmd if d_act is None or not math.isfinite(d_act) else float(d_act)
        model = K_px_m is not None and K_px_m > 0 and img_h > 0 and len(self._aspect) >= self.cfg.min_samples
        if self.target is None:
            self.state = Z_IDLE
            return None
        if not settled:
            self.state = Z_WAIT if self.state in (Z_IDLE, Z_WAIT) else self.state
            self._samples.clear()                          # Only accumulate bbox samples once settled
            return None
        if t_now < self.t_last_update + self.cfg.dwell_s:
            return None
        if model:
            self.h_meas = float(K_px_m * np.median(self._aspect) / (max(d_act, 1e-3) * img_h))
        else:
            last_t = self._samples[-1][0] if self._samples else -math.inf
            if t_now - last_t > self.cfg.max_age_s:
                self.state = Z_NO_BBOX
                return None
            h = self._recent()
            if len(h) < self.cfg.min_samples or self._samples[-1][0] - min(
                    t for t, _ in self._samples if t >= self._samples[-1][0] - self.cfg.window_s) < self.cfg.min_span_s:
                return None
            self.h_meas = float(np.median(h) * np.median(self._aspect))      # Equivalent height fraction
        ratio = self.h_meas / self.target
        d_lo, d_hi = max(d_min, 1e-3), self.cfg.d_max_m
        if abs(ratio - 1.0) <= self.cfg.tol:
            self.state = Z_HOLD
            return None
        d_new = float(min(max(d_cmd + self.cfg.step_gain * d_act * (ratio - 1.0), d_lo), d_hi))
        if abs(d_new - d_cmd) <= 1e-3 * max(d_cmd, 1.0):   # Already at limit
            self.state = Z_LIMIT_MIN if ratio < 1.0 else Z_LIMIT_MAX
            return None
        self.state = Z_LIMIT_MIN if d_new <= d_lo + 1e-9 else Z_LIMIT_MAX if d_new >= d_hi - 1e-9 else Z_ADJUST
        self._samples.clear()
        self.n_updates += 1
        self.t_last_update = float(t_now)
        return d_new

    def status(self) -> dict:
        return dict(zoom_target=self.target, zoom_bbox=None if not math.isfinite(self.h_meas) else self.h_meas,
                    zoom_state=self.state, zoom_updates=self.n_updates)
