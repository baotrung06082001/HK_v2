from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .snapshot import FrameSnapshot, drone_speed_line, mission_lines, plan_visible

RED, ORANGE, BLUE, BLUE_LIGHT = "#d62728", "#ff8c00", "#1f6feb", "#8fb8ff"
K_LEVEL = {"1σ": 1.0, "2σ": 2.0, "95%": 2.4477}      # 2.4477 = sqrt(chi2.ppf(0.95, 2)); 1σ/2σ scale each axis
ELLIPSE_SECONDS = (5.0, 10.0, 20.0, 30.0, 60.0)       # Horizon marks for labeled ellipses (plus active horizon)
N_ELL = len(ELLIPSE_SECONDS) + 1
DRONE_MS = 24                      # Quadcopter marker size [pt]
SCALE_FRAC = 0.18                  # Target scalebar width as fraction of axes width (rounded to 1-2-5 * 10^k m)
LEGEND_ALPHA = 0.6


def drone_marker_path() -> Path:
    """Top-down quadcopter icon path in unit square (nose along +x): arms, rotor rings, body, and nose."""
    parts = []
    for ang in (45, 135, 225, 315):                                    # Diagonal arms
        arm = Affine2D().scale(0.62, 0.07).translate(0.31, 0.0).rotate_deg(ang)
        parts.append(arm.transform_path(Path.unit_rectangle().transformed(Affine2D().translate(-0.5, -0.5))))
    for ang in (45, 135, 225, 315):                                    # Hollow rotor rings
        c = 0.62 * np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        th = np.linspace(0.0, 2 * np.pi, 33)
        ring = np.vstack([c + 0.30 * np.column_stack([np.cos(th), np.sin(th)]),          # Outer ring (CCW)
                          c + 0.20 * np.column_stack([np.cos(th[::-1]), np.sin(th[::-1])])])   # Inner ring (CW) for cutout
        codes = [Path.MOVETO] + [Path.LINETO] * 31 + [Path.CLOSEPOLY]
        parts.append(Path(ring, codes + codes))
    parts.append(Path.unit_rectangle().transformed(Affine2D().translate(-0.5, -0.5).scale(0.36, 0.36)))   # Body
    parts.append(Path([(0.52, 0.0), (0.22, 0.16), (0.22, -0.16), (0.52, 0.0)],
                      [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]))                      # Nose (heading)
    return Path.make_compound_path(*parts)


DRONE_PATH = drone_marker_path()


def drone_marker(yaw_rad: float = 0.0) -> MarkerStyle:
    """Return a quadcopter MarkerStyle rotated to ENU yaw (rad)."""
    return MarkerStyle(DRONE_PATH, transform=Affine2D().rotate(yaw_rad))


def nice_length(x: float) -> float:
    """Return the largest 1, 2, or 5 * 10^k <= x (for x > 0)."""
    k = math.floor(math.log10(max(x, 1e-9)))
    for m in (5.0, 2.0, 1.0):
        if m * 10 ** k <= x:
            return m * 10 ** k
    return 10 ** k
MARGIN_PX = dict(left=66, left_latlon=92, right=8, top=8, bottom=42)   # Fixed axis margins in pixels
FIT_PAD, FIT_PAD_M, FIT_GROW, FIT_TOO_BIG = 1.04, 8.0, 1.05, 1.4       # Auto-fit padding, growth, and shrink threshold
VIEW_MODES = ("fit", "follow", "manual")

# Suppress benign matplotlib aspect-adjustment warnings when autoscale is disabled
logging.getLogger("matplotlib.axes._base").setLevel(logging.ERROR)


@dataclass
class ViewOptions:
    latlon: bool = False
    show_meas: bool = True
    show_gated: bool = True
    show_unc: bool = True
    show_compare: bool = False
    show_drone_hist: bool = True
    show_los: bool = True
    view_mode: str = "fit"
    follow_span_m: float = 150.0      # Half-window height in follow mode [m]
    arrow_lead_s: float = 3.0         # Velocity arrow length = v * lead
    unc_level: str = "1σ"            # Uncertainty ellipse/band level: "1σ" | "2σ" | "95%"
    show_shadow: bool = True          # 3D: floor projection shadows
    show_drop: bool = True            # 3D: vertical drop lines to floor
    z_exag: float = 0.0               # 3D: vertical exaggeration factor (0 = auto)
    unc_horizon_s: float = 10.0       # Max horizon for drawn uncertainty (sigma >= 30 s is km-scale)


class MapRenderer:
    def __init__(self, fig: Figure) -> None:
        self.fig = fig
        self.ax = ax = fig.add_subplot(111)
        self.opts = ViewOptions()
        self._styled_latlon = False
        self._geo: Optional[Tuple[float, float, float, float]] = None     # lat0, lon0, deg/m (N), deg/m (E)
        self._bg = None
        self._need_full = True
        self._snap: Optional[FrameSnapshot] = None
        self._has_truth = True
        self.last_draw_ms = 0.0
        th = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        self._circ = np.array([np.cos(th), np.sin(th)])        # (2, m) CCW unit circle

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_autoscale_on(False)
        ax.set_xlim(-80, 80)
        ax.set_ylim(-60, 60)
        ax.grid(True, alpha=0.3, lw=0.6)
        self._style_axes()

        # --- Animated artists in draw order (bottom to top) ---
        self._anim: List[Artist] = []
        # Uncertainty band: union of CCW ellipses as a single compound path (non-zero fill avoids alpha stacking)
        self.band = self._patch(PathPatch(Path(np.zeros((2, 2))), fc=ORANGE, ec="none", alpha=0.16, zorder=2))
        self.ells = [self._patch(Polygon(np.zeros((3, 2)), closed=True, fc="none", ec=ORANGE, alpha=0.9, lw=0.9,
                                         zorder=3)) for _ in range(N_ELL)]
        self.ell_txt = [self._art(ax.text(0, 0, "", fontsize=7, color="#b35f00", zorder=4, ha="left", va="bottom"))
                        for _ in range(N_ELL)]
        self.sc_meas, = self._line(ls="none", marker=".", ms=4, color="0.45", alpha=0.6, zorder=2)
        self.sc_gated, = self._line(ls="none", marker="x", ms=6, mew=1.4, color="#c2185b", zorder=5)
        self.ln_gtf, = self._line(color=RED, lw=1.3, alpha=0.4, zorder=4)
        self.seg_err = self._art(LineCollection([], colors="k", linewidths=0.9, linestyles=":", zorder=6))
        ax.add_collection(self.seg_err)
        self.pt_gt_h, = self._line(ls="none", marker="x", ms=7, mew=1.6, color=RED, zorder=7)
        self.ln_red, = self._line(color=RED, lw=2.0, ls="-", zorder=5)                   # True or estimated target path
        self.ln_pred, = self._line(color=ORANGE, lw=2.0, ls=(0, (6, 3)), zorder=6)       # Predicted path
        self.ln_flown, = self._line(color=BLUE_LIGHT, lw=1.3, zorder=5)
        self.ln_plan_fol, = self._line(color="#58a6ff", lw=1.8, zorder=7)
        self.ln_plan_app, = self._line(color=BLUE, lw=2.8, zorder=8)
        self.ln_plan_ext, = self._line(color="#58a6ff", lw=1.5, ls=(0, (4, 3)), zorder=7)   # Follow reference beyond plan horizon
        self.ln_los, = self._line(color="0.35", lw=0.8, ls=":", zorder=6)
        self.pt_start, = self._line(ls="none", marker="s", ms=6, mfc="none", mec=BLUE, mew=1.5, zorder=8)
        self.pt_truth, = self._line(ls="none", marker="o", ms=9, mfc=RED, mec="k", mew=0.8, zorder=9)
        self.pt_est, = self._line(ls="none", marker="D", ms=7, mfc=ORANGE, mec="k", mew=0.9, zorder=10)
        self.quiv = self._art(ax.quiver([0.0], [0.0], [0.0], [0.0], angles="xy", scale_units="xy", scale=1.0,
                                        width=0.005, color="k", zorder=10))
        self.pt_drone, = self._line(ls="none", marker=drone_marker(0.0), ms=DRONE_MS, mfc=BLUE, mec="#0b3d91", mew=0.7,
                                    zorder=12)
        # Status HUD is rendered in MapCanvas below the axes; keep hidden artist for backward compatibility.
        self.txt = ax.text(0.0, 0.0, "", transform=ax.transAxes, visible=False)
        self.hud_lines: List[str] = []
        # Dynamic scalebar (bottom-left) and static North arrow (top-right)
        self.sb_bar, = self._line(color="k", lw=3.0, solid_capstyle="butt", transform=ax.transAxes, zorder=21)
        self.sb_ticks, = self._line(color="k", lw=1.2, transform=ax.transAxes, zorder=21)
        self.sb_txt = self._art(ax.text(0.03, 0.045, "", transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
                                        zorder=21, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.7)))
        self.north = ax.annotate("N", xy=(0.965, 0.965), xytext=(0.965, 0.87), xycoords="axes fraction",
                                 textcoords="axes fraction", ha="center", va="top", fontsize=10, fontweight="bold",
                                 color="0.2", zorder=21,
                                 arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.9", color="0.2", lw=1.6))
        self.leg = None
        self._build_legend()
        fig.canvas.mpl_connect("draw_event", self._on_draw)
        fig.canvas.mpl_connect("resize_event", lambda _e: self._apply_margins())
        self._apply_margins()                                                       # Fixed pixel margins

    def _apply_margins(self) -> None:
        """Apply fixed pixel margins so the plot fills available space at any window size."""
        w, h = self.fig.get_size_inches() * self.fig.dpi
        if w < 50 or h < 50:
            return
        left = MARGIN_PX["left_latlon" if self.opts.latlon and self._geo is not None else "left"]
        self.fig.subplots_adjust(left=left / w, right=1.0 - MARGIN_PX["right"] / w, bottom=MARGIN_PX["bottom"] / h,
                                 top=1.0 - MARGIN_PX["top"] / h)
        self._need_full = True

    def _reserve_bottom(self) -> float:
        """Return the axes height fraction (0..0.45) occupied by the bottom legend/HUD overlay."""
        try:
            r = self.fig.canvas.get_renderer()
            hb = max(self.ax.get_window_extent(r).height, 1.0)
            hs = [a.get_window_extent(r).height for a in (self.txt, self.leg) if a is not None and a.get_visible()]
            return float(min(max(hs, default=0.0) / hb + 0.02, 0.45))
        except Exception:                                   # Renderer not ready before first draw
            return 0.3

    # --- Artist helpers ---
    def _art(self, a: Artist) -> Artist:
        a.set_animated(True)
        self._anim.append(a)
        return a

    def _patch(self, p: Polygon) -> Polygon:
        self.ax.add_patch(p)
        return self._art(p)

    def _line(self, **kw):
        ln, = self.ax.plot([], [], animated=True, **kw)
        self._anim.append(ln)
        return (ln,)

    def _build_legend(self) -> None:
        from matplotlib.lines import Line2D
        red_lbl = "Target true path (GT)" if self._has_truth else "Target estimated path (no GT)"
        h = [Line2D([], [], color=RED, lw=2.0, label=red_lbl),
             Line2D([], [], color=ORANGE, lw=2.0, ls=(0, (6, 3)), label="EKF prediction (dashed) + uncertainty"),
             Line2D([], [], color=BLUE, lw=2.8, label="Drone plan: approach"),
             Line2D([], [], color="#58a6ff", lw=1.8, label="Drone plan: follow"),
             Line2D([], [], color="#58a6ff", lw=1.5, ls=(0, (4, 3)), label="Drone: follow reference (beyond plan)"),
             Line2D([], [], color=BLUE, marker=drone_marker(0.0), ms=14, mec="#0b3d91", mew=0.6, ls="none",
                    label="Drone (nose = heading)"),
             Line2D([], [], color=RED, marker="o", ms=7, mec="k", mew=0.6, ls="none", label="Target (true position)"),
             Line2D([], [], color="0.45", marker=".", ls="none", label="BS measurements"),
             Line2D([], [], color="#c2185b", marker="x", ls="none", label="Rejected (gated)")]
        if self.leg is not None:
            self.leg.remove()
        self.leg = self.ax.legend(handles=h, loc="lower right", fontsize=7, framealpha=LEGEND_ALPHA, fancybox=True,
                                  facecolor="white", edgecolor="#d6dbe3", borderaxespad=0.4)

    def set_has_truth(self, has_truth: bool) -> None:
        if has_truth != self._has_truth:
            self._has_truth = has_truth
            self._build_legend()
            self._need_full = True

    # --- Axes and lat/lon formatting ---
    def set_geo(self, lat0: float, lon0: float, deg_per_m_n: float, deg_per_m_e: float) -> None:
        self._geo = (lat0, lon0, deg_per_m_n, deg_per_m_e)
        self._style_axes()
        self._need_full = True

    def _style_axes(self) -> None:
        ax = self.ax
        self._styled_latlon = self.opts.latlon
        if self.opts.latlon and self._geo is not None:
            lat0, lon0, ky, kx = self._geo
            ax.set_xlabel("Longitude [°]  (ENU axis: E)")
            ax.set_ylabel("Latitude [°]  (ENU axis: N)")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{lon0 + v * kx:.5f}"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{lat0 + v * ky:.5f}"))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(7))
            ax.format_coord = lambda x, y: (f"E={x:.1f} N={y:.1f} m   lat={lat0 + y * ky:.6f} lon={lon0 + x * kx:.6f}")
        else:
            ax.set_xlabel("E [m]  (East)")
            ax.set_ylabel("N [m]  (North)")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_major_locator(MaxNLocator(8))
            ax.yaxis.set_major_locator(MaxNLocator(8))
            if self._geo is not None:
                lat0, lon0, ky, kx = self._geo
                ax.format_coord = lambda x, y: (f"E={x:.1f} N={y:.1f} m   lat={lat0 + y * ky:.6f} lon={lon0 + x * kx:.6f}")
            else:
                ax.format_coord = lambda x, y: f"E={x:.1f} N={y:.1f} m"

    def set_options(self, opts: ViewOptions) -> None:
        self.opts = opts
        if self._styled_latlon != opts.latlon:          # Compare against applied state in case opts was mutated in place
            self._style_axes()
            self._apply_margins()
        self._need_full = True
        if self._snap is not None:
            self.update(self._snap)

    def set_view_manual(self) -> None:
        if self.opts.view_mode != "manual":
            self.opts.view_mode = "manual"

    def zoom_about(self, x: float, y: float, factor: float) -> None:
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(x - (x - x0) * factor, x + (x1 - x) * factor)
        self.ax.set_ylim(y - (y - y0) * factor, y + (y1 - y) * factor)
        self._need_full = True

    def request_full(self) -> None:
        self._need_full = True

    def reset_view(self) -> None:
        """Reset to default +-80 x +-60 m bounds around Origin in auto-fit mode."""
        self.opts.view_mode = "fit"
        self._set_lims(-80, 80, -60, 60)

    # --- Snapshot update ---
    def update(self, s: FrameSnapshot) -> None:
        self._snap = s
        self.set_has_truth(s.has_truth)
        o = self.opts
        # True (GT) or estimated target path
        if s.truth_path is not None:
            self.ln_red.set_data(s.truth_path[:, 0], s.truth_path[:, 1])
        else:
            self.ln_red.set_data(s.track_path[:, 0], s.track_path[:, 1])
        self.pt_truth.set_data(*(([s.truth_now[0]], [s.truth_now[1]]) if s.truth_now is not None else ([], [])))
        # Measurements
        self._set_xy(self.sc_meas, s.meas_xy if o.show_meas else None)
        self._set_xy(self.sc_gated, s.gated_xy if o.show_gated else None)
        # Current estimate and velocity arrow
        if s.est_pos is not None:
            self.pt_est.set_data([s.est_pos[0]], [s.est_pos[1]])
            self.quiv.set_offsets([[s.est_pos[0], s.est_pos[1]]])
            self.quiv.set_UVC([s.est_vel[0] * o.arrow_lead_s], [s.est_vel[1] * o.arrow_lead_s])
            self.quiv.set_visible(True)
        else:
            self.pt_est.set_data([], [])
            self.quiv.set_visible(False)
        self._set_pred(s)
        self._set_compare(s)
        self._set_drone(s)
        self._set_text(s)
        self._update_view(s)
        self._set_scalebar()
        self.redraw()

    @staticmethod
    def _set_xy(ln, xy: Optional[np.ndarray]) -> None:
        if xy is None or len(xy) == 0:
            ln.set_data([], [])
        else:
            ln.set_data(xy[:, 0], xy[:, 1])

    def _ellipses(self, P: np.ndarray, C: np.ndarray, k: float) -> np.ndarray:
        """Compute (R, m, 2) CCW k-sigma ellipse polygons for R points and 2x2 covariances."""
        w, V = np.linalg.eigh(C)
        flip = np.linalg.det(V) < 0
        V[flip, :, 1] *= -1.0
        r = k * np.sqrt(np.clip(w, 0.0, None))                        # (R, 2)
        return P[:, None, :] + np.einsum("rij,rj,jm->rmi", V, r, self._circ)

    def _set_pred(self, s: FrameSnapshot) -> None:
        o, pred = self.opts, s.pred
        show_unc = pred is not None and o.show_unc
        if pred is None:
            self.ln_pred.set_data([], [])
        else:
            xy = pred.p_enu[:, :2]
            if s.est_pos is not None:
                xy = np.vstack([s.est_pos[:2], xy])
            self.ln_pred.set_data(xy[:, 0], xy[:, 1])
        self.band.set_visible(show_unc)
        for e, t in zip(self.ells, self.ell_txt):
            e.set_visible(False)
            t.set_visible(False)
        if not show_unc:
            return
        dt = float(pred.t_s[1] - pred.t_s[0]) if len(pred) > 1 else 0.5
        n_h = int(np.clip(round(o.unc_horizon_s / dt), 1, len(pred)))      # Number of prediction rows within horizon
        k = K_LEVEL.get(o.unc_level, 2.4477)
        P, C = pred.p_enu[:, :2], pred.cov_pv_en[:, :2, :2]
        # Band: union of ellipses spaced every ~1 s up to horizon
        step = max(int(round(1.0 / dt)), 1)
        idx = np.unique(np.append(np.arange(step - 1, n_h, step), n_h - 1))
        E = self._ellipses(P[idx], C[idx], k)                           # (R, m, 2)
        R, m, _ = E.shape
        verts = np.concatenate([np.concatenate([e, e[:1]], axis=0) for e in E], axis=0)
        codes = np.tile(np.r_[Path.MOVETO, np.full(m - 1, Path.LINETO), Path.CLOSEPOLY], R)
        self.band.set_path(Path(verts, codes))
        # Outlines and labels at milestone horizons (<= unc_horizon_s) and at the horizon
        marks = [int(round(t / dt)) - 1 for t in ELLIPSE_SECONDS if t <= o.unc_horizon_s + 1e-9]
        if n_h - 1 not in marks:
            marks.append(n_h - 1)
        marks = [r for r in marks if 0 <= r < len(pred)]
        Em = self._ellipses(P[marks], C[marks], k)
        for poly, txt, r, pts in zip(self.ells, self.ell_txt, marks, Em):
            poly.set_xy(pts)
            poly.set_visible(True)
            txt.set_position((P[r, 0], P[r, 1]))
            txt.set_text(f" {pred.t_s[r] - pred.t_ref_s:.0f} s")
            txt.set_visible(True)

    def _set_compare(self, s: FrameSnapshot) -> None:
        on = self.opts.show_compare and s.has_truth
        if on and s.truth_future is not None:
            self.ln_gtf.set_data(s.truth_future[:, 0], s.truth_future[:, 1])
        else:
            self.ln_gtf.set_data([], [])
        if on and s.err_pairs is not None and len(s.err_pairs):
            self.seg_err.set_segments(list(s.err_pairs[:, :, :2]))
            self.pt_gt_h.set_data(s.err_pairs[:, 1, 0], s.err_pairs[:, 1, 1])
        else:
            self.seg_err.set_segments([])
            self.pt_gt_h.set_data([], [])

    def _set_drone(self, s: FrameSnapshot) -> None:
        o = self.opts
        if s.drone_pos is None:
            return
        P, ph = plan_visible(s)
        if P is not None:
            xy = P[:, :2]
            j = int(np.argmax(ph == 1)) if np.any(ph == 1) else len(P)
            self.ln_plan_app.set_data(xy[: j + 1, 0], xy[: j + 1, 1])
            fol = xy[max(j - 1, 0):]
            self.ln_plan_fol.set_data(fol[:, 0], fol[:, 1]) if j < len(P) else self.ln_plan_fol.set_data([], [])
        else:
            self.ln_plan_app.set_data([], [])
            self.ln_plan_fol.set_data([], [])
        if s.plan_ext is not None:
            self.ln_plan_ext.set_data(s.plan_ext[:, 0], s.plan_ext[:, 1])
        else:
            self.ln_plan_ext.set_data([], [])
        if o.show_drone_hist and len(s.drone_path) > 1:
            self.ln_flown.set_data(s.drone_path[:, 0], s.drone_path[:, 1])
        else:
            self.ln_flown.set_data([], [])
        self.pt_drone.set_data([s.drone_pos[0]], [s.drone_pos[1]])
        self.pt_drone.set_marker(drone_marker(s.drone_yaw))                     # Rotate icon nose to ENU yaw
        if len(s.drone_path):
            self.pt_start.set_data([s.drone_path[0, 0]], [s.drone_path[0, 1]])
        if o.show_los and s.est_pos is not None:
            self.ln_los.set_data([s.drone_pos[0], s.est_pos[0]], [s.drone_pos[1], s.est_pos[1]])
        else:
            self.ln_los.set_data([], [])

    def _set_text(self, s: FrameSnapshot) -> None:
        if s.phase == "tracking":
            lines = [f"t = {s.t_now_s:8.2f} s   {'TRACKING' if s.tracking else 'waiting for data…'}   [{s.last_status or '-'}]"]
        else:
            lines = [f"t = {s.t_now_s:8.2f} s   " + ("EKF TRACKING (closed loop)" if s.closed_loop
                                                      else f"EKF FROZEN ({s.n_ignored} msgs ignored)")]
        lines += mission_lines(s)
        if s.est_pos is not None and s.est_sigma_pos is not None:
            v = float(np.hypot(*s.est_vel[:2]))
            lines.append(f"v̂ = {v:5.2f} m/s   σ(E,N) = ({s.est_sigma_pos[0]:.2f}, {s.est_sigma_pos[1]:.2f}) m")
        if s.drone_pos is not None and s.est_pos is not None:
            d = float(np.linalg.norm(s.drone_pos - s.est_pos))
            lines.append(f"drone→{'target' if s.phase == 'tracking' else 'predicted target'} = {d:6.1f} m   drone Up = {s.drone_pos[2]:.1f} m")
        if drone_speed_line(s):
            lines.append(drone_speed_line(s))
        if self.opts.show_compare and s.has_truth:
            e = s.err_by_h
            f = lambda h: "  —  " if not np.isfinite(e.get(h, np.nan)) else f"{e[h]:5.1f}"
            lines.append(f"prediction error [m]  5s:{f(5.0)} 10s:{f(10.0)} 30s:{f(30.0)} 60s:{f(60.0)}")
            if np.isfinite(s.est_err_now_m):
                lines.append(f"current estimate error = {s.est_err_now_m:.2f} m")
        if s.pred is not None and self.opts.show_unc:
            lines.append(f"uncertainty: {self.opts.unc_level}, up to +{self.opts.unc_horizon_s:.0f} s")
        if s.plan_error:
            lines.append("PLANNER ERROR: " + s.plan_error[:60])
        self.hud_lines = lines
        self.txt.set_text("\n".join(lines))

    def _set_scalebar(self) -> None:
        """Update the bottom-left scalebar to a rounded 1-2-5 * 10^k m ENU length."""
        x0, x1 = self.ax.get_xlim()
        span = max(x1 - x0, 1e-6)
        L = nice_length(SCALE_FRAC * span)
        f = L / span
        a, y = 0.03, 0.035
        self.sb_bar.set_data([a, a + f], [y, y])
        self.sb_ticks.set_data([a, a, np.nan, a + f, a + f], [y - 0.008, y + 0.008, np.nan, y - 0.008, y + 0.008])
        self.sb_txt.set_position((a, y + 0.012))
        self.sb_txt.set_text(f"{L / 1000:g} km" if L >= 1000 else f"{L:g} m")

    # --- Viewport management ---
    def _update_view(self, s: FrameSnapshot) -> None:
        o = self.opts
        if o.view_mode == "manual":
            return
        ax = self.ax
        bb = ax.get_window_extent()
        aspect = max(bb.width, 1.0) / max(bb.height, 1.0)
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        if o.view_mode == "follow":
            c = s.est_pos[:2] if s.est_pos is not None else (s.truth_now if s.truth_now is not None else None)
            if c is None:
                return
            half_y = o.follow_span_m
            half_x = half_y * aspect
            inner = 0.5
            cur_hx, cur_hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
            ok = (abs(c[0] - cx) < inner * cur_hx and abs(c[1] - cy) < inner * cur_hy
                  and abs(cur_hy - half_y) < 1e-6 * max(half_y, 1.0))
            if not ok:
                self._set_lims(c[0] - half_x, c[0] + half_x, c[1] - half_y, c[1] + half_y)
            return

        pts = []
        if s.truth_path is not None and len(s.truth_path):
            pts.append(s.truth_path[:, :2])
        elif len(s.track_path):
            pts.append(s.track_path[:, :2])
        if s.est_pos is not None:
            pts.append(s.est_pos[None, :2])
        if s.pred is not None:
            pts.append(s.pred.p_enu[:40, :2])            # First 20 s of prediction for framing; exclude uncertainty ellipses
        if s.plan is not None:
            pts.append(s.plan.p_enu[:, :2])
        if s.drone_pos is not None:
            pts.append(s.drone_pos[None, :2])
        if len(s.meas_xy):
            pts.append(s.meas_xy[-20:, :2])
        if not pts:
            return
        P = np.vstack(pts)
        P = P[np.all(np.isfinite(P), axis=1)]            # Drop non-finite points so limits stay valid
        if not len(P):
            return
        lo, hi = P.min(0), P.max(0)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * FIT_PAD + FIT_PAD_M
        r = self._reserve_bottom()                      # Reserve bottom strip for legend so data stays above it
        hy = max(half[1], half[0] / aspect) / (1.0 - r)
        hx = hy * aspect
        # Hysteresis: refit only when points leave the 3% margin or the view is > FIT_TOO_BIG x needed
        y_free = y0 + 2.0 * r * 0.5 * (y1 - y0)
        inside = (lo[0] > x0 + 0.03 * (x1 - x0) and hi[0] < x1 - 0.03 * (x1 - x0)
                  and lo[1] > y_free + 0.03 * (y1 - y0) and hi[1] < y1 - 0.03 * (y1 - y0))
        too_big = (y1 - y0) > FIT_TOO_BIG * 2 * hy
        if inside and not too_big:
            return
        hx, hy = hx * FIT_GROW, hy * FIT_GROW           # Add headroom to avoid refitting on consecutive frames
        cy_ = mid[1] - r * hy                           # Shift center downward so data sits centered above bottom strip
        self._set_lims(mid[0] - hx, mid[0] + hx, cy_ - hy, cy_ + hy)

    def _set_lims(self, x0: float, x1: float, y0: float, y1: float) -> None:
        v = np.array([x0, x1, y0, y1], float)
        if not np.all(np.isfinite(v)) or x1 - x0 <= 1e-6 or y1 - y0 <= 1e-6:
            return                                       # Reject degenerate limits that would make transData singular
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)
        self._need_full = True

    # --- Blitting ---
    def _on_draw(self, _evt=None) -> None:
        c = self.fig.canvas
        self._bg = c.copy_from_bbox(self.fig.bbox)
        self._need_full = False
        self._draw_dynamic()

    def _draw_dynamic(self) -> None:
        bb = self.ax.bbox
        if bb.width < 1.0 or bb.height < 1.0:            # Axes has zero area (collapsed or minimized)
            return
        for a in self._anim:
            try:
                self.ax.draw_artist(a)
            except np.linalg.LinAlgError:                # Skip frame on singular transform and force full redraw next frame
                self._need_full = True
                return

    def redraw(self) -> None:
        import time
        t = time.perf_counter()
        c = self.fig.canvas
        if self._need_full or self._bg is None:
            c.draw_idle()
            return
        c.restore_region(self._bg)
        self._draw_dynamic()
        c.blit(self.fig.bbox)
        self.last_draw_ms = 0.8 * self.last_draw_ms + 0.2 * (time.perf_counter() - t) * 1e3
