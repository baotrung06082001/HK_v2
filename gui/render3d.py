from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .render import BLUE, BLUE_LIGHT, K_LEVEL, ORANGE, RED, ELLIPSE_SECONDS, N_ELL, ViewOptions
from .snapshot import FrameSnapshot, drone_speed_line, mission_lines, plan_visible, mission_state

logging.getLogger("matplotlib").setLevel(logging.WARNING)
AUTO_MIN_RATIO = 0.35            # auto exaggeration: Z box height >= 35 % of the horizontal span


class Map3DRenderer:
    def __init__(self, fig: Figure) -> None:
        self.fig = fig
        self.ax = ax = fig.add_subplot(111, projection="3d")
        self.opts = ViewOptions()
        self._geo: Optional[Tuple[float, float, float, float, float]] = None      # lat0, lon0, deg/m N, deg/m E, alt0
        self._styled_latlon = False
        self._bg = None
        self._need_full = True
        self._snap: Optional[FrameSnapshot] = None
        self._has_truth = True
        self.z_exag_used = 1.0
        self.last_draw_ms = 0.0
        th = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        self._circ = np.array([np.cos(th), np.sin(th)])

        ax.set_autoscale_on(False)
        ax.set_xlim3d(-80, 80)
        ax.set_ylim3d(-80, 80)
        ax.set_zlim3d(0, 60)
        ax.set_box_aspect((1, 1, 0.4), zoom=0.78)
        ax.view_init(elev=24, azim=-58)
        self._style_axes()

        self._anim: List = []

        def L(**kw):
            ln, = ax.plot([], [], [], animated=True, **kw)
            self._anim.append(ln)
            return ln

        self.sh_red = L(color="0.55", lw=1.0, alpha=0.6)                         # shadows on the floor
        self.sh_pred = L(color="0.65", lw=1.0, ls=(0, (4, 3)), alpha=0.7)
        self.sh_plan = L(color=BLUE_LIGHT, lw=1.0, alpha=0.7)
        self.sc_meas = L(ls="none", marker=".", ms=3, color="0.45", alpha=0.6)
        self.sc_gated = L(ls="none", marker="x", ms=5, mew=1.2, color="#c2185b")
        self.ln_gtf = L(color=RED, lw=1.2, alpha=0.4)
        self.seg_err = L(color="k", lw=0.9, ls=":")
        self.pt_gt_h = L(ls="none", marker="x", ms=7, mew=1.6, color=RED)
        self.ln_red = L(color=RED, lw=2.0, ls="-")
        self.ln_pred = L(color=ORANGE, lw=2.0, ls=(0, (6, 3)))
        self.ells = [L(color=ORANGE, lw=1.0, alpha=0.9) for _ in range(N_ELL)]
        self.ubars = L(color=ORANGE, lw=2.2, alpha=0.8)                          # ±σ_U bars at the marks
        self.ln_flown = L(color=BLUE_LIGHT, lw=1.3)
        self.ln_plan_fol = L(color="#58a6ff", lw=1.8)
        self.ln_plan_app = L(color=BLUE, lw=2.8)
        self.ln_plan_ext = L(color="#58a6ff", lw=1.5, ls=(0, (4, 3)))
        self.ln_los = L(color="0.35", lw=0.8, ls=":")
        self.drop_car = L(color=RED, lw=0.8, ls=":")
        self.drop_drone = L(color=BLUE, lw=0.8, ls=":")
        self.ln_vel = L(color="k", lw=2.2)
        self.pt_start = L(ls="none", marker="s", ms=6, mfc="none", mec=BLUE, mew=1.5)
        self.pt_truth = L(ls="none", marker="o", ms=8, mfc=RED, mec="k", mew=0.8)
        self.pt_est = L(ls="none", marker="D", ms=7, mfc=ORANGE, mec="k", mew=0.9)
        from .render import drone_marker
        self.pt_drone = L(ls="none", marker=drone_marker(0.0), ms=20, mfc=BLUE, mec="#0b3d91", mew=0.6)   # Reuse 2D quadcopter icon
        # Status HUD is displayed below the plot by View3DCanvas; keep hidden artist for backward compatibility.
        self.txt = ax.text2D(0.01, 0.99, "", transform=ax.transAxes, visible=False)
        self.hud_lines: List[str] = []
        self.leg = None
        self._build_legend()
        fig.canvas.mpl_connect("draw_event", self._on_draw)
        fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    # ------------------------------------------------------------------ static decoration
    def _build_legend(self) -> None:
        red = "Target true path (GT)" if self._has_truth else "Target estimated path (no GT)"
        h = [Line2D([], [], color=RED, lw=2.0, label=red),
             Line2D([], [], color=ORANGE, lw=2.0, ls=(0, (6, 3)), label="EKF prediction (dashed) + uncertainty"),
             Line2D([], [], color=BLUE, lw=2.8, label="Drone plan: approach"),
             Line2D([], [], color="#58a6ff", lw=1.8, label="Drone plan: follow"),
             Line2D([], [], color="#58a6ff", lw=1.5, ls=(0, (4, 3)), label="Drone: follow reference (beyond plan)"),
             Line2D([], [], color="0.55", lw=1.0, label="Floor shadow")]
        if self.leg is not None:
            self.leg.remove()
        self.leg = self.ax.legend(handles=h, loc="lower right", fontsize=7.5, framealpha=0.6, fancybox=True,
                                  facecolor="white", edgecolor="#d6dbe3")      # Semi-transparent background matching 2D view

    def set_has_truth(self, has_truth: bool) -> None:
        if has_truth != self._has_truth:
            self._has_truth = has_truth
            self._build_legend()
            self._need_full = True

    def set_geo(self, lat0: float, lon0: float, deg_per_m_n: float, deg_per_m_e: float, alt0: float) -> None:
        self._geo = (lat0, lon0, deg_per_m_n, deg_per_m_e, alt0)
        self._style_axes()
        self._need_full = True

    def _style_axes(self) -> None:
        ax = self.ax
        self._styled_latlon = self.opts.latlon
        if self.opts.latlon and self._geo is not None:
            lat0, lon0, ky, kx, a0 = self._geo
            ax.set_xlabel("Longitude [°]")
            ax.set_ylabel("Latitude [°]")
            ax.set_zlabel("Altitude AMSL [m]")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{lon0 + v * kx:.5f}"))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{lat0 + v * ky:.5f}"))
            ax.zaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{a0 + v:.0f}"))
        else:
            ax.set_xlabel("E [m]")
            ax.set_ylabel("N [m]")
            ax.set_zlabel("Up [m] (rel. origin)")
            for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        for a, n in ((ax.xaxis, 5), (ax.yaxis, 5), (ax.zaxis, 5)):
            a.set_major_locator(MaxNLocator(n))
        ax.tick_params(labelsize=7)

    def set_options(self, opts: ViewOptions) -> None:
        self.opts = opts
        if self._styled_latlon != opts.latlon:
            self._style_axes()
        self._need_full = True
        if self._snap is not None:
            self.update(self._snap, force_view=True)

    def set_camera(self, elev: float, azim: float) -> None:
        self.ax.view_init(elev=elev, azim=azim)
        self._need_full = True
        self.fig.canvas.draw_idle()

    def reset_view(self) -> None:
        self.ax.set_xlim3d(-80, 80)
        self.ax.set_ylim3d(-80, 80)
        self.ax.set_zlim3d(0, 60)
        self._need_full = True

    # ------------------------------------------------------------------ data -> artists
    @staticmethod
    def _set3(ln, a: Optional[np.ndarray]) -> None:
        if a is None or len(a) == 0:
            ln.set_data_3d([], [], [])
        else:
            ln.set_data_3d(a[:, 0], a[:, 1], a[:, 2])

    @staticmethod
    def _finite(a: np.ndarray) -> np.ndarray:
        return a[np.all(np.isfinite(a), axis=1)] if len(a) else a

    def _ellipses(self, P: np.ndarray, C: np.ndarray, k: float) -> np.ndarray:
        w, V = np.linalg.eigh(C)
        V[np.linalg.det(V) < 0, :, 1] *= -1.0
        r = k * np.sqrt(np.clip(w, 0.0, None))
        return P[:, None, :] + np.einsum("rij,rj,jm->rmi", V, r, self._circ)

    def update(self, s: FrameSnapshot, force_view: bool = False) -> None:
        self._snap = s
        self.set_has_truth(s.has_truth)
        o = self.opts
        self._update_view(s, force_view)
        floor = self._floor(s)
        flat = lambda a: None if a is None or len(a) == 0 else np.column_stack([a[:, 0], a[:, 1], np.full(len(a), floor)])

        red = s.truth_path if s.truth_path is not None else s.track_path
        self._set3(self.ln_red, red)
        self._set3(self.sh_red, flat(red) if o.show_shadow else None)
        self._set3(self.pt_truth, None if s.truth_now is None else s.truth_now[None, :])
        self._set3(self.sc_meas, self._finite(s.meas_xy) if o.show_meas else None)
        self._set3(self.sc_gated, self._finite(s.gated_xy) if o.show_gated else None)

        est = s.est_pos
        self._set3(self.pt_est, None if est is None else est[None, :])
        if est is not None:
            tip = est + s.est_vel * o.arrow_lead_s
            self._set3(self.ln_vel, np.vstack([est, tip]))
        else:
            self._set3(self.ln_vel, None)

        # prediction + uncertainty
        pred = s.pred
        if pred is None:
            for ln in (self.ln_pred, self.sh_pred, self.ubars, *self.ells):
                self._set3(ln, None)
        else:
            P3 = pred.p_enu if est is None else np.vstack([est, pred.p_enu])
            P3 = self._clip_box(P3)                      # mplot3d does not clip lines to the axes box: mask out-of-bounds with NaN
            self._set3(self.ln_pred, P3)
            self._set3(self.sh_pred, flat(P3) if o.show_shadow else None)
            self._set_unc(s, pred)

        self._set_compare(s)
        self._set_drone(s, floor)
        if o.show_drop:
            self._set3(self.drop_car, None if s.truth_now is None and est is None else self._drop(
                s.truth_now if s.truth_now is not None else est, floor))
        else:
            self._set3(self.drop_car, None)
        self._set_text(s)
        self.redraw()

    def _clip_box(self, a: np.ndarray) -> np.ndarray:
        ax = self.ax
        out = a.copy()
        for i, lim in enumerate((ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())):
            out[(out[:, i] < lim[0]) | (out[:, i] > lim[1])] = np.nan
        return out

    def _drop(self, p: np.ndarray, floor: float) -> np.ndarray:
        return np.array([[p[0], p[1], floor], [p[0], p[1], p[2]]])

    def _set_unc(self, s: FrameSnapshot, pred) -> None:
        o = self.opts
        for ln in self.ells:
            self._set3(ln, None)
        if not o.show_unc:
            self._set3(self.ubars, None)
            return
        dt = float(pred.t_s[1] - pred.t_s[0]) if len(pred) > 1 else 0.5
        n_h = int(np.clip(round(o.unc_horizon_s / dt), 1, len(pred)))
        k = K_LEVEL.get(o.unc_level, 2.4477)
        marks = [int(round(t / dt)) - 1 for t in ELLIPSE_SECONDS if t <= o.unc_horizon_s + 1e-9]
        if n_h - 1 not in marks:
            marks.append(n_h - 1)
        marks = [r for r in marks if 0 <= r < len(pred)]
        P, C = pred.p_enu, pred.cov_pv_en[:, :2, :2]
        E = self._ellipses(P[marks, :2], C[marks], k)                            # (R, m, 2) horizontal ellipses at z = U_k
        for ln, r, e in zip(self.ells, marks, E):
            ring = np.vstack([e, e[:1]])
            self._set3(ln, np.column_stack([ring, np.full(len(ring), P[r, 2])]))
        # ±σ_U bars (NaN row separates the segments)
        segs = []
        for r in marks:
            su = k * float(pred.sigma_p_enu[r, 2])
            segs += [[P[r, 0], P[r, 1], P[r, 2] - su], [P[r, 0], P[r, 1], P[r, 2] + su], [np.nan] * 3]
        self._set3(self.ubars, np.array(segs) if pred.alt_valid else None)

    def _set_compare(self, s: FrameSnapshot) -> None:
        on = self.opts.show_compare and s.has_truth
        self._set3(self.ln_gtf, self._clip_box(s.truth_future) if on and s.truth_future is not None else None)
        if on and s.err_pairs is not None and len(s.err_pairs):
            segs = []
            for a, b in s.err_pairs:
                segs += [a, b, [np.nan] * 3]
            self._set3(self.seg_err, np.array(segs))
            self._set3(self.pt_gt_h, s.err_pairs[:, 1, :])
        else:
            self._set3(self.seg_err, None)
            self._set3(self.pt_gt_h, None)

    def _set_drone(self, s: FrameSnapshot, floor: float) -> None:
        o = self.opts
        P, ph = plan_visible(s)
        if P is None or s.drone_pos is None:
            for ln in (self.ln_plan_app, self.ln_plan_fol, self.sh_plan, self.ln_plan_ext):
                self._set3(ln, None)
        else:
            j = int(np.argmax(ph == 1)) if np.any(ph == 1) else len(P)
            self._set3(self.ln_plan_app, P[: j + 1])
            self._set3(self.ln_plan_fol, P[max(j - 1, 0):] if j < len(P) else None)
            self._set3(self.ln_plan_ext, s.plan_ext)
            self._set3(self.sh_plan, np.column_stack([P[:, 0], P[:, 1], np.full(len(P), floor)])
                       if o.show_shadow else None)
        self._set3(self.ln_flown, s.drone_path if (o.show_drone_hist and len(s.drone_path) > 1) else None)
        if s.drone_pos is None:
            self._set3(self.pt_drone, None)
            self._set3(self.drop_drone, None)
            self._set3(self.ln_los, None)
            self._set3(self.pt_start, None)
            return
        self._set3(self.pt_drone, s.drone_pos[None, :])
        self._set3(self.drop_drone, self._drop(s.drone_pos, floor) if o.show_drop else None)
        self._set3(self.pt_start, s.drone_path[:1] if len(s.drone_path) else None)
        tgt = s.est_pos
        self._set3(self.ln_los, np.vstack([s.drone_pos, tgt]) if (o.show_los and tgt is not None) else None)

    def _set_text(self, s: FrameSnapshot) -> None:
        state = mission_state(s).upper() if (s.tracking or s.phase != "tracking") else "waiting for data…"
        lines = [f"t = {s.t_now_s:8.2f} s   {state}"] + mission_lines(s)
        if s.est_pos is not None:
            lines.append(f"target Up = {s.est_pos[2]:7.1f} m   vU = {s.est_vel[2]:+5.2f} m/s")
        if s.drone_pos is not None:
            lines.append(f"drone Up = {s.drone_pos[2]:6.1f} m")
            if drone_speed_line(s):
                lines.append(drone_speed_line(s))
        if self.opts.show_compare and s.has_truth:
            e, u = s.err_by_h, s.err_up_by_h
            f = lambda d, h, fmt: "  —  " if not np.isfinite(d.get(h, np.nan)) else format(d[h], fmt)
            lines.append("pred. error @5/10/30 s  horiz: " + "/".join(f(e, h, ".0f") for h in (5.0, 10.0, 30.0)) + " m")
            lines.append("                        vert:  " + "/".join(f(u, h, "+.0f") for h in (5.0, 10.0, 30.0)) + " m")
            if np.isfinite(s.est_err_up_now_m):
                lines.append(f"current est. error: horiz {s.est_err_now_m:.2f} m, vert {s.est_err_up_now_m:+.2f} m")
        lines.append(f"Z exaggeration ×{self.z_exag_used:.1f}" + ("  (auto)" if self.opts.z_exag <= 0 else ""))
        if s.pred is not None and not s.pred.alt_valid:
            lines.append("no altitude data yet (Up = 0 prior)")
        self.hud_lines = lines
        self.txt.set_text("\n".join(lines))

    # ------------------------------------------------------------------ view box
    def _floor(self, s: FrameSnapshot) -> float:
        z0, z1 = self.ax.get_zlim3d()
        return float(z0)

    def _update_view(self, s: FrameSnapshot, force: bool) -> None:
        pts = []
        red = s.truth_path if s.truth_path is not None else s.track_path
        if len(red):
            pts.append(red[-600:] if len(red) > 600 else red)
        for a in (s.est_pos, s.drone_pos):
            if a is not None:
                pts.append(a[None, :])
        if s.pred is not None:
            dt = float(s.pred.t_s[1] - s.pred.t_s[0]) if len(s.pred) > 1 else 0.5
            pts.append(s.pred.p_enu[: max(int(round(self.opts.unc_horizon_s / dt)), 2)])
        if s.plan is not None:
            pts.append(s.plan.p_enu)
        if len(s.drone_path) and False:
            pts.append(s.drone_path)
        if not pts:
            return
        P = np.vstack(pts)
        lo, hi = P.min(0), P.max(0)
        c = 0.5 * (lo + hi)
        half_h = max(0.5 * max(hi[0] - lo[0], hi[1] - lo[1]) * 1.15 + 12.0, 30.0)
        half_v = max(0.5 * (hi[2] - lo[2]) * 1.2 + 4.0, 6.0)
        ax = self.ax
        cur = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
        inside = (lo[0] > cur[0][0] and hi[0] < cur[0][1] and lo[1] > cur[1][0] and hi[1] < cur[1][1]
                  and lo[2] > cur[2][0] + 1.0 and hi[2] < cur[2][1] - 1.0)
        too_big = (cur[0][1] - cur[0][0]) > 2.5 * 2 * half_h
        if inside and not too_big and not force:
            self._apply_aspect(cur)
            return
        hh, hv = half_h * 1.25, half_v * 1.25
        lims = ((c[0] - hh, c[0] + hh), (c[1] - hh, c[1] + hh), (c[2] - hv, c[2] + hv))
        ax.set_xlim3d(*lims[0])
        ax.set_ylim3d(*lims[1])
        ax.set_zlim3d(*lims[2])
        self._apply_aspect(lims)
        self._need_full = True

    def _apply_aspect(self, lims) -> None:
        hx = lims[0][1] - lims[0][0]
        hz = lims[2][1] - lims[2][0]
        true_ratio = hz / hx
        if self.opts.z_exag > 0:
            exag = self.opts.z_exag
        else:
            exag = max(AUTO_MIN_RATIO / max(true_ratio, 1e-9), 1.0)
        exag = round(exag, 1)
        ratio = true_ratio * exag
        if abs(exag - self.z_exag_used) > 1e-9 or self._need_full:
            self.z_exag_used = exag
            self.ax.set_box_aspect((1, 1, ratio), zoom=0.78)
            self._need_full = True

    # ------------------------------------------------------------------ blitting
    def _on_draw(self, _evt=None) -> None:
        c = self.fig.canvas
        self._bg = c.copy_from_bbox(self.fig.bbox)
        self._need_full = False
        self._draw_dynamic()

    def _draw_dynamic(self) -> None:
        for a in self._anim:
            self.ax.draw_artist(a)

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
