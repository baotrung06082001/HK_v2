from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from core.geo import GeoFrame
from core.io_schema import Measurement
from .link_config import BiasChannel, LinkConfig, NoiseParams
from .vehicle import TruthTrajectory

C_LIGHT = 299_792_458.0
STATUS_NAMES = {0: "delivered", 1: "random_loss", 2: "burst_loss", 3: "out_of_coverage", 4: "blackout", 5: "low_snr"}
_FLOOR_R_M, _FLOOR_ANG_RAD, _FLOOR_V_MPS, _SIG_MIN = 0.02, math.radians(0.02), 0.005, 1e-3


# ============================================================================ geometry + sigmas
def snr_db(r_m: np.ndarray, n: NoiseParams) -> np.ndarray:
    r = np.maximum(r_m, n.min_range_m)
    return np.minimum(n.snr_ref_db - 10.0 * n.snr_exponent * np.log10(r / n.r_ref_m), n.snr_max_db)


def polar_sigmas(r_m: np.ndarray, n: NoiseParams) -> Dict[str, np.ndarray]:
    """Return 1-sigma noise for r [m], az/el [rad], radial v_r, and tangential v_t [m/s] at range r."""
    r = np.maximum(r_m, n.min_range_m)
    if n.mode == "fixed":
        one = np.ones_like(r)
        return {"r": n.sigma_r_m * one, "az": math.radians(n.sigma_az_deg) * one,
                "el": math.radians(n.sigma_el_deg) * one, "vr": n.sigma_vr_mps * one, "vt": n.sigma_vt_mps * one}
    g = np.sqrt(2.0 * 10.0 ** (snr_db(r, n) / 10.0))
    lam = C_LIGHT / n.carrier_hz
    s_az = np.maximum(math.radians(n.beamwidth_az_deg) / (n.monopulse_k * g), _FLOOR_ANG_RAD)
    return {
        "r": np.maximum(C_LIGHT / (2.0 * n.bandwidth_hz * g), _FLOOR_R_M),
        "az": s_az,
        "el": np.maximum(math.radians(n.beamwidth_el_deg) / (n.monopulse_k * g), _FLOOR_ANG_RAD),
        "vr": np.maximum(lam / (2.0 * n.t_cpi_s * g), _FLOOR_V_MPS),
        "vt": np.maximum(n.tangential_vel_per_s * r * s_az, _FLOOR_V_MPS),
    }


def _unit_vectors(az: np.ndarray, el: np.ndarray):
    """Polar-to-ENU unit basis vectors (u_r, u_az, u_el), each shape (K, 3)."""
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    return (np.stack([ce * ca, ce * sa, se], -1),
            np.stack([-sa, ca, np.zeros_like(sa)], -1),
            np.stack([-se * ca, -se * sa, ce], -1))


# ============================================================================ stochastic processes
def _gauss_markov(rng: np.random.Generator, dt: np.ndarray, ch: BiasChannel, unit: float) -> np.ndarray:
    """Generate a Gauss-Markov (or random-walk) bias sequence b_k (K,) over epoch intervals dt."""
    n = dt.shape[0]
    q, b0 = ch.sigma_per_sqrt_s * unit, ch.init_std * unit
    lim = None if ch.max_abs is None else ch.max_abs * unit
    w = rng.standard_normal(n)
    b = np.empty(n)
    b[0] = b0 * w[0]
    for k in range(1, n):
        if ch.tau_s is None:
            b[k] = b[k - 1] + q * math.sqrt(dt[k]) * w[k]
        else:
            a = math.exp(-dt[k] / ch.tau_s)
            b[k] = a * b[k - 1] + q * math.sqrt(0.5 * ch.tau_s * (1.0 - a * a)) * w[k]
        if lim is not None:
            b[k] = min(max(b[k], -lim), lim)
    return b


def _in_zone(z: Dict[str, float], e: np.ndarray, n: np.ndarray) -> np.ndarray:
    if z.get("shape") == "circle":
        return (e - z["e_m"]) ** 2 + (n - z["n_m"]) ** 2 <= z["radius_m"] ** 2
    if z.get("shape") == "box":
        return (e >= z["e_min_m"]) & (e <= z["e_max_m"]) & (n >= z["n_min_m"]) & (n <= z["n_max_m"])
    raise ValueError(f"blackout_zone requires shape 'circle' or 'box', got {z!r}")


# ============================================================================ results
@dataclass
class LinkResult:
    config: LinkConfig
    seed: int
    epochs: "object"                    # pandas.DataFrame of all scheduled epochs (including dropped ones)
    measurements: List[Measurement]     # Delivered measurements in arrival order (increasing t_rx; .seq = epoch index)

    def stats(self) -> Dict[str, object]:
        df = self.epochs
        counts = {name: int((df["status"] == code).sum()) for code, name in STATUS_NAMES.items()}
        d = df.loc[df["status"] == 0]
        seqs = np.array([m.seq for m in self.measurements])
        return {
            "n_epochs": int(len(df)), "n_delivered": int(len(d)), "counts": counts,
            "delivery_ratio": float(len(d) / max(len(df), 1)),
            "n_out_of_sequence": int(np.sum(np.diff(seqs) < 0)) if len(seqs) > 1 else 0,
            "delay_s": {"mean": float(d["delay_s"].mean()), "max": float(d["delay_s"].max())} if len(d) else {},
        }


# Measurement columns matching io_schema (NaN when dropped or missing)
MEAS_COLUMNS = ("lat_deg", "lon_deg", "alt_amsl_m", "vN_mps", "vE_mps", "vD_mps", "sigN_m", "sigE_m", "sigD_m",
                "rho_NE", "sigvN_mps", "sigvE_mps", "sigvD_mps")


def _loss_status(cfg: LinkConfig, t: np.ndarray, p: np.ndarray, r: np.ndarray, az: np.ndarray, el: np.ndarray,
                 snr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Per-epoch loss status code (priority: out_of_coverage 3 > low_snr 5 > blackout 4 > burst 2 > random 1)."""
    dp, K = cfg.drop, t.shape[0]
    u_rand, u_gb, u_loss = rng.random(K), rng.random(K), rng.random(K)
    status = np.zeros(K, dtype=int)
    status[u_rand < dp.p_random] = 1
    if dp.burst.p_gb > 0.0:
        bad = False
        for k in range(K):
            bad = (u_gb[k] >= dp.burst.p_bg) if bad else (u_gb[k] < dp.burst.p_gb)
            if bad and u_loss[k] < dp.burst.p_loss_bad:
                status[k] = 2
    black = np.zeros(K, dtype=bool)
    for z in dp.blackout_zones:
        black |= _in_zone(z, p[:, 0], p[:, 1])
    for t0, t1 in dp.blackout_times_s:
        black |= (t >= t0) & (t <= t1)
    status[black] = 4
    status[snr < dp.snr_min_db] = 5
    out = (el < math.radians(dp.el_min_deg)) | (el > math.radians(dp.el_max_deg))
    if dp.max_range_m is not None:
        out |= r > dp.max_range_m
    if dp.az_center_deg is not None:
        out |= np.abs((az - math.radians(dp.az_center_deg) + math.pi) % (2 * math.pi) - math.pi) > math.radians(dp.az_halfwidth_deg)
    status[out] = 3
    return status


def run_link(truth: TruthTrajectory, cfg: LinkConfig, frame: GeoFrame, seed: int = 0) -> LinkResult:
    """Run the ISAC link model on ENU ground truth to produce a deterministic LinkResult."""
    import pandas as pd

    rs, rn, rb, rd, rl, rc, rm = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(7))
    nz, dl, ck = cfg.noise, cfg.delay, cfg.clock
    d2r = math.pi / 180.0

    # ---- epoch schedule (true time) ------------------------------------------------
    period = 1.0 / cfg.rate_hz
    t_first = truth.t0_s if cfg.t_first_s is None else cfg.t_first_s
    t_nom = np.arange(t_first, truth.t1_s - 1e-9, period)
    if t_nom.size < 2:
        raise ValueError("ground truth is shorter than measurement period")
    jit = rs.normal(0.0, cfg.epoch_jitter_s, t_nom.size) if cfg.epoch_jitter_s > 0 else np.zeros(t_nom.size)
    t = np.clip(t_nom + np.clip(jit, -0.4 * period, 0.4 * period), truth.t0_s, truth.t1_s)
    K = t.size
    dt = np.diff(t, prepend=t[0] - period)

    # ---- station geometry ----------------------------------------------------------
    st = truth.at(t)
    p = np.stack([st["pE_m"], st["pN_m"], st["pU_m"]], -1)
    v = np.stack([st["vE_mps"], st["vN_mps"], st["vU_mps"]], -1)
    bs = np.array([cfg.station.e_m, cfg.station.n_m, cfg.station.up_m])
    rel = p - bs
    r = np.linalg.norm(rel, axis=1)
    az, el = np.arctan2(rel[:, 1], rel[:, 0]), np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1]))
    snr = snr_db(r, nz)
    sig = polar_sigmas(r, nz)

    # ---- slow bias + polar noise ---------------------------------------------------
    b_r = _gauss_markov(rb, dt, cfg.bias.range_m, 1.0)
    b_az = _gauss_markov(rb, dt, cfg.bias.az_deg, d2r)
    b_el = _gauss_markov(rb, dt, cfg.bias.el_deg, d2r)
    b_vr = _gauss_markov(rb, dt, cfg.bias.vr_mps, 1.0)
    z = rn.standard_normal((K, 6))
    r_m = np.maximum(r + b_r + z[:, 0] * sig["r"], 0.1)
    az_m, el_m = az + b_az + z[:, 1] * sig["az"], el + b_el + z[:, 2] * sig["el"]
    ur_m, uaz_m, uel_m = _unit_vectors(az_m, el_m)
    p_m = bs + r_m[:, None] * ur_m
    ur, uaz, uel = _unit_vectors(az, el)
    v_m = (v + ur * (b_vr + z[:, 3] * sig["vr"])[:, None]
           + uaz * (z[:, 4] * sig["vt"])[:, None] + uel * (z[:, 5] * sig["vt"])[:, None])

    # ---- reported sigmas (Jacobian linearized at measured point) -------------------
    sg = polar_sigmas(r_m, nz)
    sc = nz.report_sigma_scale
    fl_ang = math.radians(nz.report_sigma_floor_ang_deg)
    J = np.stack([ur_m, np.cos(el_m)[:, None] * r_m[:, None] * uaz_m, r_m[:, None] * uel_m], axis=-1)   # (K,3,3)
    var_polar = np.stack([np.hypot(sc * sg["r"], nz.report_sigma_floor_r_m),
                          np.hypot(sc * sg["az"], fl_ang), np.hypot(sc * sg["el"], fl_ang)], -1) ** 2
    cov = np.einsum("kij,kj,klj->kil", J, var_polar, J)
    sE, sN, sU = (np.maximum(np.sqrt(cov[:, i, i]), _SIG_MIN) for i in range(3))
    rho = np.clip(cov[:, 0, 1] / (sE * sN), -0.999, 0.999)
    var_v = (sg["vr"][:, None] * ur_m) ** 2 + (sg["vt"][:, None] * uaz_m) ** 2 + (sg["vt"][:, None] * uel_m) ** 2
    svE, svN, svU = (np.maximum(sc * np.sqrt(var_v[:, i]), _SIG_MIN) for i in range(3))

    # ---- packet loss, delay, clock offset, missing components ----------------------
    status = _loss_status(cfg, t, p, r, az, el, snr, rd)
    deliv = status == 0
    delay = dl.base_s + (rl.exponential(dl.jitter_mean_s, K) if dl.jitter_mean_s > 0 else np.zeros(K))
    delay = delay + dl.spike_s * (rl.random(K) < dl.spike_prob)
    rw = np.cumsum(rc.standard_normal(K) * ck.rw_sigma_s_per_sqrt_s * np.sqrt(dt))
    eps = ck.offset_s + ck.drift_ppm * 1e-6 * (t - t[0]) + (rw - rw[0])
    t_meas, t_rx = t + eps, t + delay
    miss = rm.random((K, 2))
    miss_vel, miss_alt = miss[:, 0] < cfg.drop.p_missing_vel, miss[:, 1] < cfg.drop.p_missing_alt

    # ---- convert to io_schema GPS/NED boundary -------------------------------------
    lat, lon, alt = frame.enu_to_geodetic(p_m)
    v_ned = frame.vel_enu_to_ned(v_m, lat, lon)
    order = np.flatnonzero(deliv)[np.argsort(t_rx[deliv], kind="stable")]       # Arrival order
    meas = [
        Measurement(
            t_meas_s=float(t_meas[i]), t_rx_s=float(t_rx[i]),
            lat_deg=float(lat[i]), lon_deg=float(lon[i]),
            alt_amsl_m=None if miss_alt[i] else float(alt[i]),
            vN_mps=None if miss_vel[i] else float(v_ned[i, 0]), vE_mps=None if miss_vel[i] else float(v_ned[i, 1]),
            vD_mps=None if miss_vel[i] else float(v_ned[i, 2]),
            sigN_m=float(sN[i]), sigE_m=float(sE[i]), sigD_m=None if miss_alt[i] else float(sU[i]), rho_NE=float(rho[i]),
            sigvN_mps=None if miss_vel[i] else float(svN[i]), sigvE_mps=None if miss_vel[i] else float(svE[i]),
            sigvD_mps=None if miss_vel[i] else float(svU[i]),
            seq=int(i), source=cfg.source, clock=truth.clock,
        )
        for i in order
    ]

    # ---- epoch table (all epochs; measurement columns NaN if dropped/missing) ------
    def col(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
        return np.where(ok, x, np.nan)

    rank = np.full(K, -1)
    rank[order] = np.arange(order.size)
    has_v, has_a = deliv & ~miss_vel, deliv & ~miss_alt
    cols = {
        "seq": np.arange(K), "t_true_s": t, "status": status, "snr_db": snr, "r_m": r, "az_rad": az, "el_rad": el,
        "true_pE_m": p[:, 0], "true_pN_m": p[:, 1], "true_pU_m": p[:, 2],
        "true_vE_mps": v[:, 0], "true_vN_mps": v[:, 1], "true_vU_mps": v[:, 2],
        "sig_r_m": sig["r"], "sig_az_rad": sig["az"], "sig_el_rad": sig["el"], "sig_vr_mps": sig["vr"], "sig_vt_mps": sig["vt"],
        "bias_r_m": b_r, "bias_az_rad": b_az, "bias_el_rad": b_el, "bias_vr_mps": b_vr,
        "clock_eps_s": eps, "delay_s": delay,
        "t_meas_s": col(t_meas, deliv), "t_rx_s": col(t_rx, deliv), "arrival_rank": rank,
        "lat_deg": col(lat, deliv), "lon_deg": col(lon, deliv), "alt_amsl_m": col(alt, has_a),
        "vN_mps": col(v_ned[:, 0], has_v), "vE_mps": col(v_ned[:, 1], has_v), "vD_mps": col(v_ned[:, 2], has_v),
        "sigN_m": col(sN, deliv), "sigE_m": col(sE, deliv), "sigD_m": col(sU, has_a), "rho_NE": col(rho, deliv),
        "sigvN_mps": col(svN, has_v), "sigvE_mps": col(svE, has_v), "sigvD_mps": col(svU, has_v),
    }
    return LinkResult(config=cfg, seed=seed, epochs=pd.DataFrame(cols), measurements=meas)
