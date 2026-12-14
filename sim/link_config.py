from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path as FsPath
from typing import Any, Dict, List, Optional, Tuple, Union


def _build(cls, d: Optional[Dict[str, Any]], path: str = "", base=None):
    """Construct nested dataclasses from a dict, rejecting unknown keys and inheriting defaults from base."""
    d = dict(d or {})
    base = cls() if base is None else base
    names = {f.name for f in fields(cls)}
    extra = set(d) - names
    if extra:
        raise ValueError(f"unknown keys in '{path or cls.__name__}': {sorted(extra)}; valid: {sorted(names)}")
    kw = {}
    for k, v in d.items():
        cur = getattr(base, k)
        if is_dataclass(cur) and isinstance(v, dict):
            kw[k] = _build(type(cur), v, f"{path}.{k}" if path else k, base=cur)
        elif isinstance(v, str) and isinstance(cur, (int, float)) and not isinstance(cur, bool):
            try:                                   # PyYAML parses unquoted scientific notation like "28.0e9" as str
                kw[k] = float(v)
            except ValueError:
                raise ValueError(f"'{path}.{k}' must be numeric, got {v!r}") from None
        else:
            kw[k] = v
    return replace(base, **kw)


def _to_dict(obj) -> Dict[str, Any]:
    out = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        out[f.name] = _to_dict(v) if is_dataclass(v) else v
    return out


@dataclass(frozen=True)
class StationParams:
    """ISAC base station position in local ENU around Origin (m)."""
    e_m: float = -40.0
    n_m: float = -80.0
    up_m: float = 15.0


@dataclass(frozen=True)
class NoiseParams:
    """Polar measurement noise model relative to the station (range r, azimuth az, elevation el).

    mode "snr": SNR(r) = snr_ref_db - 10 * snr_exponent * log10(r / r_ref_m), scaling
    range, monopulse angle, Doppler, and tangential-velocity sigmas with SNR.
    mode "fixed": constant sigma_r_m, sigma_az_deg, sigma_el_deg, sigma_vr_mps, sigma_vt_mps
    (SNR threshold still applies for coverage).
    """
    mode: str = "snr"
    bandwidth_hz: float = 100e6
    carrier_hz: float = 28e9
    beamwidth_az_deg: float = 5.0
    beamwidth_el_deg: float = 8.0
    monopulse_k: float = 1.6
    t_cpi_s: float = 10e-3
    snr_ref_db: float = 35.0
    r_ref_m: float = 100.0
    snr_exponent: float = 4.0
    snr_max_db: float = 50.0             # SNR saturation cap so sigma does not vanish near the station
    tangential_vel_per_s: float = 0.3
    sigma_r_m: float = 1.0
    sigma_az_deg: float = 0.5
    sigma_el_deg: float = 1.0
    sigma_vr_mps: float = 0.1
    sigma_vt_mps: float = 1.0
    report_sigma_scale: float = 1.0      # Reported sigma scale factor (!= 1 models overconfident or conservative nodes)
    # Reported sigma floors for calibration/systematic errors: sigma_rep^2 = (scale * sigma)^2 + floor^2 (reported only).
    report_sigma_floor_r_m: float = 0.0
    report_sigma_floor_ang_deg: float = 0.0
    min_range_m: float = 5.0


@dataclass(frozen=True)
class BiasChannel:
    """Slow Gauss-Markov bias b' = -b/tau + q*w (tau=None for random walk), clamped to |b| <= max_abs."""
    sigma_per_sqrt_s: float = 0.0
    tau_s: Optional[float] = None
    init_std: float = 0.0
    max_abs: Optional[float] = None


@dataclass(frozen=True)
class BiasParams:
    range_m: BiasChannel = field(default_factory=lambda: BiasChannel(0.05, 60.0, 0.5, 3.0))
    az_deg: BiasChannel = field(default_factory=lambda: BiasChannel(0.01, 60.0, 0.1, 0.5))
    el_deg: BiasChannel = field(default_factory=lambda: BiasChannel(0.01, 60.0, 0.1, 0.5))
    vr_mps: BiasChannel = field(default_factory=lambda: BiasChannel(0.0, None, 0.0, None))


@dataclass(frozen=True)
class BurstLoss:
    """Gilbert-Elliott burst-loss model with per-epoch transitions p_gb (good->bad) and p_bg (bad->good)."""
    p_gb: float = 0.0
    p_bg: float = 0.3
    p_loss_bad: float = 1.0


@dataclass(frozen=True)
class DropParams:
    p_random: float = 0.05
    burst: BurstLoss = field(default_factory=BurstLoss)
    snr_min_db: float = 0.0              # Drop detections below this SNR
    max_range_m: Optional[float] = None
    az_center_deg: Optional[float] = None    # Azimuth coverage center (ENU psi, CCW from East)
    az_halfwidth_deg: float = 180.0
    el_min_deg: float = -90.0
    el_max_deg: float = 90.0
    # Blackout zones: {"shape":"circle","e_m":..,"n_m":..,"radius_m":..} or
    #                 {"shape":"box","e_min_m":..,"e_max_m":..,"n_min_m":..,"n_max_m":..}
    blackout_zones: Tuple[Dict[str, float], ...] = ()
    blackout_times_s: Tuple[Tuple[float, float], ...] = ()     # [(t0, t1), ...] in true simulation time
    p_missing_vel: float = 0.0           # Probability a delivered packet omits velocity
    p_missing_alt: float = 0.0           # Probability a delivered packet omits altitude


@dataclass(frozen=True)
class DelayParams:
    """Transmission delay: base_s + Exp(mean=jitter_mean_s) + optional spike_s (can cause out-of-sequence arrivals)."""
    base_s: float = 0.05
    jitter_mean_s: float = 0.02
    spike_prob: float = 0.0
    spike_s: float = 0.5


@dataclass(frozen=True)
class ClockParams:
    """ISAC clock error relative to drone: eps(t) = offset_s + drift_ppm*1e-6*(t - t0) + random walk (eps > 0 means ISAC leads)."""
    offset_s: float = 0.0
    drift_ppm: float = 0.0
    rw_sigma_s_per_sqrt_s: float = 0.0


@dataclass(frozen=True)
class LinkConfig:
    rate_hz: float = 10.0
    epoch_jitter_s: float = 0.0          # Sampling-epoch Gaussian jitter sigma (clamped to +-0.4 / rate_hz)
    t_first_s: Optional[float] = None    # None starts at beginning of ground truth
    station: StationParams = field(default_factory=StationParams)
    noise: NoiseParams = field(default_factory=NoiseParams)
    bias: BiasParams = field(default_factory=BiasParams)
    drop: DropParams = field(default_factory=DropParams)
    delay: DelayParams = field(default_factory=DelayParams)
    clock: ClockParams = field(default_factory=ClockParams)
    source: str = "isac_sim"

    def __post_init__(self) -> None:
        if not 0.5 <= self.rate_hz <= 200.0:
            raise ValueError("rate_hz should be in [0.5, 200]")
        if self.noise.mode not in ("snr", "fixed"):
            raise ValueError("noise.mode must be 'snr' or 'fixed'")
        if not 0.0 <= self.drop.p_random < 1.0:
            raise ValueError("drop.p_random must be in [0, 1)")
        if self.delay.base_s < 0 or self.delay.jitter_mean_s < 0:
            raise ValueError("delay must be >= 0")

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "LinkConfig":
        d = dict(d or {})
        drop = d.get("drop")
        if isinstance(drop, dict):                     # Convert YAML lists to tuples for frozen/hashable fields
            drop = dict(drop)
            if "blackout_zones" in drop:
                drop["blackout_zones"] = tuple(dict(z) for z in drop["blackout_zones"])
            if "blackout_times_s" in drop:
                drop["blackout_times_s"] = tuple(tuple(map(float, w)) for w in drop["blackout_times_s"])
            d["drop"] = drop
        return _build(cls, d)

    def to_dict(self) -> Dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_file(cls, path: Union[str, FsPath]) -> "LinkConfig":
        p = FsPath(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml
            d = yaml.safe_load(text)
        elif p.suffix.lower() == ".json":
            d = json.loads(text)
        else:
            raise ValueError(f"unsupported format: {p.suffix}")
        return cls.from_dict(d)
