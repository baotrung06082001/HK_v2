"""sim/dataset.py -- generate and load a scenario dataset (ground truth + measurements + metadata).

Each dataset consists of 3 files in `out_dir`:
    <name>_truth.csv   50 Hz ground truth (ENU, SI, rad)              # schema=drone_chase.truth/1
    <name>_meas.csv    ALL measurement epochs (including drops)       # schema=drone_chase.isac_meas/1
    <name>_meta.json   metadata: scenario, link config, seed, Origin, column dictionary, stats, sha256
CSV headers use `# key=value` lines (matching io_schema.PredictionTable.to_csv). Empty cells denote missing values.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path as FsPath
from typing import Dict, Optional, Tuple, Union

import numpy as np

from core.geo import GeoFrame
from core.io_schema import SCHEMA_VERSION
from .link import STATUS_NAMES, LinkResult, run_link
from .link_config import LinkConfig
from .replay import MEAS_SCHEMA, TRUTH_SCHEMA, MeasurementStream, load_truth_csv
from .scenario import Scenario, simulate
from .vehicle import TRUTH_COLUMNS, TruthTrajectory

DATASET_SCHEMA = "drone_chase.dataset/1"

COLUMN_DOC: Dict[str, Dict[str, str]] = {
    "truth": {
        "t_s": "s, simulation time (clock=SIM)", "pE_m": "m, ENU East relative to Origin", "pN_m": "m, ENU North",
        "pU_m": "m, ENU Up (relative to Origin alt0)", "vE_mps": "m/s, ENU", "vN_mps": "m/s, ENU", "vU_mps": "m/s, ENU",
        "speed_mps": "m/s, ground speed = |v|", "psi_rad": "rad, heading psi CCW from +East, [-pi, pi)",
        "omega_rad_s": "rad/s, dpsi/dt (> 0 left turn)", "a_long_mps2": "m/s^2, true longitudinal acceleration",
        "a_lat_mps2": "m/s^2, lateral acceleration = v * omega", "delta_rad": "rad, front-wheel steering angle",
    },
    "meas": {
        "seq": "epoch index (sampling order); differs from arrival order when out-of-sequence",
        "t_true_s": "s, true validity timestamp (evaluation only; EKF must not use)",
        "status": "0 arrived; 1 random drop; 2 burst drop; 3 out of coverage; 4 blackout; 5 low SNR",
        "snr_db": "dB", "r_m": "m, true station-to-target range", "az_rad": "rad, ENU azimuth (CCW from East)",
        "el_rad": "rad, elevation angle", "true_pE_m": "m", "true_pN_m": "m", "true_pU_m": "m",
        "true_vE_mps": "m/s", "true_vN_mps": "m/s", "true_vU_mps": "m/s",
        "sig_r_m": "m, true modeled range sigma", "sig_az_rad": "rad", "sig_el_rad": "rad",
        "sig_vr_mps": "m/s", "sig_vt_mps": "m/s, tangential velocity sigma",
        "bias_r_m": "m, true slow range bias", "bias_az_rad": "rad", "bias_el_rad": "rad", "bias_vr_mps": "m/s",
        "clock_eps_s": "s, eps = ISAC clock - drone clock", "delay_s": "s, true transmission delay (t_rx - t_true)",
        "t_meas_s": "s, ISAC-reported timestamp = t_true + eps", "t_rx_s": "s, drone reception time (drone clock)",
        "arrival_rank": "arrival order (0, 1, ...); -1 if dropped",
        "lat_deg": "deg WGS84", "lon_deg": "deg WGS84", "alt_amsl_m": "m AMSL (empty if missing)",
        "vN_mps": "m/s NED (measured)", "vE_mps": "m/s NED (measured)", "vD_mps": "m/s NED, D positive down (measured)",
        "sigN_m": "m, reported sigma", "sigE_m": "m", "sigD_m": "m", "rho_NE": "N-E position error correlation",
        "sigvN_mps": "m/s, reported marginal sigma", "sigvE_mps": "m/s", "sigvD_mps": "m/s",
    },
}


@dataclass
class Dataset:
    name: str
    truth: TruthTrajectory
    link: Optional[LinkResult]            # None when loaded from disk
    epochs: "object"                      # pandas.DataFrame epoch table
    stream: MeasurementStream
    meta: Dict
    paths: Dict[str, FsPath]


def _sha256(p: FsPath) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_csv(path: FsPath, header: Dict[str, str], df) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        for k, v in header.items():
            f.write(f"# {k}={v}\n")
        df.to_csv(f, index=False, na_rep="", lineterminator="\n")


def generate_dataset(
    scn: Scenario, link_cfg: LinkConfig, frame: GeoFrame, out_dir: Union[str, FsPath],
    name: Optional[str] = None, seed: Optional[int] = None,
) -> Dataset:
    """Run scenario -> truth, pass through link model -> measurements, and write 3 files. Identical (scn, link_cfg, frame, seed) produces byte-identical output."""
    name = name or scn.name
    seed = scn.seed if seed is None else int(seed)
    out = FsPath(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    truth = simulate(scn)
    res = run_link(truth, link_cfg, frame, seed)
    return _write_dataset(name, scn, link_cfg, frame, seed, truth, res, out)


def generate_from_truth(
    truth: TruthTrajectory, link_cfg: LinkConfig, frame: GeoFrame, out_dir: Union[str, FsPath],
    name: str, seed: int = 0,
) -> Dataset:
    """Same as generate_dataset, using an external truth trajectory (e.g., load_truth_csv from MATLAB)."""
    out = FsPath(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = run_link(truth, link_cfg, frame, seed)
    return _write_dataset(name, None, link_cfg, frame, seed, truth, res, out)


def _write_dataset(name, scn, link_cfg, frame, seed, truth, res, out: FsPath) -> Dataset:
    o = frame.origin
    common = {"clock": truth.clock, "origin_lat_deg": repr(o.lat_deg), "origin_lon_deg": repr(o.lon_deg),
              "origin_alt_m": repr(o.alt_m), "alt_datum": o.alt_datum}
    paths = {"truth": out / f"{name}_truth.csv", "meas": out / f"{name}_meas.csv", "meta": out / f"{name}_meta.json"}
    _write_csv(paths["truth"], {"schema": TRUTH_SCHEMA, **common, "frame": "ENU", "scenario": name,
                                "dt_s": repr(truth.dt_s), "ref_point": "rear_axle"}, truth.to_dataframe())
    _write_csv(paths["meas"], {"schema": MEAS_SCHEMA, **common, "frame": "geodetic_NED", "source": link_cfg.source,
                               "seed": str(seed), "rate_hz": repr(link_cfg.rate_hz)}, res.epochs)
    d = res.epochs
    meta = {
        "schema": DATASET_SCHEMA, "name": name, "io_schema_version": SCHEMA_VERSION, "seed": seed,
        "clock": truth.clock, "alt_datum": o.alt_datum,
        "origin": {"lat_deg": o.lat_deg, "lon_deg": o.lon_deg, "alt_m": o.alt_m},
        "conventions": "docs/CONVENTIONS.md v1: internal ENU; GPS/NED measurements; psi CCW from East; SIM time",
        "scenario": scn.to_dict() if scn is not None else {"source": "external truth CSV", **(truth.meta or {})},
        "vehicle": (truth.meta or {}).get("vehicle"), "link": link_cfg.to_dict(),
        "files": {k: {"name": paths[k].name, "sha256": _sha256(paths[k])} for k in ("truth", "meas")},
        "columns": {"truth": {c: COLUMN_DOC["truth"][c] for c in TRUTH_COLUMNS},
                    "meas": {c: COLUMN_DOC["meas"].get(c, "") for c in d.columns}},
        "status_codes": {str(k): v for k, v in STATUS_NAMES.items()},
        "stats": {
            "truth": {"n_samples": len(truth), "dt_s": truth.dt_s, "duration_s": truth.t1_s - truth.t0_s,
                      "max_speed_mps": float(truth.speed_mps.max()),
                      "max_abs_a_lat_mps2": float(np.abs(truth.a_lat_mps2).max()),
                      "path_length_m": float(np.sum(np.hypot(np.diff(truth.pE_m), np.diff(truth.pN_m))))},
            "link": res.stats(),
        },
        "notes": ["t_true_s, true_*, sig_*, bias_*, clock_eps_s, delay_s, snr_db are for evaluation only -- do not feed to EKF.",
                  "Messages carry marginal velocity sigmas only (cross-correlations dropped); position carries rho_NE.",
                  "Arrival order = sorted by t_rx_s (arrival_rank column); sampling order = seq."],
    }
    paths["meta"].write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return Dataset(name, truth, res, d, MeasurementStream.from_link(res), meta, paths)


def load_dataset(meta_or_dir: Union[str, FsPath], name: Optional[str] = None, frame: Optional[GeoFrame] = None,
                 verify_hash: bool = True) -> Dataset:
    """Load a dataset from `<name>_meta.json` (or a directory containing a single *_meta.json or specified by name)."""
    import pandas as pd
    from .replay import load_measurements_csv

    p = FsPath(meta_or_dir)
    if p.is_dir():
        cand = [p / f"{name}_meta.json"] if name else sorted(p.glob("*_meta.json"))
        if len(cand) != 1 or not cand[0].exists():
            raise ValueError(f"could not uniquely resolve *_meta.json in {p} (specify name=...)")
        p = cand[0]
    meta = json.loads(p.read_text(encoding="utf-8"))
    if meta.get("schema") != DATASET_SCHEMA:
        raise ValueError(f"dataset schema mismatch: {meta.get('schema')}")
    paths = {k: p.parent / v["name"] for k, v in meta["files"].items()}
    paths["meta"] = p
    if verify_hash:
        for k, v in meta["files"].items():
            if _sha256(paths[k]) != v["sha256"]:
                raise ValueError(f"sha256 mismatch for {paths[k].name} (file modified?)")
    # dataset truth CSV has all columns -> load verbatim for exact round-trip without spline resampling
    truth = TruthTrajectory.from_dataframe(
        pd.read_csv(paths["truth"], comment="#", float_precision="round_trip"), clock=meta["clock"], meta=meta["scenario"])
    stream = load_measurements_csv(paths["meas"], frame)
    epochs = pd.read_csv(paths["meas"], comment="#", float_precision="round_trip")
    return Dataset(meta["name"], truth, None, epochs, stream, meta, paths)
