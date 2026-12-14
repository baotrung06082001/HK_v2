# core/ — EKF, Predictor, and Planner

```
MeasurementENU ──Tracker.update──▶ EKF (2D, MotionModel) + AltitudeFilter (1D)
                                       │ state_at(t)
              TrajectoryPredictor.predict(tracker, frame, t_ref) ──▶ PredictionTable (120 rows, GPS/NED) ──▶ CSV
```

Motion models: `models.py` (`MotionModel` interface, `ConstantVelocity`, `ConstantAcceleration`, `CTRV`). Filter: `ekf.py`. Predictor: `predictor.py`. Default config: `configs/tracker_default.yaml`.

```python
from core.ekf import Tracker, TrackerConfig
from core.predictor import TrajectoryPredictor, write_csv
tr = Tracker(TrackerConfig.from_yaml("configs/tracker_default.yaml"), clock="SIM")
for m in stream.pop_until(t_now):                 # in-order or out-of-sequence measurements
    tr.update(m.to_enu(frame))
table = TrajectoryPredictor().predict(tr, frame, t_ref_s=t_now)   # PredictionTable
write_csv(table, "pred.csv")
```

To add a new motion model (e.g., boat, bird, aircraft): subclass `MotionModel` and implement `f, F, Q, h, H, initial_state` (and optionally `normalize, residual, heading, regularize, is_degenerate`); no changes to EKF or predictor are needed. Measurements are always `z = [pE, pN, vE, vN]`; altitude is filtered separately.

## Planner (`planner_api.py`, `planner.py`)

```
Tracker ─▶ TrajectoryPredictor.predict_enu ─▶ ENUPrediction (120 rows + P) ─┐
                                    CarState (k = 0) ───────────────────────┼─▶ SocpPlanner.plan(DroneState, pred, car0, PlannerParams) ─▶ PlanTable
                                    DroneState (p, v, a, yaw) ──────────────┘                                                              (0.1 s: t, p, v, a, yaw, phase, info)
```

```python
from core.planner import SocpPlanner, guided_stream, constraint_report
planner = SocpPlanner(); planner.warmup(prm)         # compile DPP once (~0.3-1 s) outside the control loop
plan = planner.plan(DroneState(t, p, v, yaw, a), pred, car0, prm)   # every 0.5-1 s using drone state at t_apply = t_now + t_solve
plan.info["status"]        # ok | follow | pursuit | fallback_brake ; T_c_s, solve_ms, fov_slack_m, ...
stream = guided_stream(plan, frame, rate_hz=25)       # p, v, a, yaw, yaw_rate (+ lat/lon/alt AMSL, NED, bearing) for vehicle_interface
```

Requires `pip install cvxpy clarabel scipy` (or optional MOSEK). Tests: `tests/test_planner.py`. High-speed FPV drone preset (2-3x faster than target): `PlannerParams.fpv(v_target_peak, ratio)`.
