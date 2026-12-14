# CONVENTIONS — drone_chase (v1)

All modules must follow these conventions. To change a convention, update this document first and bump `SCHEMA_VERSION` in `core/io_schema.py`.

## 1. Boundary Principle

Inside `core/`, everything uses **ENU, SI units, radians**. GPS (lat/lon/alt) and NED appear only at three boundaries:
(i) incoming measurements (`Measurement`), (ii) outgoing prediction tables (`PredictionTable`), and (iii) `vehicle_interface` (MAVLink).
All frame transforms go through `core/geo.py`.

## 2. Coordinate Frames

| Frame | Axes | Used In |
|---|---|---|
| **ENU** (internal) | x = East, y = North, z = Up; origin at Origin | EKF, predictor, planner, GUI, sim |
| **NED** (boundary) | N, E, D (D positive down) | `vN/vE/vD`, `sigN/sigE/sigD` columns, MAVLink |
| **FLU** (target & drone body in code) | x forward, y left, z up | follow offset, camera FOV |
| FRD (ArduPilot drone body) | x forward, y right, z down | `vehicle_interface` only |

**Why internal ENU:** mathematical heading `ψ` (CCW from East) directly matches CTRV (`dpE/dt = v cosψ, dpN/dt = v sinψ`); ROS (REP-103), Gazebo, and matplotlib (`x = E, y = N`) are all ENU so GUI/sim need no axis flips.
NED is retained only at boundaries because ArduPilot/MAVLink uses NED.

Vector swap: `(E, N, U) = (vE, vN, −vD)` and `(N, E, D) = (vN_enu, vE_enu, −vU)`.
Note: ENU is fixed at Origin while local NED at the object rotates by meridian convergence `≈ Δλ·sinφ` (`≈ 5×10⁻⁴ rad` over 5 km at 37° latitude). `geo.py` accounts for this accurately when object `(lat, lon)` is passed; otherwise it reduces to an axis swap.

## 3. Units

`m`, `m/s`, `m/s²`, `rad`, `rad/s`, `s`. Degrees (`deg`) appear **only** in `lat_deg`, `lon_deg`, and configuration parameters. Boundary variable names carry unit suffixes: `_m`, `_mps`, `_deg`, `_s`.

## 4. Heading `ψ` and Follow Offset

- **`ψ`** = heading angle in the ENU plane measured **CCW from +East** (top-down) toward +North; radians, wrapped to `[−π, π)`. `ω = dψ/dt > 0` is a left turn.
- **Bearing `β`** (CW from North; ArduPilot NED heading/yaw): `ψ = π/2 − β`. Use `bearing_to_yaw_enu` / `yaw_enu_to_bearing` in `vehicle_interface` only.
- Target `ψ` = body heading = velocity direction when `v > 0` (zero sideslip). When `v ≈ 0`, the EKF holds the previous `ψ` instead of deriving it from velocity.
- Drone offset relative to target in target FLU frame: `[dE, dN]ᵀ = R(ψ)·[dx, dy]ᵀ`, `R(ψ) = [[cosψ, −sinψ], [sinψ, cosψ]]`; `dx > 0` ahead of target (`dx < 0` behind), `dy > 0` left, `h > 0` above.
- Drone yaw follows the same `ψ` convention; with a body-fixed camera (or pitch-only gimbal, §4b), optical-axis azimuth equals drone yaw.

### 4a. Drone Attitude and Fixed Camera (Planner)

- **Attitude from acceleration (differential flatness):** thrust `∥ f = a + d + g·e_z`, where `d = c_d·|v_xy|·v_xy` compensates drag (`drag_per_m = c_d`). `z_b = f/|f|`,
  `x_c = (cosψ, sinψ, 0)`, `y_b = z_b × x_c / |z_b × x_c|`, `x_b = y_b × z_b`. Thrust tilt angle from vertical: `tan β = |f_xy| / f_z`.
- **Pitch/roll (reporting only, not used internally):** `θ_down = atan2(a_fwd + d_fwd, g + a_z)` positive nose-down (ArduPilot: `pitch = −θ_down`);
  `φ = atan2(−(a_left + d_left), g + a_z)` positive right-wing-down (matches ArduPilot sign). `a_fwd`, `a_left` are components along `x_c` and `y_c = (−sinψ, cosψ, 0)`.
- **Horizontal acceleration limit from tilt bound:** `|a_xy + d| ≤ (g + a_z)·tan(tilt_max)` — second-order cone (SOC), with `d` frozen from the previous SCP iterate.
- **Thrust limit (optional, required for fast drones):** `|a + d + g·e_z| ≤ thrust_acc_max_mps2` (`= TWR·g`; `0` disables), also an SOC. Fast drones are also bounded by **terminal speed**
  `v_term = √(min(tanβ·g, √(T²−g²))/c_d)`: the planner caps `v_max` at `0.97·v_term` when needed. Speed bounds are enforced at **both nodes and segment midpoints** (`v` is quadratic in `t`; node-only constraints allow mid-segment overshoot under high acceleration). Preset: `PlannerParams.fpv(v_car_peak, ratio)` (uncalibrated nominal values).
- **Body-fixed camera:** optical axis pitched down by `cam_tilt_deg` from `x_b` (rotation about `y_b`). Camera frame: `x` = optical axis, `y` = left, `z` = up:
  `u_x = cosγ·x_b − sinγ·z_b`, `u_y = y_b`, `u_z = sinγ·x_b + cosγ·z_b`. Viewing pyramid: `|y| ≤ x·tan(H/2 − m)`, `|z| ≤ x·tan(V/2 − m)`
  (`m = fov_margin_deg`). Because body pitch varies with acceleration, effective downward pitch is `cam_tilt + θ_down`; choose `cam_tilt ≈ atan(h/|dx|) − atan(c_d·v²/g)`.
- **GUI convention:** the Drone tab displays **camera pitch = `−cam_tilt_deg`** (negative = pitched down, positive = pitched up, `[−90°, 90°]`); `core/` stores `cam_tilt_deg` (positive = pitched down). Negative `h` (drone below target, e.g., aerial targets) is supported when `min_clear_over_car_m` is lowered accordingly.
- **Yaw:** points toward the target (rate-limited by `yaw_rate_max_dps`). Yaw does not affect point-mass translational dynamics and sits outside the convex optimization.
- **Time in `PlanTable`:** row 0 is the caller-supplied `DroneState` at `t_s`; for a drone with response delay `d`, pass the predicted physical state at `t_now + d` and set `tau_dyn_s = d`. The table outputs **setpoints**: target-dependent quantities (follow point, FOV, safety, `σ`) are evaluated at
  `t + τ`, where `τ = tau_link_s + tau_dyn_s` (physical drone lags setpoint by `τ`). `tau_link_s` accounts only for uncompensated link delay (the EKF already propagates to `t_ref = t_now`).

### 4b. Single-Axis Pitch Gimbal (Default `cam_gimbal = True`)

- **Mechanism:** revolute joint about `y_b` with joint angle `g` (positive = pitched down, same sign as `cam_tilt_deg`); camera axes match §4a with `γ` replaced by `g`:
  `u_x = cos g·x_b − sin g·z_b`, `u_y = y_b`, `u_z = sin g·x_b + cos g·z_b`. `cam_gimbal = False` reverts to body-fixed §4a (`g = cam_tilt_deg`).
- **Meaning of `cam_tilt_deg` with gimbal enabled:** optical-axis depression angle relative to the **horizontal plane** (`0` = level horizon), not relative to `x_b`. GUI still displays camera pitch `= −cam_tilt_deg`.
- **Joint angle (ideal gimbal, `core/camera_mount.py`):** with `A = x_b·e_U`, `B = z_b·e_U`, solve `A·cos g − B·sin g = −sin γ`
  `⇒ g = acos(−sin γ/√(A²+B²)) − atan2(B, A)`, clamped to `[gimbal_min_deg, gimbal_max_deg]` (default `[−90°, 90°]` relative to body).
  At zero roll: `g = γ − θ_down`. Roll is not stabilized (image rolls with body) and yaw follows body; extreme roll may make `γ` unreachable, in which case the closest angle is used.
- **Auto pitch:** gimbal: `γ = atan2(h, √(dx²+dy²))`; fixed camera: subtract body pitch (§4a).
- **Gazebo:** plugin `drone_chase::GimbalLevel` implements the same equation on the `+y` revolute joint of `cam_link`. Real hardware (unverified): ArduPilot servo mount compensates Euler pitch (`g = γ − θ_down`), differing to second order in roll.

## 5. Altitude Datum

- Messages and tables use **`alt_amsl_m`** (AMSL, matching ArduPilot `GLOBAL_POSITION_INT.alt`). Internally `U = alt − alt0` relative to Origin; no other datum is used.
- AMSL is used so coordinates do not depend on per-takeoff home altitude. `vehicle_interface` converts ENU setpoint -> `(lat, lon, alt AMSL)` -> FCU local NED (§6), with local altitude `= alt_amsl − alt_amsl(EKF origin)`.
- MAVROS: `/mavros/global_position/global` (`NavSatFix`) carries **ellipsoid** altitude (MAVROS adds EGM96 geoid undulation, `≈ 25.1 m` at the default Origin), whereas ArduCopter `VFR_HUD.alt` is AMSL. `vehicle_interface` estimates undulation `N = h_ell − h_AMSL` while stationary (ignoring samples with `lat/lon = 0` before EKF origin lock) and computes `alt_AMSL = h_ell − N`.
- `geo.py` treats `alt` as sharing the datum of `alt0` without geoid correction. **All sources (ISAC, sim, SITL, Gazebo) must share the same datum.** If an ISAC node outputs ellipsoidal height, apply the undulation offset before constructing `io_schema` objects; mixing datums introduces tens of meters of vertical error. Geoid height varies slowly enough that a constant offset suffices over several kilometers.

## 6. Shared Origin

- A single Origin `(lat0, lon0, alt0_AMSL)` is stored in `configs/origin.json` and loaded via `Origin.from_json`. It is fixed for a session; changing Origin requires resetting the EKF and planner.
- **Origin = foot of the ISAC station:** `(lat0, lon0)` = station location, `alt0` = ground elevation AMSL at the station.
  The station antenna sits at ENU `(0, 0, h_mast)` (`station.up_m` in `configs/link_*.yaml`, default 15 m), so ground vehicles on flat terrain have `U ≈ 0`. "Base" in GUI readouts refers to the station antenna. Datasets with a different station location override Origin accordingly.
- Gazebo: set world `<spherical_coordinates>` (`lat`, `lon`, `elevation`, `world_frame_orientation = ENU`) equal to Origin.
- ArduPilot SITL: set home = **Origin** (`arducopter --home lat0,lon0,alt0,0` or matching `sim_vehicle.py --custom-location=`), NOT the drone spawn position. With the JSON backend (Gazebo), SITL interprets Gazebo world coordinates as offsets from home (`SIM_JSON.cpp`), so drone GPS = Origin + Gazebo world position (e.g., spawning at `(5, 5)` converts to ENU `(5, 5)`). `scripts/sim_setup/run_chase_sim.sh` reads home from `configs/origin.json` and aborts if the world coordinates disagree.
- Project ENU at Origin differs from ArduPilot local NED (anchored at EKF origin on boot). Drone position is always converted from GPS `(lat, lon, AMSL)` -> project ENU, not taken directly from `/mavros/local_position`.
- **Commands use `LOCAL_NED`** (`SET_POSITION_TARGET_LOCAL_NED` via `/mavros/setpoint_raw/local`, position + velocity + acceleration + yaw): ArduCopter 4.6 handles `SET_POSITION_TARGET_GLOBAL_INT` with `set_destination_posvel` and drops acceleration feedforward (only `LOCAL_NED` supports `posvelaccel`), limiting acceleration/braking to ~2-3 m/s² instead of ~16 m/s².
  EKF local origin is estimated once while stationary from paired `(GPS, local pose)` samples and frozen; ENU setpoints convert accurately to `(lat, lon, alt AMSL)` -> local NED using ArduPilot's flat-earth formula (`Location::get_distance_NE`) to avoid tangent-plane curvature drift. Velocity and acceleration transform project ENU -> setpoint NED -> MAVROS ENU. Restart `vehicle_interface` if the EKF origin ever resets.

## 7. Time

- All `*_s` timestamps are `float64` seconds in **GPST** (continuous, no leap seconds; currently `GPST = UTC + 18 s`, verify IERS Bulletin C for future leap seconds). In simulation, `clock="SIM"` counts seconds from start. Messages and tables carry `clock` and must not mix time scales.
- `float64` at `~1.4×10⁹ s` gives `≈ 2.4×10⁻⁷ s` resolution, well within the `≤ 1 ms` requirement.
- `t_meas_s` = measurement validity timestamp (not receipt time); `t_rx_s` = drone receipt time (optional). Latency = `t_rx − t_meas`. The EKF processes measurements by `t_meas`.
- Relative clock offset `ε` between ISAC and drone causes position error `≈ v·ε` (`30 m/s × 10 ms = 0.3 m`); target `ε ≲ 10 ms` (chrony/PTP with GPS PPS).
- Prediction table: `t_ref_s` = EKF estimate timestamp; rows `k = 1..120` at `t_ref + 0.5·k` (out to `+60 s`, no `k = 0` row).

## 8. Column Names (Prediction Table & Measurement)

| Column | Unit | Meaning |
|---|---|---|
| `t_s` | s | timestamp on `clock` |
| `lat_deg`, `lon_deg` | deg | WGS84 |
| `alt_amsl_m` | m | AMSL |
| `vN_mps`, `vE_mps`, `vD_mps` | m/s | **ground velocity in NED**: N positive North, E positive East, D positive Down (climbing -> `vD < 0`) |
| `sigN_m`, `sigE_m`, `sigD_m` | m | 1σ position uncertainty along N/E/D |
| `sigvN_mps`, `sigvE_mps`, `sigvD_mps` | m/s | 1σ velocity uncertainty along N/E/D |

Uppercase `N, E, D` in column names denote NED axes. Internal ENU variables use `pE, pN, pU, vE, vN, vU`.
`σ` values are square roots of diagonal entries of `P` (invariant under axis permutation); cross-covariances are omitted from the CSV table (save full `P` to `.npz` if needed).
CSVs include `# key=value` header lines (`schema`, `clock`, `t_ref_s`, `alt_datum`, `vel_frame`, `model`).

## 9. EKF Notation

- CTRV state: `x = [pE, pN, v, ψ, ω]`. Measurement: `z = [pE, pN, vE, vN]ᵀ`, `h(x) = [pE, pN, v·cosψ, v·sinψ]`.
- Anisotropic `R`: `Measurement` carries `sigN_m, sigE_m, rho_NE` (N-E correlation arising from range/azimuth ISAC noise); `to_enu` builds the `2×2` `R_pos_en` matrix in `(E, N)` order.
- Altitude `(U, vU)` is filtered separately from the planar state.
