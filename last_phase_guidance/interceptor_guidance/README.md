# InterceptorGuidance

Image-based interception library: PNG/FOV guidance, ACCELERATE/HOLD speed scheduling, MISS/contact assessment, and moving recovery/reacquisition. The library contains no PX4, MAVSDK, Gazebo, YOLO, GUI, flight launcher, log dataset, demo, or development tests. The simulation/flight-control integration is maintained separately by the simulation team.

## Contents

```text
interceptor_guidance/
    __init__.py       Public imports
    guidance.py       Data types, PNG/FOV, ACCELERATE/HOLD, force conversion
    interception.py   Bbox/IMU outcome monitor, recovery and reacquisition
README.md
requirements.txt
.gitignore
```

## Installation

Use Python 3.10 or newer. Install `requirements.txt` and place this directory on Python's import path (or run your integration from this directory).

```bash
python -m pip install -r requirements.txt
```

Import `interceptor_guidance` from the simulation integration. Importing the library does not connect to a vehicle, read simulation models, or start threads.

## Guidance interface

`guidance.py` provides `Camera`, `TargetObservation`, `InterceptorState`, `GuidanceParams`, `GuidanceResult`, `TruongThinhGuidance`, and `default_params()`. The original center-observation API remains available as `TTSplitAccelerationGuidance.update(observation, camera, state)`.

Supply bbox pixel coordinates `(x1, y1, x2, y2)`, target ID, camera intrinsics and mounting rotation, image dimensions, and the interceptor's synchronized Earth-frame velocity and attitude. Use NED for Earth coordinates and FRD for body coordinates. `R_bc` maps optical camera coordinates into body coordinates; `R_eb` maps body coordinates into Earth coordinates. State and observation times must agree within 1 ms. A single monotonic seconds timebase is required throughout the integration.

`TruongThinhGuidance(default_params()).update_bbox(target_id, timestamp, bbox, camera, state, width, height)` observes the full bbox for speed scheduling before calling the unchanged guidance equations. `bbox=None` resets image history while preserving the speed phase. When using the center-only `update()` interface, call `controller.speed_control.observe_bbox(...)` yourself, as the original integration does. Do not feed the same image twice.

A valid result provides body angular rates in **rad/s** and collective lift in **newtons**. The vehicle adapter converts units and calibrated force to its own command format. No command should be sent from an invalid result. The first frame initializes temporal history; another synchronized frame is needed for guidance. `TTThrustCalibration` is an optional x500 force-conversion model; the simulation team supplies calibration parameters if it uses that vehicle model.

The speed law initially targets 20 m/s using the existing bounded acceleration and jerk limits. HOLD requires a normalized bbox size at least 0.020, at least three observations, a median window of up to five observations, and 0.20 s of confirmation. Clipped observations cannot trigger HOLD. HOLD latches measured interceptor speed and continues guidance steering; it does not freeze attitude.

## MISS/SUCCESS and recovery interface

`interception.py` provides:

- `ContactConfig`, `ContactObserver`: chronological bbox and IMU evidence.
- `LiveMonitor`: event reordering, contact inhibition and target-loss decisions.
- `BrakeConfig`, `BrakeController`: measured-state braking and position hold.
- `ArcConfig`, `SearchConfig`, `CurveConfig`: current recovery parameters.
- `RecoveryCamera`, `BearingMemory`, `CurveBearingMemory`: attitude-compensated last-seen bearing and image candidates, using only own motion and images.
- `CurveController.step(t, velocity, position, yaw)`: moving recovery outputs, stabilization and readiness to hand control back to guidance.
- `RecoveryFault`, `GuidanceResume`: fault and handback types.

`ContactObserver.bbox(t, box)` accepts a bbox or `None` for a live empty frame. `imu_sample(t, sensor_timestamp_us, accel_norm, gyro_norm, valid)` accepts the accelerometer norm in m/s² and gyro norm in rad/s. `classify(t)` returns `SUSPECTED_CONTACT`, `SUSPECTED_MISS`, or `UNKNOWN`, with evidence and data quality. Retain these underlying states. `outcome_status(monitor)` maps the existing latched simulation contact criterion to the display label `SUCCESS`, a suspected miss to `MISS`, and insufficient evidence to `UNKNOWN`.

The defaults preserve the existing classifier, including coincident acceleration and gyro thresholds of 50 m/s² and 5 rad/s plus visual approach evidence. These are the existing simulation assessment thresholds; they are not a validated physical-contact detector.

Recovery uses bbox history and own attitude/position, without target world position, range or velocity. Provide `CurveBearingMemory` with a rotation sampler that returns `(scipy Rotation, bracket_seconds)` at an image time, and a sampler for own NED position. Keep the original fault guards, moving capture confirmation, and fresh synchronized-history requirements before resuming guidance.
