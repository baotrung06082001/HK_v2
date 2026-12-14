"""Image guidance, ACCELERATE/HOLD."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
import math
import numpy as np

TT_SCENARIO_NAME = "baseline"
TT_SCENARIO_STAGE = "initial_route"
TT_KY = 5.0
TT_KZ = 5.0
TT_KA_M_S_PER_UPDATE = 0.015
TT_KP = 0.25
TT_KD = 0.05
TT_VERTICAL_FOV_ENABLED = False
TT_MIN_SPEED_M_S = 15.0
TT_MAX_SPEED_M_S = 25.0
TT_SPEED_ACCEL_M_S2 = 2.0
TT_FALLBACK_ACCEL_M_S2 = 1.0
TT_HOLD_BBOX_SIZE = 0.020
TT_HOLD_CONFIRM_S = 0.20
TT_SPEED_LOSS_FILTER_TAU_S = 1.0
TT_ALLOCATED_ACCEL_JERK_M_S3 = 4.0
TT_TRACK_SPEED_M_S = 20.0
TT_SPEED_RESPONSE_TIME_S = 1.0
TT_TURN_FILTER_MIN_TAU_S = 0.04
TT_TURN_FILTER_MAX_TAU_S = 0.20
TT_TURN_NOISE_WINDOW_S = 0.30
TT_SPEED_ACCEL_JERK_M_S3 = 1.0
TT_SPEED_SLEW_MAX_DT_S = 0.10
TT_MAX_BODY_RATE_DEG_S = 45.0
TT_MASS_KG = 2.1143076923
TT_MAX_LIFT_N = 24.0
TT_CORE_MAX_ACCEL_M_S2 = 5.0
TT_VALIDATED_HOVER_NORM = 0.738268256187439
TT_RATE_MAX_SETPOINT_AGE_S = 0.20
TT_TELEMETRY_HZ = 20.0
TT_MAX_SAMPLE_BRACKET_S = 0.25
TT_MAX_OBSERVATION_AGE_S = 0.25
_EPS = 1e-9


@dataclass
class TargetObservation:
    """INPUT from the tracking module; pixel coordinates use the camera image."""

    target_id: str | int  # Tracking module: identity used to reset old target history.
    timestamp: float  # Camera/tracking module: image capture time, seconds.
    u: float  # Tracking module: target-center horizontal pixel coordinate.
    v: float  # Tracking module: target-center vertical pixel coordinate.


@dataclass
class Camera:
    """INPUT from camera calibration and camera mounting on the UAV."""

    fx: float  # Calibration: horizontal focal length, pixels.
    fy: float  # Calibration: vertical focal length, pixels.
    cx: float  # Calibration: principal-point horizontal coordinate, pixels.
    cy: float  # Calibration: principal-point vertical coordinate, pixels.
    R_bc: np.ndarray  # Camera mounting: rotation from camera frame to body frame, 3x3.


@dataclass
class InterceptorState:
    """INPUT from the UAV state estimator, aligned with the camera observation."""

    timestamp: float  # State estimator: state time, seconds; match image capture time.
    velocity_e: np.ndarray  # State estimator: 3D velocity in Earth frame, m/s.
    R_eb: np.ndarray  # State estimator: rotation from body frame to Earth frame, 3x3.


@dataclass
class GuidanceParams:
    """INPUT configuration: tune gains; supply UAV mass, limits, and axis conventions."""

    Ky: float  # Tune in simulation/tests: vertical PNG gain, Eq. (9), unitless.
    Kz: float  # Tune in simulation/tests: horizontal PNG gain, Eq. (9), unitless.
    ka: float  # Tune in simulation/tests: speed increment per update, Eq. (14), m/s.
    kp: float  # Tune in simulation/tests: FOV proportional gain on ex, Eq. (13).
    kd: float  # Tune in simulation/tests: FOV derivative gain on ex_dot, Eq. (13).

    mass: float  # Measure from UAV specification: total mass, kg.
    gravity_vector_e: np.ndarray  # Coordinate convention: signed gravity in Earth frame, m/s^2.
    max_speed: float  # UAV performance limit: desired speed, m/s.
    max_acceleration: float  # UAV performance limit: desired acceleration, m/s^2.
    max_angular_rate: float  # Flight-controller limit: body rate, rad/s.
    max_lift: float  # Propulsion limit: lift force, N.
    body_lift_axis_b: np.ndarray  # Body-frame convention: unit vector along positive lift.
    fov_axis_index: int  # Body-rate convention: component for FOV correction (0/1/2).
    min_speed: float = 0.0  # Optional speed goal floor.
    speed_accel_limit: float = math.inf  # Optional speed-reference slew, m/s².
    # Speed-schedule limits. Defaults equal the original module constants (behaviour unchanged);
    # the integrator may override them, e.g. to follow its own platform limits.
    track_speed: float = TT_TRACK_SPEED_M_S  # Speed goal while ACCELERATE, m/s.
    speed_accel: float = TT_SPEED_ACCEL_M_S2  # Cap on the axial speed-channel acceleration, m/s^2.
    speed_accel_jerk: float = TT_SPEED_ACCEL_JERK_M_S3  # Slew of the speed-channel request, m/s^3.
    allocated_accel_jerk: float = TT_ALLOCATED_ACCEL_JERK_M_S3  # Slew of the allocated acceleration, m/s^3.
    hold_bbox_size: float = TT_HOLD_BBOX_SIZE  # Normalised bbox size that triggers HOLD.
    hold_confirm_s: float = TT_HOLD_CONFIRM_S  # Time the bbox must stay that large, s.


@dataclass
class GuidanceResult:
    """OUTPUT from update(); final commands are None if unavailable; debug may remain."""

    valid: bool  # Guidance: True only when both flight-controller commands are ready.
    reason: str = ""  # Guidance: why a command is unavailable when valid is False.
    desired_angular_velocity_b: np.ndarray | None = None  # FINAL: Eq. (23), body frame, rad/s.
    desired_lift: float | None = None  # FINAL: required-force projection, N.
    los_e: np.ndarray | None = None  # Debug: image pixel + R_bc + R_eb, Eq. (5), unit vector.
    qy: float | None = None  # Debug: vertical LOS angle from los_e, Eq. (7), rad.
    qz: float | None = None  # Debug: horizontal LOS angle from los_e, Eq. (7), rad.
    desired_velocity_e: np.ndarray | None = None  # Debug: PNG angles + speed, Eq. (10), m/s.
    desired_acceleration_e: np.ndarray | None = None  # Debug: velocity difference / dt, Eq. (17), m/s^2.
    desired_lift_direction_e: np.ndarray | None = None  # Debug: ad - gravity, Eq. (18), unit vector.
    omega_attitude_b: np.ndarray | None = None  # Debug: attitude correction, Eq. (22), rad/s.
    omega_fov_b: np.ndarray | None = None  # Debug: image-error correction, Eq. (13), rad/s.


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _unit(vector):
    magnitude = np.linalg.norm(vector)
    if magnitude < _EPS:
        raise ValueError("cannot normalize a near-zero vector")
    return vector / magnitude


def _angle_diff(current, previous):
    return (current - previous + np.pi) % (2 * np.pi) - np.pi


def _limit_norm(vector, limit):
    magnitude = np.linalg.norm(vector)
    return vector if magnitude <= limit else vector * (limit / magnitude)


def _vex(skew):
    """Inverse of the 3D cross-product matrix."""
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]])


def _rotation_between(source, destination):
    """Shortest rotation taking one unit vector to another."""
    cosine = np.clip(np.dot(source, destination), -1.0, 1.0)
    axis = np.cross(source, destination)
    axis_length = np.linalg.norm(axis)
    if axis_length < _EPS:
        if cosine > 0:
            return np.eye(3)
        basis = np.eye(3)[np.argmin(np.abs(source))]
        axis = _unit(np.cross(source, basis))
    else:
        axis /= axis_length

    phi = np.arccos(cosine)
    x, y, z = axis
    cross_matrix = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(phi) * cross_matrix + (1 - np.cos(phi)) * (cross_matrix @ cross_matrix)


class InterceptorGuidance:
    """One target stream; previous_* stores the last usable frame for Eq. (9)/(13)."""

    def __init__(self, params: GuidanceParams):
        self.params = params
        self.reset()

    def reset(self):
        """Clear previous-frame values; None means no history is available."""
        self.previous_target_id = None  # Previous tracked target ID.
        self.previous_timestamp = None  # Previous frame time, seconds.
        self.previous_qy = None  # Previous vertical LOS angle, rad.
        self.previous_qz = None  # Previous horizontal LOS angle, rad.
        self.previous_ry = None  # Previous vertical velocity angle, rad.
        self.previous_rz = None  # Previous horizontal velocity angle, rad.
        self.previous_ex = None  # Previous normalized horizontal image error.

    def shape_acceleration(self, png_acceleration, state, dt):
        """Identity for the base core; subclasses may supply explicit extensions."""
        return png_acceleration

    def update(
        self,
        observation: TargetObservation,
        camera: Camera,
        state: InterceptorState,
    ) -> GuidanceResult:
        if observation.target_id != self.previous_target_id:
            self.reset()
            self.previous_target_id = observation.target_id

        if abs(observation.timestamp - state.timestamp) > 1e-3:
            return GuidanceResult(False, "observation and state timestamps differ by more than 1 ms")
        if camera.fx <= 0 or camera.fy <= 0:
            return GuidanceResult(False, "camera focal lengths must be positive")
        if self.params.fov_axis_index not in (0, 1, 2):
            return GuidanceResult(False, "fov_axis_index must be 0, 1, or 2")

        if (not math.isfinite(self.params.min_speed) or not math.isfinite(self.params.max_speed)
                or not 0. <= self.params.min_speed <= self.params.max_speed):
            return GuidanceResult(False, "invalid desired speed limits")
        if math.isnan(self.params.speed_accel_limit) or self.params.speed_accel_limit <= 0.:
            return GuidanceResult(False, "invalid speed acceleration limit")
        timestamp = observation.timestamp
        if self.previous_timestamp is not None and timestamp <= self.previous_timestamp:
            return GuidanceResult(False, "timestamp must increase")

        # Normalized image error from tracking pixel + camera calibration.
        ex = (observation.u - camera.cx) / camera.fx
        ey = (observation.v - camera.cy) / camera.fy

        # Eq. (5): unit LOS in camera, body, then Earth frame; no target depth.
        los_c = _unit(np.array([ex, ey, 1.0]))
        los_b = camera.R_bc @ los_c
        los_e = _unit(state.R_eb @ los_b)

        # Eq. (7): LOS angles.
        qy = np.arctan2(los_e[2], np.hypot(los_e[0], los_e[1]))
        qz = np.arctan2(los_e[0], los_e[1])

        # Eq. (8): speed and direction from state estimator's Earth-frame velocity.
        velocity_e = np.asarray(state.velocity_e, dtype=float)
        current_speed = np.linalg.norm(velocity_e)
        if current_speed < _EPS:
            self.reset()
            self.previous_target_id = observation.target_id
            return GuidanceResult(False, "interceptor speed is too small for velocity angles", los_e=los_e, qy=qy, qz=qz)
        nv = velocity_e / current_speed
        ry = np.arctan2(nv[2], np.hypot(nv[0], nv[1]))
        rz = np.arctan2(nv[0], nv[1])

        if self.previous_timestamp is None:
            self.previous_timestamp = timestamp
            self.previous_qy, self.previous_qz = qy, qz
            self.previous_ry, self.previous_rz = ry, rz
            self.previous_ex = ex
            return GuidanceResult(False, "first frame initializes temporal state", los_e=los_e, qy=qy, qz=qz)

        dt = timestamp - self.previous_timestamp
        p = self.params

        # Eq. (9): desired velocity angles from current/previous LOS and previous velocity angles.
        ryd = self.previous_ry + p.Ky * _angle_diff(qy, self.previous_qy)
        rzd = self.previous_rz + p.Kz * _angle_diff(qz, self.previous_qz)

        # Eq. (10): desired direction and speed; ka is a per-update speed increment.
        nvd = np.array([np.cos(ryd) * np.sin(rzd), np.cos(ryd) * np.cos(rzd), np.sin(ryd)])
        speed_goal = min(max(current_speed + p.ka, p.min_speed), p.max_speed)
        speed_step = p.speed_accel_limit * min(dt, TT_SPEED_SLEW_MAX_DT_S)
        # Keep measured velocity intact: only slew the requested speed magnitude.
        desired_speed = min(current_speed + float(np.clip(speed_goal-current_speed,
                                                          -speed_step, speed_step)), p.max_speed)
        desired_velocity_e = desired_speed * nvd

        # Eq. (17): desired acceleration from desired/current velocity and frame interval dt.
        desired_acceleration_e = _limit_norm((desired_velocity_e - velocity_e) / dt, p.max_acceleration)
        desired_acceleration_e = self.shape_acceleration(desired_acceleration_e, state, dt)

        # Eq. (18): desired lift direction from acceleration minus gravity;
        # current lift direction from attitude and configured body lift axis.
        lift_vector_e = desired_acceleration_e - p.gravity_vector_e
        if np.linalg.norm(lift_vector_e) < _EPS:
            return GuidanceResult(False, "desired lift direction is undefined", los_e=los_e, qy=qy, qz=qz)
        desired_lift_direction_e = _unit(lift_vector_e)
        current_lift_direction_e = _unit(state.R_eb @ p.body_lift_axis_b)

        # Eq. (19): minimal tilt R_tilt; Rd is the desired Earth-frame attitude.
        R_tilt = _rotation_between(current_lift_direction_e, desired_lift_direction_e)
        Rd = R_tilt @ state.R_eb

        # Eq. (22): full 3D body-frame attitude angular rate.
        omega_attitude_b = -_vex(Rd.T @ state.R_eb - state.R_eb.T @ Rd)

        # Eq. (13): ex_dot from consecutive images; FOV rate on configured body axis.
        ex_dot = (ex - self.previous_ex) / dt
        omega_fov_b = np.zeros(3)
        omega_fov_b[p.fov_axis_index] = p.kp * ex + p.kd * ex_dot

        # Eq. (23): FINAL body angular rate after summation and norm limit.
        desired_angular_velocity_b = _limit_norm(omega_attitude_b + omega_fov_b, p.max_angular_rate)
        # Eq. (23) prints a dimensionally inconsistent lift expression if ad is
        # acceleration (Eq. 17); use the consistent force m * (ad - g).
        required_force_e = p.mass * lift_vector_e
        # FINAL lift in N: project force onto current lift axis, then clamp.
        desired_lift = float(np.clip(np.dot(current_lift_direction_e, required_force_e), 0, p.max_lift))

        self.previous_timestamp = timestamp
        self.previous_qy, self.previous_qz = qy, qz
        self.previous_ry, self.previous_rz = ry, rz
        self.previous_ex = ex

        return GuidanceResult(
            True,
            desired_angular_velocity_b=desired_angular_velocity_b,
            desired_lift=desired_lift,
            los_e=los_e,
            qy=float(qy),
            qz=float(qz),
            desired_velocity_e=desired_velocity_e,
            desired_acceleration_e=desired_acceleration_e,
            desired_lift_direction_e=desired_lift_direction_e,
            omega_attitude_b=omega_attitude_b,
            omega_fov_b=omega_fov_b,
        )


def tt_allocate_acceleration(turn, speed, gravity, mass, max_acceleration, max_lift):
    """Scale the combined request into acceleration/collective-force budgets.

    Scaling preserves the split and never reverses its nonnegative speed term.
    Force bound uses m*||a-g||, before projection onto the current lift axis.
    This is a model constraint, not a measured actuator-force guarantee.
    """
    turn, speed, gravity = (np.asarray(x, dtype=float) for x in (turn, speed, gravity))
    if (any(x.shape != (3,) or not np.all(np.isfinite(x)) for x in (turn,speed,gravity))
            or not all(math.isfinite(x) and x>0 for x in (mass,max_acceleration,max_lift))):
        raise ValueError("Invalid acceleration allocation input")
    radius = max_lift/mass
    if radius < np.linalg.norm(gravity):
        raise ValueError("Lift budget cannot support hover")
    combined = turn+speed
    norm = float(np.linalg.norm(combined))
    scale = min(1.,max_acceleration/norm) if norm>1e-12 else 1.
    if norm>1e-12:
        dot = float(np.dot(combined,gravity))
        discriminant = max(0., dot*dot+norm*norm*(radius*radius-float(np.dot(gravity,gravity))))
        force_scale = (dot+math.sqrt(discriminant))/(norm*norm)
        scale = max(0.,min(scale,force_scale))
    return scale*combined, scale


def tt_allocate_priority_acceleration(turn, speed, gravity, mass, max_acceleration, max_lift):
    """Fit steering first, then add only feasible non-braking speed acceleration."""
    turn_used,turn_scale = tt_allocate_acceleration(turn,np.zeros(3),gravity,
                                                    mass,max_acceleration,max_lift)
    speed = np.asarray(speed,dtype=float)
    gravity = np.asarray(gravity,dtype=float)
    if speed.shape!=(3,) or not np.all(np.isfinite(speed)):
        raise ValueError("Invalid speed acceleration vector")
    norm_sq = float(np.dot(speed,speed))
    speed_scale = 1.0
    if norm_sq>1e-20:
        for origin,radius in ((turn_used,max_acceleration), (turn_used-gravity,max_lift/mass)):
            b = float(np.dot(origin,speed))
            c = float(np.dot(origin,origin)-radius*radius)
            root = (-b+math.sqrt(max(0.,b*b-norm_sq*c)))/norm_sq
            speed_scale = max(0.,min(speed_scale,root))
    return turn_used+speed_scale*speed,turn_scale,speed_scale


class TTSpeedSchedule:
    """Speed-only state survives bbox/PNG history resets; no target GT inputs."""
    def __init__(self,params=None):
        self.p=params if params is not None else default_params()
        self.reset()

    def reset(self):
        self.phase="ACCELERATE"
        self.held_speed=None
        self.acceleration_request=0.
        self.loss_estimate=0.
        self.last_allocated=0.
        self.last_speed=None
        self.last_speed_t=None
        self.last_total_acceleration=np.zeros(3)
        self.near_since=None
        self.last_bbox_t=None
        self.bbox_sizes=deque(maxlen=5)
        self.capture_speeds=deque(maxlen=5)
        self.bbox_size=None
        self.slew_fraction=1.
        self.constraint_overrode_slew=False

    @property
    def target_speed(self):
        return self.p.track_speed if self.held_speed is None else self.held_speed

    def observe_bbox(self,coordinates,width,height,timestamp,speed):
        if self.phase=="HOLD":return
        if self.last_bbox_t is not None and timestamp<=self.last_bbox_t:return
        if self.last_bbox_t is not None and timestamp-self.last_bbox_t>TT_MAX_SAMPLE_BRACKET_S:
            self.near_since=None;self.bbox_sizes.clear();self.capture_speeds.clear()
        self.last_bbox_t=timestamp
        x1,y1,x2,y2=coordinates
        if (not all(math.isfinite(x) for x in (*coordinates,speed,timestamp,width,height))
                or width<=0 or height<=0 or speed<=0
                or x1<=1 or y1<=1 or x2>=width-2 or y2>=height-2
                or x2<x1 or y2<y1):
            self.near_since=None;self.bbox_sizes.clear();self.capture_speeds.clear()
            return
        size=max((x2-x1+1)/width,(y2-y1+1)/height)
        self.bbox_sizes.append(size);self.capture_speeds.append(speed)
        self.bbox_size=float(np.median(self.bbox_sizes))
        if len(self.bbox_sizes)>=3 and self.bbox_size>=self.p.hold_bbox_size:
            if self.near_since is None:self.near_since=timestamp
            if timestamp-self.near_since>=self.p.hold_confirm_s:
                self.phase="HOLD"
                self.held_speed=float(np.median(self.capture_speeds))
                print(f"[TT_SPEED_PHASE] ACCELERATE -> HOLD: bbox_size={self.bbox_size:.4f}, "
                      f"held_speed={self.held_speed:.2f}m/s; no requested braking")
        else:self.near_since=None

    def pause_observation(self):
        # Do not learn drag across a gap/control-mode switch or retain partial confirmation.
        self.last_speed=self.last_speed_t=None
        self.near_since=None;self.last_bbox_t=None
        self.bbox_sizes.clear();self.capture_speeds.clear()

    def request(self,speed,timestamp,dt):
        elapsed=min(max(dt,0.),TT_SPEED_SLEW_MAX_DT_S)
        if self.last_speed_t is not None:
            interval=timestamp-self.last_speed_t
            if 1e-4<interval<=TT_MAX_SAMPLE_BRACKET_S:
                measured_accel=(speed-self.last_speed)/interval
                observed_loss=float(np.clip(self.last_allocated-measured_accel,0.,self.p.speed_accel))
                beta=1.-math.exp(-min(interval,TT_SPEED_SLEW_MAX_DT_S)/TT_SPEED_LOSS_FILTER_TAU_S)
                self.loss_estimate+=beta*(observed_loss-self.loss_estimate)
        self.last_speed=speed;self.last_speed_t=timestamp
        requested=float(np.clip((self.target_speed-speed)/TT_SPEED_RESPONSE_TIME_S+self.loss_estimate,
                                0.,self.p.speed_accel))
        step=self.p.speed_accel_jerk*elapsed
        self.acceleration_request+=float(np.clip(requested-self.acceleration_request,-step,step))
        return self.acceleration_request

    def slew_allocated(self,target,velocity,dt,params):
        # The acceleration ball and force ball are convex: blending feasible endpoints stays feasible.
        previous,_=tt_allocate_acceleration(self.last_total_acceleration,np.zeros(3),
            params.gravity_vector_e,params.mass,params.max_acceleration,params.max_lift)
        delta=target-previous
        norm=float(np.linalg.norm(delta))
        elapsed=min(max(dt,0.),TT_SPEED_SLEW_MAX_DT_S)
        fraction=min(1.,self.p.allocated_accel_jerk*elapsed/norm) if norm>1e-12 else 1.
        direction=velocity/np.linalg.norm(velocity)
        before=float(np.dot(previous,direction));after=float(np.dot(target,direction))
        required=0.
        if before<0. and after>before:required=max(required,-before/(after-before))
        # The2m/s2 cap bounds the requested speed channel, not re-projected
        # memory of a changing3-D turning vector. Do not snap to target merely
        # because that projection briefly exceeds2; total acceleration stays bounded.
        required=float(np.clip(required,0.,1.))
        self.constraint_overrode_slew=required>fraction+1e-9
        fraction=max(fraction,required)
        result=previous+fraction*delta
        self.slew_fraction=fraction
        self.last_total_acceleration=result.copy()
        self.last_allocated=max(0.,float(np.dot(result,direction)))
        return result

    def synchronize_fallback(self,acceleration,velocity,dt,params):
        # Seed recovery from the live velocity ramp, never old body-rate commands.
        feasible,_=tt_allocate_acceleration(acceleration,np.zeros(3),params.gravity_vector_e,
            params.mass,params.max_acceleration,params.max_lift)
        self.last_total_acceleration=feasible
        norm=float(np.linalg.norm(velocity))
        axial=0. if norm<1e-9 else float(np.dot(feasible,velocity/norm))
        axial=float(np.clip(axial,0.,self.p.speed_accel))
        step=self.p.speed_accel_jerk*min(max(dt,0.),TT_SPEED_SLEW_MAX_DT_S)
        self.acceleration_request+=float(np.clip(axial-self.acceleration_request,-step,step))
        self.last_allocated=axial
        self.last_speed=self.last_speed_t=None


class TTSplitAccelerationGuidance(InterceptorGuidance):
    """PNG steering plus a bounded non-braking speed channel; experimental."""
    def __init__(self,params):
        self.speed_control=TTSpeedSchedule(params)
        super().__init__(params)

    @property
    def speed_accel_request(self):
        return self.speed_control.acceleration_request

    def reset(self):
        # PNG/FOV/filter history resets; speed-only state has a separate lifecycle.
        super().reset()
        self.filtered_turn = np.zeros(3)
        self.turn_trend = np.zeros(3)
        self.previous_raw_turn = None
        self.turn_noise_power = 0.0
        self.split_trace = {}

    def shape_acceleration(self, png_acceleration, state, dt):
        velocity = np.asarray(state.velocity_e,dtype=float)
        speed = float(np.linalg.norm(velocity))
        direction = velocity/speed
        # Project out PNG's tangential component, including incidental braking.
        turn = png_acceleration-direction*float(np.dot(png_acceleration,direction))
        raw_turn = np.array(turn,copy=True)
        elapsed = min(max(dt,0.),TT_SPEED_SLEW_MAX_DT_S)
        beta = 1.-math.exp(-elapsed/TT_TURN_NOISE_WINDOW_S)
        innovation_power = (float(np.dot(turn,turn)) if self.previous_raw_turn is None else
                            float(np.dot(turn-self.previous_raw_turn,turn-self.previous_raw_turn))/2.)
        self.turn_noise_power += beta*(innovation_power-self.turn_noise_power)
        self.turn_trend += beta*(turn-self.turn_trend)
        noise = math.sqrt(max(0.,self.turn_noise_power))
        noise_ratio = noise/(noise+float(np.linalg.norm(self.turn_trend))+1e-6)
        tau = TT_TURN_FILTER_MIN_TAU_S+(TT_TURN_FILTER_MAX_TAU_S-TT_TURN_FILTER_MIN_TAU_S)*noise_ratio
        alpha = 1.-math.exp(-elapsed/tau)
        self.filtered_turn += alpha*(turn-self.filtered_turn)
        # A changing velocity direction must not turn filter memory into braking.
        self.filtered_turn -= direction*float(np.dot(self.filtered_turn,direction))
        self.previous_raw_turn = raw_turn
        turn = self.filtered_turn.copy()
        requested=self.speed_control.request(speed,state.timestamp,dt)
        speed_component=requested*direction
        acceleration_goal,turn_scale,speed_scale = tt_allocate_priority_acceleration(turn,speed_component,
            self.params.gravity_vector_e,self.params.mass,self.params.max_acceleration,self.params.max_lift)
        acceleration=self.speed_control.slew_allocated(acceleration_goal,velocity,dt,self.params)
        allocated_speed=max(0.,float(np.dot(acceleration,direction)))
        allocated_speed_component=allocated_speed*direction
        allocated_turn=acceleration-allocated_speed_component
        self.split_trace = dict(
            speed_target_m_s=self.speed_control.target_speed,
            speed_phase=self.speed_control.phase,
            hold_bbox_size=self.speed_control.bbox_size,
            speed_loss_compensation_m_s2=self.speed_control.loss_estimate,
            acceleration_slew_fraction=self.speed_control.slew_fraction,
            allocation_slew_overridden=int(self.speed_control.constraint_overrode_slew),
            speed_accel_requested_m_s2=self.speed_accel_request,
            speed_accel_allocated_m_s2=allocated_speed,
            acceleration_allocation_scale=min(turn_scale,speed_scale),
            turn_allocation_scale=turn_scale, speed_allocation_scale=speed_scale,
            turn_filter_tau_s=tau, turn_noise_ratio=noise_ratio,
            raw_turn_acceleration_e=raw_turn,
            filtered_turn_acceleration_e=turn.copy(),
            force_budget_utilization=self.params.mass*float(np.linalg.norm(
                acceleration-self.params.gravity_vector_e))/self.params.max_lift,
            png_acceleration_e=np.array(png_acceleration,copy=True),
            allocated_acceleration_goal_e=acceleration_goal,
            turn_acceleration_e=allocated_turn,
            speed_acceleration_e=allocated_speed_component)
        return acceleration


@dataclass(frozen=True)
class TTThrustCalibration:
    """x500 SITL collective model, validated against logged near-hover thrust.

    F = rotor_count * motor_constant * omega^2.
    omega = esc_min + (esc_max-esc_min)*x.
    PX4 THR_MDL_FAC: normalized thrust = factor*x^2 + (1-factor)*x.
    This models symmetric collective; motor mixing/transients are not measured force.
    """
    mass_kg: float
    rotor_count: int
    motor_constant: float
    esc_min: float
    esc_max: float
    thrust_factor: float

    def __post_init__(self):
        values = (self.mass_kg, self.motor_constant, self.esc_min, self.esc_max, self.thrust_factor)
        if (not np.all(np.isfinite(values)) or self.mass_kg <= 0 or self.rotor_count != 4
                or self.motor_constant <= 0 or not 0 <= self.esc_min < self.esc_max
                or not 0 <= self.thrust_factor <= 1):
            raise ValueError("Invalid x500 thrust calibration")

    def force_to_normalized(self, force_newtons):
        if not math.isfinite(force_newtons) or force_newtons < 0:
            raise ValueError("Lift must be finite and nonnegative")
        omega = math.sqrt(force_newtons / (self.rotor_count * self.motor_constant))
        x = clamp((omega - self.esc_min) / (self.esc_max - self.esc_min), 0., 1.)
        return self.thrust_factor * x * x + (1. - self.thrust_factor) * x

    def normalized_to_force(self, thrust):
        if not math.isfinite(thrust) or not 0 <= thrust <= 1:
            raise ValueError("Normalized thrust must be in [0,1]")
        f = self.thrust_factor
        if f > 1e-9:
            x = (-(1-f) + math.sqrt((1-f)**2 + 4*f*thrust)) / (2*f)
        else:
            x = thrust
        omega = self.esc_min + (self.esc_max - self.esc_min) * x
        return self.rotor_count * self.motor_constant * omega * omega


def tt_slew_fallback_velocity(previous, target, dt):
    """Slew a NED velocity vector; caller seeds from measured velocity at handover."""
    previous = np.asarray(previous, dtype=float)
    target = np.asarray(target, dtype=float)
    if (previous.shape != (3,) or target.shape != (3,)
            or not np.all(np.isfinite(previous)) or not np.all(np.isfinite(target))
            or not math.isfinite(dt)):
        raise ValueError("Invalid fallback velocity slew input")
    elapsed = min(max(dt, 0.), TT_SPEED_SLEW_MAX_DT_S)
    return previous + _limit_norm(target-previous, TT_FALLBACK_ACCEL_M_S2*elapsed)


class TruongThinhGuidance(TTSplitAccelerationGuidance):
    """Convenience bbox interface; formulas are inherited from the running core."""
    def update_bbox(self, target_id, timestamp, bbox, camera, state, width, height):
        if bbox is None:
            self.speed_control.pause_observation()
            self.reset()
            return GuidanceResult(False, "NO_BBOX")
        coordinates=tuple(float(x) for x in bbox)
        if (len(coordinates)!=4 or not all(math.isfinite(x) for x in coordinates)
                or coordinates[2]<coordinates[0] or coordinates[3]<coordinates[1]):
            return GuidanceResult(False, "INVALID_BBOX")
        self.speed_control.observe_bbox(coordinates,width,height,timestamp,
                                       float(np.linalg.norm(state.velocity_e)))
        x1,y1,x2,y2=coordinates
        return self.update(TargetObservation(target_id,timestamp,(x1+x2)/2,(y1+y2)/2),camera,state)


def default_params():
    """Current NED/FRD gains and limits; the integrator may supply GuidanceParams."""
    return GuidanceParams(Ky=TT_KY,Kz=TT_KZ,ka=TT_KA_M_S_PER_UPDATE,kp=TT_KP,kd=TT_KD,
        mass=TT_MASS_KG,gravity_vector_e=np.array([0.,0.,9.80665]),max_speed=TT_MAX_SPEED_M_S,
        max_acceleration=TT_CORE_MAX_ACCEL_M_S2,max_angular_rate=math.radians(TT_MAX_BODY_RATE_DEG_S),
        max_lift=TT_MAX_LIFT_N,body_lift_axis_b=np.array([0.,0.,-1.]),fov_axis_index=2,
        min_speed=0.,speed_accel_limit=math.inf)
