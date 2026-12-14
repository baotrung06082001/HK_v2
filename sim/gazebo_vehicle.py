"""sim/gazebo_vehicle.py -- Gazebo "KSISR" heavy FPV quadrotor model + ArduCopter SITL parameters, derived from physical specs (pure Python).

    python -m sim.gazebo_vehicle            # generate sim/gazebo/models/{ksisr,ksisr_fixed_cam} + sim/gazebo/ksisr_sitl.parm
    bash scripts/sim_setup/build_plugins.sh # build the KsisrPropulsion C++ plugin (sim/gazebo/plugins)

Design specs: 3.5 kg total mass (including camera), static TWR 5.5, 78 deg max tilt at top speed,
isotropic drag area CdA = 0.10 m^2.

Simulation model:
  * Each rotor is a revolute joint driven by ArduPilotPlugin (ardupilot_gazebo) in VELOCITY mode via PID torque:
    tau_m = p * (omega* - omega), omega* = M * c, c = (PWM - 1100)/800 in [0, 1], with small joint damping b.
  * Thrust/torque/drag: KsisrPropulsion plugin (sim/gazebo/plugins/KsisrPropulsion.cc):
      T = k_T * omega^2 along rotor axis, Q = k_Q * omega^2 reaction torque (yaw), rotor H-force -c_rd * |omega| * v_perp,
      and isotropic fuselage drag -0.5 * rho * CdA * |v| * v. k_T is sized for static TWR = 5.5 at omega_max.
    Thrust does not decay with axial inflow (pitch_speed = 0, matching PX4 MulticopterMotorModel). Holding level
    flight at 78 deg tilt requires T = mg / cos(78 deg) = 4.81 mg (<= 12.5% thrust margin), and ArduCopter limits
    lean angle to acos(hover_thr / 0.8), requiring >= 95% of static thrust at top speed.
  * Drag-limited top speed: T * sin(beta) = 0.5 * rho * CdA * v^2 (+ rotor drag), T * cos(beta) = mg
    => v(78 deg) ~ sqrt(mg * tan(78 deg) / (0.5 * rho * CdA)).
  * Body inertia: central box + 4 point-mass motors at arm tips (inertia_box_m, inertia_arm_m) kept fixed
    independently of the streamlined fuselage visual/collision geometry.
  * Airframe geometry: 500 mm tall, 140 mm max-diameter missile-style fuselage with 84 mm flat boat-tail base,
    350 mm opposite-motor wheelbase, 190 mm pusher props below swept NACA 0018 wing arms, bullet motor nacelles
    above, and total CG aligned with the 4-rotor plane center. Deterministic binary STL meshes are written to
    models/ksisr/meshes/{body,nacelle,arm_wing,tail_fin}.stl.
Unverified against real hardware: k_Q/k_T, c_rd, motor tau, ArduCopter PIDs, and axial inflow thrust decay.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "sim" / "gazebo" / "models"
PARM_PATH = ROOT / "sim" / "gazebo" / "ksisr_sitl.parm"
G = 9.80665
RHO = 1.2041
ATC_ANGLE_LIMIT_THROTTLE_MAX = 0.8     # AC_AttitudeControl.h: tilt <= acos(hover_thr / (0.8 * thr_max))

# ArduCopter quad X: channel order = motors 1..4; (FLU position signs, spin direction: +1 = CCW from above = omega > 0 about +z)
MOTORS: Tuple[Tuple[float, float, int], ...] = ((+1, -1, +1),   # 1: front-right, CCW
                                                (-1, +1, +1),   # 2: rear-left,   CCW
                                                (+1, +1, -1),   # 3: front-left,  CW
                                                (-1, -1, -1))   # 4: rear-right,  CW


@dataclass(frozen=True)
class KsisrSpec:
    name: str = "ksisr"
    mass_kg: float = 3.5                 # total mass (body + 4 rotors + IMU + camera)
    twr: float = 5.5                     # max static thrust-to-weight ratio
    tilt_at_vmax_deg: float = 78.0       # tilt at max horizontal speed (= ArduCopter ANGLE_MAX)
    drag_area_m2: float = 0.10           # isotropic body Cd * A [m^2]
    prop_diameter_m: float = 0.19        # propeller diameter [m] (visuals + clearance check, 190 mm)
    arm_m: float = 0.35 / (2 * math.sqrt(2))   # |x| = |y| of motor center (X-frame): 350 mm diagonal wheelbase
    omega_max_radps: float = 2000.0      # max rotor angular speed (~19,100 rpm)
    yaw_torque_per_thrust_m: float = 0.015   # k_Q / k_T (typical propellers ~0.01-0.02 m)
    rotor_drag_coef: float = 8.06e-5     # H-force N/(rad/s * m/s), matching PX4 MulticopterMotorModel iris
    pitch_speed_mps: float = 0.0         # > 0: thrust * (1 - v_axial / pitch_speed); 0 = inflow-independent
    motor_tau_s: float = 0.025           # rotor time constant near hover [s]
    rotor_mass_kg: float = 0.03
    rotor_izz: float = 6.0e-5            # propeller + motor bell inertia
    imu_mass_kg: float = 0.05
    cam_mass_kg: float = 0.02
    # Missile-style interceptor fuselage (500 mm tall, 140 mm max diameter):
    # flat boat-tail base at body_bottom_z_m (-0.105 m) -> smooth boat-tail taper -> cylindrical mid-body (140 mm dia)
    # -> tangent-ogive nose tip at body_top_z_m (+0.395 m). Total height = 0.50 m.
    body_height_m: float = 0.50          # Total fuselage length (bottom flat base to nose tip)
    body_diameter_m: float = 0.14        # Maximum fuselage diameter (140 mm)
    body_bottom_z_m_cfg: float = -0.105  # Flat tail base Z relative to CG / rotor plane (well below pusher props)
    body_tail_len_m: float = 0.10        # Boat-tail transition length from base to full 140 mm diameter
    body_nose_len_m: float = 0.14        # Tangent-ogive nose cone length
    body_base_diameter_m: float = 0.084  # Flat tail base diameter (84 mm) for stable ground spawn
    body_cut_m: float = 0.0              # Legacy compatibility field (0.0 for explicit boat-tail profile)
    body_center_z_m: float = 0.145       # Midpoint of fuselage [-0.105, +0.395]
    collision_segments: int = 12         # Stacked cylinder count approximating fuselage collision
    # Pusher quad-X layout: motors + aerodynamic bullet nacelles sit ABOVE the 4 symmetric NACA 0018 airfoil wing
    # struts, with 190 mm pusher props below at z = 0 (CG = rotor plane center).
    rotor_z_m: float = 0.0               # Propeller plane height (= total drone CG)
    arm_z_m: float = 0.035               # Arm / nacelle reference Z above pusher prop
    wing_chord_root_m: float = 0.092     # Airfoil wing root chord at fuselage junction
    wing_chord_tip_m: float = 0.042      # Airfoil wing tip chord at motor nacelle
    wing_thickness_ratio: float = 0.18   # Symmetric NACA 0018 airfoil thickness-to-chord ratio
    wing_te_root_z_m: float = 0.012      # Wing trailing edge Z at fuselage root
    wing_te_tip_z_m: float = 0.022       # Wing trailing edge Z at nacelle tip (clears pusher prop)
    nacelle_diameter_m: float = 0.04     # Streamlined bullet motor nacelle diameter
    nacelle_bottom_z_m: float = 0.007    # Bottom of nacelle / motor bell just above pusher prop
    nacelle_body_top_z_m: float = 0.055  # End of cylindrical nacelle section, start of ogive tip
    nacelle_nose_m: float = 0.05         # Nacelle ogive nose length
    tail_fin_span_m: float = 0.072       # Radial tip of 4 small cruciform boat-tail fins (< prop clearance)
    tail_fin_height_m: float = 0.075     # Height of boat-tail fins from flat base upward
    prop_collision_thickness_m: float = 0.016  # Propeller disc collision cylinder thickness on base_link
    # Reference box-frame inertia preserved independently of visual fuselage/arm geometry:
    # equivalent 0.22 x 0.16 x 0.10 m central box + 4 point-mass motors at |x| = |y| = 0.16 m.
    inertia_box_m: Tuple[float, float, float] = (0.22, 0.16, 0.10)
    inertia_arm_m: float = 0.16
    motor_mass_kg: float = 0.17          # body mass fraction lumped at the 4 motors (for inertia)
    joint_damping: float = 1.0e-4

    def __post_init__(self) -> None:
        if not (self.mass_kg > 0 and self.twr > 1.5 and self.drag_area_m2 > 0 and self.prop_diameter_m > 0):
            raise ValueError("mass > 0, TWR > 1.5, CdA > 0, prop_diameter_m > 0 required")
        if not 10.0 <= self.tilt_at_vmax_deg <= 80.0:
            raise ValueError("tilt_at_vmax_deg must be in [10, 80] deg (ArduCopter ANGLE_MAX <= 80 deg)")
        if 1.0 / math.cos(math.radians(self.tilt_at_vmax_deg)) >= self.twr:
            raise ValueError("insufficient TWR to hold altitude at this tilt: require TWR > 1 / cos(tilt)")
        if 2 * self.arm_m <= self.prop_diameter_m * 1.05:
            raise ValueError("propeller overlap: require 2 * arm_m > 1.05 * prop_diameter_m")
        if not (self.body_height_m > 0 and self.body_diameter_m > 0 and self.collision_segments >= 1
                and 0.0 <= self.body_cut_m < self.body_height_m and self.body_bottom_z_m < 0.0 < self.body_top_z_m):
            raise ValueError("body: require H, D > 0, 0 <= body_cut_m < H, CG inside body, collision_segments >= 1")
        if not self.rotor_z_m < self.nacelle_bottom_z_m < self.arm_z_m < self.nacelle_body_top_z_m:
            raise ValueError("pusher layout requires rotor_z < nacelle_bottom_z < arm_z < nacelle_body_top_z")
        if math.sqrt(2) * self.arm_m - self.prop_diameter_m / 2 <= self.body_radius_at(self.rotor_z_m) + 0.005:
            raise ValueError("propeller hits fuselage: require sqrt(2)*arm - D/2 > body_radius(rotor_z) + 5 mm")
        if self.rotor_z_m <= self.body_bottom_z_m:
            raise ValueError("propeller plane is below fuselage base (ground strike)")
        if self.body_mass_kg <= 0:
            raise ValueError("non-positive body mass (rotors/IMU/camera exceed total mass)")

    @property
    def body_bottom_z_m(self) -> float:
        """Flat tail base Z relative to drone CG."""
        return self.body_bottom_z_m_cfg

    @property
    def body_top_z_m(self) -> float:
        """Nose tip Z relative to drone CG (total height = body_height_m)."""
        return self.body_bottom_z_m_cfg + self.body_height_m

    def body_radius_at(self, z: float) -> float:
        """Interceptor fuselage radius at height z (relative to CG): boat-tail -> cylinder -> tangent ogive nose."""
        z0, z1 = self.body_bottom_z_m, self.body_top_z_m
        if not z0 - 1e-12 <= z <= z1 + 1e-12:
            return 0.0
        z = min(max(z, z0), z1)
        R = 0.5 * self.body_diameter_m
        r_base = 0.5 * self.body_base_diameter_m
        z_tail_end = z0 + self.body_tail_len_m
        z_nose_start = z1 - self.body_nose_len_m
        if z < z_tail_end and self.body_tail_len_m > 0:
            # Smooth quarter-ellipse boat-tail from r_base to R
            u = (z - z0) / self.body_tail_len_m
            return r_base + (R - r_base) * math.sin(0.5 * math.pi * u)
        if z > z_nose_start and self.body_nose_len_m > 0:
            # Tangent ogive nose tapering smoothly from R to 0 at z1
            L = self.body_nose_len_m
            x = z - z_nose_start
            if x >= L:
                return 0.0
            rho = (R * R + L * L) / (2.0 * R)
            return max(0.0, math.sqrt(max(rho * rho - x * x, 0.0)) + R - rho)
        return R

    @property
    def body_mass_kg(self) -> float:
        return self.mass_kg - 4 * self.rotor_mass_kg - self.imu_mass_kg - self.cam_mass_kg


@dataclass(frozen=True)
class KsisrDesign:
    spec: KsisrSpec
    thrust_max_per_rotor_n: float
    torque_coef: float                   # Q = torque_coef * omega^2 (per rotor)
    thrust_coef: float                   # T = thrust_coef * omega^2 (per rotor)
    p_gain: float
    multiplier: float                    # omega* at c = 1
    cmd_max_nm: float
    omega_hover_radps: float
    c_hover: float                       # servo command [0, 1] at hover
    drag_coef: float                     # 0.5 * rho * CdA (N/(m/s)^2)
    drag_per_m: float                    # = drag_coef / m (planner: a_drag = c * |v| * v)
    inertia: Tuple[float, float, float]  # body only (excluding rotors)
    total_inertia: Tuple[float, float, float]
    v_max_mps: float = 0.0               # steady level speed at tilt_at_vmax_deg (force balance with rotor drag)
    v_terminal_mps: Dict[int, float] = field(default_factory=dict)   # steady level speed by tilt angle

    def as_dict(self) -> dict:
        d = asdict(self)
        d["spec"] = asdict(self.spec)
        return d


def omega_ss(c: float, d: KsisrDesign) -> float:
    """Steady-state omega at command c: p(M*c - omega) = b*omega + kQ*omega^2."""
    s = d.spec
    a, b, cc = d.torque_coef, d.p_gain + s.joint_damping, -d.p_gain * d.multiplier * c
    if a <= 0:
        return -cc / b
    return (-b + math.sqrt(b * b - 4 * a * cc)) / (2 * a)


def level_speed(tilt_deg: float, s: KsisrSpec, kT: float) -> float:
    """Steady horizontal speed at tilt beta (level flight). Rotor H-force H = -c_rd * omega * v_perp, v_perp = v - a(a.v);
    for rotor axis tilted forward by beta: H_horiz = c*omega*v*cos^2(beta) (drag), H_vert = c*omega*v*sin(beta)*cos(beta) (lift) =>
    T*cos(beta) + 4*H_vert = mg, T*sin(beta) = 0.5*rho*CdA*v^2 + 4*H_horiz."""
    b = math.radians(tilt_deg)
    kd = 0.5 * RHO * s.drag_area_m2
    lo, hi = 0.0, 300.0
    for _ in range(80):
        v = 0.5 * (lo + hi)
        T = s.mass_kg * G / math.cos(b)
        for _ in range(20):                                   # T couples to omega via H_vert: fixed-point iteration
            w = math.sqrt(max(T, 0.0) / 4 / kT)
            T = (s.mass_kg * G - 4 * s.rotor_drag_coef * w * v * math.sin(b) * math.cos(b)) / math.cos(b)
        w = math.sqrt(max(T, 0.0) / 4 / kT)
        f_h = kd * v * v + 4 * s.rotor_drag_coef * w * v * math.cos(b) ** 2
        lo, hi = (v, hi) if T * math.sin(b) > f_h else (lo, v)
    return 0.5 * (lo + hi)


def design(spec: KsisrSpec = KsisrSpec()) -> KsisrDesign:
    s = spec
    w = s.omega_max_radps
    T_max = s.twr * s.mass_kg * G / 4
    kT = T_max / w ** 2
    kQ = s.yaw_torque_per_thrust_m * kT
    w_h = math.sqrt(s.mass_kg * G / 4 / kT)
    # tau_motor = I / (p + b + 2 * kQ * omega_h)
    p = s.rotor_izz / s.motor_tau_s - s.joint_damping - 2 * kQ * w_h
    if p <= 0:
        raise ValueError("motor_tau_s too large relative to friction/aerodynamic torque: p <= 0")
    if p * 0.001 / s.rotor_izz > 0.5:
        raise ValueError("p_gain too large for 1 ms world step (rotor PID unstable)")
    M = w + (s.joint_damping * w + kQ * w * w) / p
    q_max = s.joint_damping * w + kQ * w * w
    mbox = s.body_mass_kg - 4 * s.motor_mass_kg
    if mbox <= 0:
        raise ValueError("motor_mass_kg too large")
    lx, ly, lz = s.inertia_box_m
    a = s.inertia_arm_m
    ixx = mbox * (ly ** 2 + lz ** 2) / 12 + 4 * s.motor_mass_kg * a * a
    iyy = mbox * (lx ** 2 + lz ** 2) / 12 + 4 * s.motor_mass_kg * a * a
    izz = mbox * (lx ** 2 + ly ** 2) / 12 + 4 * s.motor_mass_kg * 2 * a * a
    rot_xy = 4 * s.rotor_mass_kg * s.arm_m * s.arm_m     # rotors are separate links at their actual arm positions (added by Gazebo)
    tot = (ixx + rot_xy, iyy + rot_xy, izz + 2 * rot_xy + 4 * s.rotor_izz)
    kd = 0.5 * RHO * s.drag_area_m2
    d = KsisrDesign(spec=s, thrust_max_per_rotor_n=T_max, torque_coef=kQ, thrust_coef=kT, p_gain=p, multiplier=M,
                    cmd_max_nm=max(2.0 * q_max, q_max + s.rotor_izz * 2.0e4), omega_hover_radps=w_h, c_hover=0.0,
                    drag_coef=kd, drag_per_m=kd / s.mass_kg, inertia=(ixx, iyy, izz), total_inertia=tot)
    vt = {deg: level_speed(deg, s, kT) for deg in (35, 45, 60, 70, 75, 78)
          if 1 / math.cos(math.radians(deg)) < s.twr}
    return KsisrDesign(**{**d.__dict__, "c_hover": _solve_c_for_omega(w_h, d),
                          "v_max_mps": level_speed(s.tilt_at_vmax_deg, s, kT), "v_terminal_mps": vt})


def _solve_c_for_omega(w: float, d: KsisrDesign) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if omega_ss(mid, d) < w else (lo, mid)
    return 0.5 * (lo + hi)


def thrust_fraction(c: float, d: KsisrDesign) -> float:
    return (omega_ss(c, d) / d.spec.omega_max_radps) ** 2


def hover_throttle(d: KsisrDesign, spin_min: float = 0.15, spin_max: float = 1.0) -> float:
    """MOT_THST_HOVER (linearized thrust throttle excluding spin_min thrust offset)."""
    t1, t0 = thrust_fraction(spin_max, d), thrust_fraction(spin_min, d)
    return ((1.0 / d.spec.twr) / t1 - t0 / t1) / (1 - t0 / t1)


def althold_lean_limit_deg(d: KsisrDesign) -> float:
    """Maximum lean angle permitted by ArduCopter while holding altitude (inflow-independent thrust)."""
    return math.degrees(math.acos(min(1.0, hover_throttle(d) / ATC_ANGLE_LIMIT_THROTTLE_MAX)))


def ardupilot_params(d: KsisrDesign) -> Dict[str, float]:
    """ArduCopter 4.6 parameters for KSISR (loaded AFTER copter.parm, gazebo-iris.parm, chase_sitl.parm)."""
    spin_min, spin_max = 0.15, 1.0       # SPIN_MAX 1.0 exposes full TWR 5.5 (default 0.95 caps near ~5.0)
    # MOT_THST_EXPO: thrust(x) ~ (1-e)*x + e*x^2, x = (c - spin_min)/(spin_max - spin_min), normalized to c = spin_max
    best = (1e9, 0.65)
    t1 = thrust_fraction(spin_max, d)
    t0 = thrust_fraction(spin_min, d)
    for i in range(0, 101):
        e = i / 100
        err = 0.0
        for k in range(1, 20):
            x = k / 20
            c = spin_min + (spin_max - spin_min) * x
            t = (thrust_fraction(c, d) - t0) / (t1 - t0)
            err += ((1 - e) * x + e * x * x - t) ** 2
        best = min(best, (err, e))
    e = best[1]
    y = hover_throttle(d, spin_min, spin_max)
    if althold_lean_limit_deg(d) < d.spec.tilt_at_vmax_deg:
        raise ValueError(f"ArduCopter alt-hold lean limit {althold_lean_limit_deg(d):.1f} deg (hover thr {y:.3f}) "
                         f"< {d.spec.tilt_at_vmax_deg} deg: higher TWR required")
    s_rp = 0.6                     # roll/pitch rate PID scale: KSISR control authority is ~1.5-4x iris (TWR 5.5)
    v_cms = int(math.ceil(d.v_max_mps * 1.15)) * 100
    return {
        "MOT_THST_EXPO": round(e, 2), "MOT_THST_HOVER": round(max(0.125, y), 3), "MOT_HOVER_LEARN": 2,
        "MOT_SPIN_MIN": spin_min, "MOT_SPIN_MAX": spin_max, "MOT_PWM_MIN": 1100, "MOT_PWM_MAX": 1900,
        "ANGLE_MAX": int(round(d.spec.tilt_at_vmax_deg * 100)),
        "WPNAV_SPEED": v_cms, "WPNAV_ACCEL": 4500, "WPNAV_SPEED_UP": 1500, "WPNAV_SPEED_DN": 1000, "WPNAV_ACCEL_Z": 1000,
        "PSC_JERK_XY": 100, "PSC_JERK_Z": 50,
        # Horizontal velocity I-term must hold steady-state aerodynamic drag at cruise speed (default 1000 cm/s^2
        # leaves ~6 m steady-state lag). With CdA = 0.10, drag at planner v_max 46 m/s is ~42.0 m/s^2 -> 4500 cm/s^2 (doc max).
        "PSC_VELXY_IMAX": 4500,
        "ATC_RAT_RLL_P": round(0.135 * s_rp, 4), "ATC_RAT_RLL_I": round(0.135 * s_rp, 4), "ATC_RAT_RLL_D": round(0.0036 * s_rp, 5),
        "ATC_RAT_PIT_P": round(0.135 * s_rp, 4), "ATC_RAT_PIT_I": round(0.135 * s_rp, 4), "ATC_RAT_PIT_D": round(0.0036 * s_rp, 5),
        "ATC_ACCEL_R_MAX": 400000, "ATC_ACCEL_P_MAX": 400000, "ATC_RATE_R_MAX": 720, "ATC_RATE_P_MAX": 720,
    }


# SITL benchmark measurements (scripts/sim_setup/vehicle_check.py --v-cmd 60 --v-time 30, CdA 0.10, KsisrPropulsion):
# hover throttle 14.4% (learned MOT_THST_HOVER 0.157), rate ripple 0.14/0.15 deg/s, peak specific thrust 5.42 g
# during 3.9 m/s climb, steady level speed 47.47 m/s (peak 47.59 m/s) at 78.0 deg tilt (vs 47.39 m/s design),
# effective k_drag = g*tan(beta)/v^2 = 0.0205 1/m (body 0.5*rho*CdA/m = 0.0172 + rotor drag).
# Level drag sweep (10-44 m/s, a = g*tan(beta)):
#   v   10    14    19    25    30    35    40    44   (47.47) m/s
#   a   2.53  4.48  7.77  13.0  18.5  24.7  31.8  38.1 (46.1)  m/s^2
# Relative-error fit a = c_lin*v + c_d*v^2 (c_lin = 0.0642 1/s, c_d = 0.01845 1/m): within 1.7% over 10-44 m/s,
# -3.3% at v_max (rotor drag rises near 78 deg due to high omega). Pure quadratic 0.0205*v^2 errs by -19% at 10 m/s.
# drag_k_per_m = g*tan(beta)/v^2 at v_max (kept for reference); planner uses drag_quad_per_m + drag_lin_per_s.
MEASURED: Dict[str, float] = dict(twr_static=5.49, hover_throttle=0.144, v_level_max_mps=47.47, tilt_level_deg=78.0,
                                  drag_k_per_m=0.0205, drag_quad_per_m=0.01845, drag_lin_per_s=0.0642)


def planner_dynamics(d: KsisrDesign) -> Dict[str, float]:
    """PlannerParams dynamics block matching KSISR (uses SITL measurements when available, else design values)."""
    tilt = min(MEASURED.get("tilt_level_deg", d.spec.tilt_at_vmax_deg), d.spec.tilt_at_vmax_deg)
    v = min(MEASURED.get("v_level_max_mps", d.v_max_mps), d.v_max_mps)
    return dict(v_max_mps=round(0.97 * v, 1), a_max_mps2=round(G * math.tan(math.radians(tilt)), 1), tilt_max_deg=tilt,
                thrust_acc_max_mps2=round(d.spec.twr * G, 2), drag_per_m=round(MEASURED.get("drag_quad_per_m", d.drag_per_m), 5),
                drag_lin_per_s=round(MEASURED.get("drag_lin_per_s", 0.0), 4),
                vz_up_max_mps=12.0, vz_dn_max_mps=8.0, az_up_max_mps2=20.0, az_dn_max_mps2=8.0, j_max_mps3=80.0,
                yaw_rate_max_dps=180.0)


# ------------------------------------------------------------------ SDF
def _f(x: float) -> str:
    return f"{x:.6g}"


def _inertial(m: float, ixx: float, iyy: float, izz: float, x: float = 0.0) -> str:
    pose = f"<pose>{_f(x)} 0 0 0 0 0</pose>" if x else ""
    return (f"<inertial>{pose}<mass>{_f(m)}</mass><inertia><ixx>{_f(ixx)}</ixx><ixy>0</ixy><ixz>0</ixz><iyy>{_f(iyy)}</iyy>"
            f"<iyz>0</iyz><izz>{_f(izz)}</izz></inertia></inertial>")


def _mat(r: float, g: float, b: float, a: float = 1.0) -> str:
    return f"<material><ambient>{r} {g} {b} {a}</ambient><diffuse>{r} {g} {b} {a}</diffuse></material>"


BODY_MESH_REL = "meshes/body.stl"           # Missile-style 500 mm x 140 mm dia fuselage
NACELLE_MESH_REL = "meshes/nacelle.stl"     # Motor frame: +z = rotor axis, origin at motor arm height
ARM_WING_MESH_REL = "meshes/arm_wing.stl"   # Aerodynamic NACA 0018 swept airfoil wing strut (body -> motor)
TAIL_FIN_MESH_REL = "meshes/tail_fin.stl"   # Compact NACA 0012 delta tail fin on boat-tail


def _pack_binary_stl(tris: List[Tuple[Tuple[float, float, float], ...]], title: str) -> bytes:
    """Serialize outward-facing CCW triangles to a deterministic binary STL."""
    import struct
    buf = [title.encode("ascii")[:80].ljust(80, b" "), struct.pack("<I", len(tris))]
    for v0, v1, v2 in tris:
        e1 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
        e2 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
        n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
        L = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) or 1.0
        buf.append(struct.pack("<12fH", n[0] / L, n[1] / L, n[2] / L, *v0, *v1, *v2, 0))
    return b"".join(buf)


def body_profile(spec: KsisrSpec, n_tail: int = 10, n_mid: int = 6, n_nose: int = 20) -> List[Tuple[float, float]]:
    """(z, r) profile along the 500 mm interceptor fuselage: flat tail base -> boat-tail -> 140 mm dia cylinder -> ogive nose."""
    z0, z1 = spec.body_bottom_z_m, spec.body_top_z_m
    z_tail_end = z0 + spec.body_tail_len_m
    z_nose_start = z1 - spec.body_nose_len_m
    zs: List[float] = []
    for k in range(n_tail):
        zs.append(z0 + (z_tail_end - z0) * k / n_tail)
    for k in range(n_mid):
        zs.append(z_tail_end + (z_nose_start - z_tail_end) * k / n_mid)
    for k in range(n_nose + 1):
        zs.append(z_nose_start + (z1 - z_nose_start) * k / n_nose)
    if z0 < 0.0 < z1 and not any(abs(z) < 1e-9 for z in zs):
        zs.append(0.0)
        zs.sort()
    return [(z, 0.0 if k == len(zs) - 1 else spec.body_radius_at(z)) for k, z in enumerate(zs)]


def nacelle_profile(spec: KsisrSpec, n_tail: int = 6, n_nose: int = 16) -> List[Tuple[float, float]]:
    """(z, r) streamlined bullet motor nacelle profile in motor frame (origin at arm_z_m)."""
    rn = 0.5 * spec.nacelle_diameter_m
    zb = spec.nacelle_bottom_z_m - spec.arm_z_m
    zt = spec.nacelle_body_top_z_m - spec.arm_z_m
    tail = min(0.5 * rn, 0.5 * (zt - zb))
    out = [(zb + tail * (1 - math.sin(0.5 * math.pi * k / n_tail)), rn * math.sin(0.5 * math.pi * k / n_tail))
           for k in range(n_tail + 1)]
    out[0] = (zb, 0.0)
    L = spec.nacelle_nose_m
    rho = (rn * rn + L * L) / (2 * rn)
    for k in range(n_nose + 1):
        x = L * k / n_nose
        out.append((zt + x, 0.0 if k == n_nose else math.sqrt(max(rho * rho - x * x, 0.0)) + rn - rho))
    return out


def revolve_stl(prof: List[Tuple[float, float]], title: str, n_theta: int = 48) -> bytes:
    """Deterministic binary STL of a surface of revolution around +z with flat caps where r > 0."""
    ang = [2 * math.pi * j / n_theta for j in range(n_theta)]
    tris: List[Tuple[Tuple[float, float, float], ...]] = []

    def pt(z: float, r: float, j: int) -> Tuple[float, float, float]:
        return (r * math.cos(ang[j % n_theta]), r * math.sin(ang[j % n_theta]), z)

    for k in range(len(prof) - 1):
        (za, ra), (zb, rb) = prof[k], prof[k + 1]
        for j in range(n_theta):
            a0, a1, b0, b1 = pt(za, ra, j), pt(za, ra, j + 1), pt(zb, rb, j), pt(zb, rb, j + 1)
            if ra > 0:
                tris.append((a0, a1, b1))
            if rb > 0:
                tris.append((a0, b1, b0))
    for (z, r), down in ((prof[0], True), (prof[-1], False)):
        if r > 0:
            for j in range(n_theta):
                c, p0, p1 = (0.0, 0.0, z), pt(z, r, j), pt(z, r, j + 1)
                tris.append((c, p1, p0) if down else (c, p0, p1))
    return _pack_binary_stl(tris, title)


def _naca_00xx_half_thickness(xi: float, chord: float, thickness_ratio: float) -> float:
    """Closed-TE symmetric NACA 00xx half-thickness at normalized chord coordinate xi in [0, 1]."""
    x = min(max(xi, 0.0), 1.0)
    return 5.0 * thickness_ratio * chord * (
        0.2969 * math.sqrt(x) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4
    )


def _loft_airfoil_stl(
    sections: List[Tuple[float, float, float, float]],
    title: str,
    n_half: int = 16,
) -> bytes:
    """Loft a closed symmetric airfoil strut along +x from sections [(x, z_te, chord, thickness_ratio), ...].

    Leading edge faces +z (into forward nose-down airflow), trailing edge faces -z (toward pusher props),
    and airfoil thickness lies along +-y. Triangles are wound CCW with outward normals.
    """
    xis = [0.5 * (1.0 - math.cos(math.pi * k / n_half)) for k in range(n_half + 1)]
    rings: List[List[Tuple[float, float, float]]] = []
    for x, z_te, chord, t_ratio in sections:
        z_le = z_te + chord
        ring: List[Tuple[float, float, float]] = [(x, 0.0, z_le)]
        # Upper (+y) surface from LE (xi=0) to TE (xi=1)
        for k in range(1, n_half):
            xi = xis[k]
            yt = _naca_00xx_half_thickness(xi, chord, t_ratio)
            ring.append((x, yt, z_le - xi * chord))
        ring.append((x, 0.0, z_te))
        # Lower (-y) surface from TE (xi=1) back to LE (xi=0)
        for k in range(n_half - 1, 0, -1):
            xi = xis[k]
            yt = _naca_00xx_half_thickness(xi, chord, t_ratio)
            ring.append((x, -yt, z_le - xi * chord))
        rings.append(ring)

    m = len(rings[0])
    tris: List[Tuple[Tuple[float, float, float], ...]] = []
    for i in range(len(rings) - 1):
        ra, rb = rings[i], rings[i + 1]
        for j in range(m):
            jn = (j + 1) % m
            a0, a1, b0, b1 = ra[j], ra[jn], rb[j], rb[jn]
            tris.append((a0, b0, b1))
            tris.append((a0, b1, a1))

    # Flat end caps (root at -x, tip at +x)
    for ring, is_root in ((rings[0], True), (rings[-1], False)):
        cx = ring[0][0]
        cz = sum(p[2] for p in ring) / m
        center = (cx, 0.0, cz)
        for j in range(m):
            jn = (j + 1) % m
            tris.append((center, ring[j], ring[jn]) if is_root else (center, ring[jn], ring[j]))
    return _pack_binary_stl(tris, title)


def body_mesh_stl(spec: KsisrSpec) -> bytes:
    return revolve_stl(body_profile(spec), "drone_chase KSISR 500mm interceptor body (sim/gazebo_vehicle.py)")


def nacelle_mesh_stl(spec: KsisrSpec) -> bytes:
    return revolve_stl(nacelle_profile(spec), "drone_chase KSISR bullet motor nacelle (sim/gazebo_vehicle.py)", n_theta=32)


def arm_wing_mesh_stl(spec: KsisrSpec, n_span: int = 12) -> bytes:
    """Aerodynamic NACA 0018 tapered swept airfoil strut connecting fuselage to motor nacelle."""
    r_in = 0.72 * (0.5 * spec.body_diameter_m)
    r_out = math.sqrt(2.0) * spec.arm_m
    sections: List[Tuple[float, float, float, float]] = []
    for i in range(n_span + 1):
        s = i / n_span
        x = r_in + (r_out - r_in) * s
        fillet = (1.0 - s) ** 3
        chord = spec.wing_chord_root_m * (1.0 - s) + spec.wing_chord_tip_m * s + 0.015 * fillet
        z_te = spec.wing_te_root_z_m * (1.0 - s) + spec.wing_te_tip_z_m * s
        t_ratio = spec.wing_thickness_ratio * (1.0 + 0.25 * fillet)
        sections.append((x, z_te, chord, t_ratio))
    return _loft_airfoil_stl(sections, "drone_chase KSISR NACA0018 airfoil wing arm (sim/gazebo_vehicle.py)")


def tail_fin_mesh_stl(spec: KsisrSpec, n_span: int = 6) -> bytes:
    """Compact swept NACA 0012 delta tail fin mounted at the boat-tail base."""
    r_in = 0.75 * (0.5 * spec.body_base_diameter_m)
    r_out = spec.tail_fin_span_m
    z0 = spec.body_bottom_z_m
    sections: List[Tuple[float, float, float, float]] = []
    for i in range(n_span + 1):
        s = i / n_span
        x = r_in + (r_out - r_in) * s
        chord = spec.tail_fin_height_m * (1.0 - 0.78 * s)
        sections.append((x, z0, chord, 0.12))
    return _loft_airfoil_stl(sections, "drone_chase KSISR NACA0012 boat-tail fin (sim/gazebo_vehicle.py)", n_half=10)


def body_collision_cylinders(spec: KsisrSpec) -> List[Tuple[float, float, float]]:
    """Stacked cylinders (z_center, radius, length) approximating the fuselage; radius sampled at segment midpoint (bottom segment uses base radius)."""
    n = spec.collision_segments
    z0, H = spec.body_bottom_z_m, spec.body_top_z_m - spec.body_bottom_z_m
    out = []
    for i in range(n):
        za, zb = z0 + H * i / n, z0 + H * (i + 1) / n
        out.append((0.5 * (za + zb), spec.body_radius_at(za if i == 0 else 0.5 * (za + zb)), zb - za))
    return out


def cam_x(spec: KsisrSpec) -> float:
    """Fixed-camera x offset (z = 0 = rotor plane): 2 cm forward of the maximum fuselage radius."""
    return spec.body_diameter_m / 2 + 0.02


def body_com_x(spec: KsisrSpec) -> float:
    """Shift base_link CoM rearward to counterbalance the 20 g camera at cam_x so total drone CG sits at the 4-rotor plane center."""
    return -spec.cam_mass_kg * cam_x(spec) / spec.body_mass_kg


def model_sdf(d: KsisrDesign) -> str:
    s = d.spec
    a, R = s.arm_m, s.prop_diameter_m / 2
    zr = s.rotor_z_m                           # propeller plane Z relative to CG
    out: List[str] = []
    w = out.append
    w('<?xml version="1.0"?>')
    w("<!-- AUTO-GENERATED by sim/gazebo_vehicle.py (python -m sim.gazebo_vehicle); do not hand-edit. -->")
    w(f"<!-- KSISR: {s.mass_kg} kg, TWR {s.twr}, CdA {s.drag_area_m2} m^2, prop D={s.prop_diameter_m * 100:.0f} cm, "
      f"omega_max {s.omega_max_radps:.0f} rad/s; T_max/rotor {d.thrust_max_per_rotor_n:.2f} N; k_T {d.thrust_coef:.4g}; "
      f"p {d.p_gain:.5f}; M {d.multiplier:.1f}; v_max at {s.tilt_at_vmax_deg:g} deg ~ {d.v_max_mps:.1f} m/s -->")
    w(f"<!-- Fuselage H={s.body_height_m * 1000:.0f} mm D={s.body_diameter_m * 1000:.0f} mm; opposite motors "
      f"{2 * math.sqrt(2) * a * 1000:.0f} mm; pusher props D={s.prop_diameter_m * 1000:.0f} mm below wing struts, bullet nacelles; "
      f"flat base cut {s.body_cut_m * 1000:.0f} mm (height {(s.body_top_z_m - s.body_bottom_z_m) * 1000:.0f} mm, base "
      f"D={2000 * s.body_radius_at(s.body_bottom_z_m):.0f} mm); CG at rotor plane center; box-equivalent inertia -->")
    w('<sdf version="1.9">')
    w(f'  <model name="{s.name}">')
    w("    <pose>0 0 0 0 0 0</pose>")
    # fuselage
    w('    <link name="base_link">')
    w("      " + _inertial(s.body_mass_kg, *d.inertia, x=body_com_x(s)))     # counterbalance camera -> CG at rotor plane center
    for i, (zc, r, L) in enumerate(body_collision_cylinders(s)):
        fr = "<surface><friction><ode><mu>1</mu><mu2>1</mu2></ode></friction></surface>" if i == 0 else ""
        w(f'      <collision name="body_collision_{i}"><pose>0 0 {_f(zc)} 0 0 0</pose>'
          f"<geometry><cylinder><radius>{_f(r)}</radius><length>{_f(L)}</length></cylinder></geometry>{fr}</collision>")
    w(f'      <visual name="body"><geometry><mesh><uri>model://{s.name}/{BODY_MESH_REL}</uri></mesh></geometry>'
      f"{_mat(0.11, 0.11, 0.13)}</visual>")
    za = s.arm_z_m
    r_in = 0.72 * (0.5 * s.body_diameter_m)
    r_m = math.sqrt(2) * a
    nac_z_c = 0.5 * (s.nacelle_bottom_z_m + s.nacelle_body_top_z_m + s.nacelle_nose_m)
    nac_len = (s.nacelle_body_top_z_m + s.nacelle_nose_m) - s.nacelle_bottom_z_m
    arm_z_c = 0.5 * (s.wing_te_root_z_m + s.wing_te_tip_z_m) + 0.25 * (s.wing_chord_root_m + s.wing_chord_tip_m)
    arm_chord_avg = 0.5 * (s.wing_chord_root_m + s.wing_chord_tip_m)
    for i, (sx, sy, _) in enumerate(MOTORS):
        yaw = math.atan2(sy, sx)
        rc = 0.5 * (r_in + r_m)
        # Aerodynamic NACA 0018 airfoil wing strut visual + collision
        w(f'      <visual name="arm_{i}"><pose>0 0 0 0 0 {_f(yaw)}</pose>'
          f"<geometry><mesh><uri>model://{s.name}/{ARM_WING_MESH_REL}</uri></mesh></geometry>{_mat(0.10, 0.10, 0.12)}</visual>")
        w(f'      <collision name="arm_collision_{i}"><pose>{_f(rc * math.cos(yaw))} {_f(rc * math.sin(yaw))} {_f(arm_z_c)} 0 0 {_f(yaw)}</pose>'
          f"<geometry><box><size>{_f(r_m - r_in)} {_f(0.016)} {_f(arm_chord_avg)}</size></box></geometry></collision>")
        # Streamlined matte-black bullet motor nacelle + copper motor bell ring + nacelle collision
        w(f'      <visual name="nacelle_{i}"><pose>{_f(sx * a)} {_f(sy * a)} {_f(za)} 0 0 0</pose>'
          f"<geometry><mesh><uri>model://{s.name}/{NACELLE_MESH_REL}</uri></mesh></geometry>{_mat(0.12, 0.12, 0.14)}</visual>")
        w(f'      <visual name="motor_bell_{i}"><pose>{_f(sx * a)} {_f(sy * a)} {_f(s.nacelle_bottom_z_m + 0.006)} 0 0 0</pose>'
          f"<geometry><cylinder><radius>{_f(0.46 * s.nacelle_diameter_m)}</radius><length>0.012</length></cylinder></geometry>"
          f"{_mat(0.68, 0.48, 0.16)}</visual>")
        w(f'      <collision name="nacelle_collision_{i}"><pose>{_f(sx * a)} {_f(sy * a)} {_f(nac_z_c)} 0 0 0</pose>'
          f"<geometry><cylinder><radius>{_f(0.5 * s.nacelle_diameter_m)}</radius><length>{_f(nac_len)}</length></cylinder></geometry></collision>")
        # Propeller swept disc collision on base_link (full 190 mm dia collision envelope without spinning-joint instability)
        w(f'      <collision name="prop_collision_{i}"><pose>{_f(sx * a)} {_f(sy * a)} {_f(zr)} 0 0 0</pose>'
          f"<geometry><cylinder><radius>{_f(R)}</radius><length>{_f(s.prop_collision_thickness_m)}</length></cylinder></geometry></collision>")
        # Compact swept NACA 0012 boat-tail stabilizing fins
        w(f'      <visual name="tail_fin_{i}"><pose>0 0 0 0 0 {_f(yaw)}</pose>'
          f"<geometry><mesh><uri>model://{s.name}/{TAIL_FIN_MESH_REL}</uri></mesh></geometry>{_mat(0.10, 0.10, 0.12)}</visual>")
    w("    </link>")
    # IMU (matching iris)
    w('    <link name="imu_link">')
    w("      " + _inertial(s.imu_mass_kg, 1e-5, 2e-5, 2e-5))
    w('      <sensor name="imu_sensor" type="imu"><gz_frame_id>imu_link</gz_frame_id><pose degrees="true">0 0 0 180 0 0</pose>'
      "<always_on>1</always_on><update_rate>1000.0</update_rate></sensor>")
    w("    </link>")
    w('    <joint name="imu_joint" type="revolute"><child>imu_link</child><parent>base_link</parent><axis><xyz>0 0 1</xyz>'
      "<limit><lower>0</lower><upper>0</upper><effort>0</effort><velocity>0</velocity></limit>"
      "<dynamics><damping>1.0</damping></dynamics></axis></joint>")
    # rotors
    for i, (sx, sy, turn) in enumerate(MOTORS):
        col = (0.9, 0.2, 0.1) if sx > 0 else (0.15, 0.15, 0.15)     # front props red, rear black (heading cue)
        w(f'    <link name="rotor_{i}">')
        w(f"      <pose>{_f(sx * a)} {_f(sy * a)} {_f(zr)} 0 0 0</pose>")
        w("      " + _inertial(s.rotor_mass_kg, s.rotor_izz / 20, s.rotor_izz, s.rotor_izz))
        w(f'      <visual name="prop"><geometry><box><size>{_f(2 * R)} 0.018 0.003</size></box></geometry>{_mat(*col)}</visual>')
        w(f'      <visual name="disc"><geometry><cylinder><radius>{_f(R)}</radius><length>0.001</length></cylinder></geometry>'
          f"{_mat(0.7, 0.7, 0.75, 0.25)}<transparency>0.75</transparency></visual>")
        w("    </link>")
        w(f'    <joint name="rotor_{i}_joint" type="revolute"><child>rotor_{i}</child><parent>base_link</parent>'
          "<axis><xyz>0 0 1</xyz><limit><lower>-1e+16</lower><upper>1e+16</upper></limit>"
          f"<dynamics><damping>{_f(s.joint_damping)}</damping></dynamics></axis></joint>")
    # plugin
    w('    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher"/>')
    w('    <plugin filename="KsisrPropulsion" name="drone_chase::KsisrPropulsion">')
    w(f"      <body_link>base_link</body_link><air_density>{RHO}</air_density><body_drag_area>{_f(s.drag_area_m2)}</body_drag_area>")
    w(f"      <thrust_coef>{_f(d.thrust_coef)}</thrust_coef><torque_coef>{_f(d.torque_coef)}</torque_coef>"
      f"<rotor_drag_coef>{_f(s.rotor_drag_coef)}</rotor_drag_coef><pitch_speed>{_f(s.pitch_speed_mps)}</pitch_speed>")
    for i in range(4):
        w(f"      <rotor><link>rotor_{i}</link><joint>rotor_{i}_joint</joint></rotor>")
    w("    </plugin>")
    for i in range(4):
        w('    <plugin filename="gz-sim-apply-joint-force-system" name="gz::sim::systems::ApplyJointForce">'
          f"<joint_name>rotor_{i}_joint</joint_name></plugin>")
    w('    <plugin name="ArduPilotPlugin" filename="ArduPilotPlugin">')
    w("      <fdm_addr>127.0.0.1</fdm_addr><fdm_port_in>9002</fdm_port_in><connectionTimeoutMaxCount>5</connectionTimeoutMaxCount>")
    w("      <lock_step>1</lock_step><no_time_sync>1</no_time_sync><have_32_channels>0</have_32_channels>")
    w('      <modelXYZToAirplaneXForwardZDown degrees="true">0 0 0 180 0 0</modelXYZToAirplaneXForwardZDown>')
    w('      <gazeboXYZToNED degrees="true">0 0 0 180 0 90</gazeboXYZToNED>')
    w("      <imuName>imu_link::imu_sensor</imuName>")
    for i, (_, _, turn) in enumerate(MOTORS):
        w(f'      <control channel="{i}"><jointName>rotor_{i}_joint</jointName><useForce>1</useForce>'
          f"<multiplier>{_f(turn * d.multiplier)}</multiplier><offset>0</offset><servo_min>1100</servo_min>"
          f"<servo_max>1900</servo_max><type>VELOCITY</type><p_gain>{_f(d.p_gain)}</p_gain><i_gain>0</i_gain>"
          f"<d_gain>0</d_gain><i_max>0</i_max><i_min>0</i_min><cmd_max>{_f(d.cmd_max_nm)}</cmd_max>"
          f"<cmd_min>{_f(-d.cmd_max_nm)}</cmd_min><controlVelocitySlowdownSim>1</controlVelocitySlowdownSim></control>")
    w("    </plugin>")
    w("  </model>")
    w("</sdf>")
    return "\n".join(out) + "\n"


def fixed_cam_sdf(d: KsisrDesign, cam_tilt_deg: float = 45.0, hfov_rad: float = 1.5707963, width: int = 1440,
                  height: int = 1080, rate_hz: float = 60.3) -> str:
    """Same structure as iris_fixed_cam (sim/gazebo_model.py patches pitch/FOV/image size via regex)."""
    s = d.spec
    x = cam_x(s)
    return f"""<?xml version="1.0"?>
<!--
  AUTO-GENERATED by sim/gazebo_vehicle.py: KSISR + body-fixed camera (same structure as iris_fixed_cam).
  Body FLU frame; pitch + = nose down. Gazebo topics: /chase/camera/image, /chase/camera/camera_info.
  Defaults match PlannerParams(): 45 deg downward tilt, 90x73.7 deg FOV (1440x1080 @ 60.3 Hz, global shutter).
-->
<sdf version="1.9">
  <model name="{s.name}_fixed_cam">
    <include>
      <uri>model://{s.name}</uri>
      <name>{s.name}</name>
    </include>

    <link name="cam_link">
      <pose degrees="true">{_f(x)} 0 0 0 {cam_tilt_deg:g} 0</pose>
      <inertial>
        <mass>{_f(s.cam_mass_kg)}</mass>
        <inertia><ixx>1e-6</ixx><iyy>1e-6</iyy><izz>1e-6</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <visual name="cam_body">
        <geometry><box><size>0.03 0.05 0.03</size></box></geometry>
        <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material>
      </visual>
      <visual name="cam_lens">
        <pose degrees="true">0.02 0 0 0 90 0</pose>
        <geometry><cylinder><radius>0.01</radius><length>0.01</length></cylinder></geometry>
        <material><ambient>0.2 0.4 0.9 1</ambient><diffuse>0.2 0.4 0.9 1</diffuse></material>
      </visual>
      <sensor name="chase_camera" type="camera">
        <gz_frame_id>cam_link</gz_frame_id>
        <topic>chase/camera/image</topic>
        <camera>
          <horizontal_fov>{hfov_rad:.7f}</horizontal_fov>
          <image><width>{width}</width><height>{height}</height><format>R8G8B8</format></image>
          <clip><near>0.1</near><far>1500</far></clip>
        </camera>
        <always_on>1</always_on>
        <update_rate>{rate_hz:g}</update_rate>
        <visualize>1</visualize>
      </sensor>
    </link>

    <joint name="cam_joint" type="fixed">
      <parent>{s.name}::base_link</parent>
      <child>cam_link</child>
    </joint>
  </model>
</sdf>
"""


def model_config(name: str, desc: str) -> str:
    return (f'<?xml version="1.0"?>\n<model>\n  <name>{name}</name>\n  <version>1.0</version>\n'
            f'  <sdf version="1.9">model.sdf</sdf>\n  <description>{desc}</description>\n</model>\n')


def parm_text(d: KsisrDesign) -> str:
    s = d.spec
    lines = ["# AUTO-GENERATED by sim/gazebo_vehicle.py -- ArduCopter 4.6 parameters for KSISR (loaded AFTER chase_sitl.parm).",
             f"# {s.mass_kg} kg, TWR {s.twr}, CdA {s.drag_area_m2} m^2, tilt {s.tilt_at_vmax_deg:g} deg at v_max ~ {d.v_max_mps:.1f} m/s. "
             "SITL model assumptions, not real hardware values.",
             "# Roll/pitch rate PIDs = 0.6x default (higher control authority than iris); MOT_THST_* matched to model thrust curve."]
    for k, v in ardupilot_params(d).items():
        lines.append(f"{k:<16}{v:g}")
    return "\n".join(lines) + "\n"


def write_all(models_dir: Path = MODELS_DIR, parm_path: Path = PARM_PATH, spec: KsisrSpec = KsisrSpec()) -> KsisrDesign:
    d = design(spec)
    base = Path(models_dir) / spec.name
    cam = Path(models_dir) / f"{spec.name}_fixed_cam"
    for p in (base, cam):
        p.mkdir(parents=True, exist_ok=True)
    (base / "model.sdf").write_text(model_sdf(d), encoding="utf-8")
    (base / BODY_MESH_REL).parent.mkdir(parents=True, exist_ok=True)
    (base / BODY_MESH_REL).write_bytes(body_mesh_stl(spec))
    (base / NACELLE_MESH_REL).write_bytes(nacelle_mesh_stl(spec))
    (base / ARM_WING_MESH_REL).write_bytes(arm_wing_mesh_stl(spec))
    (base / TAIL_FIN_MESH_REL).write_bytes(tail_fin_mesh_stl(spec))
    (base / "model.config").write_text(model_config(spec.name, f"KSISR heavy FPV quad {spec.mass_kg} kg, TWR {spec.twr}, "
                                                    f"CdA {spec.drag_area_m2} m^2 (drone_chase, auto-generated)"), encoding="utf-8")
    (cam / "model.sdf").write_text(fixed_cam_sdf(d), encoding="utf-8")
    (cam / "model.config").write_text(model_config(f"{spec.name}_fixed_cam", "KSISR + body-fixed camera (drone_chase): "
                                                   "45 deg down tilt, 90x73.7 deg FOV."), encoding="utf-8")
    Path(parm_path).write_text(parm_text(d), encoding="utf-8")
    return d


def spawn_z(spec: KsisrSpec = KsisrSpec()) -> float:
    """Spawn height above ground (flat fuselage base resting at U = 0) + 5 mm clearance."""
    return round(-spec.body_bottom_z_m + 0.005, 4)


if __name__ == "__main__":
    import json
    d = write_all()
    print(json.dumps(d.as_dict(), indent=1, ensure_ascii=False))
    print(parm_text(d))
