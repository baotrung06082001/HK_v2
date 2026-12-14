// ChaseCameraMath.hh -- pure math (no Gazebo dependency) for the ChaseCamera GUI plugin: computes the "behind"
// heading from horizontal velocity (sampled over >= vwin seconds with low-pass yaw filtering) and places the camera
// `dist` m away at `elevDeg` degrees elevation.
// Test: tests/test_chase_camera.py (compiles chase_camera_math_check.cc with g++ and checks numeric output).
#pragma once

#include <algorithm>
#include <cmath>

namespace drone_chase
{
struct ChaseCamState
{
  bool init = false;       // initial yaw has been captured
  double yaw = 0.0;        // filtered "forward" yaw [rad], ENU (x = E, y = N)
  double sx = 0.0, sy = 0.0, st = 0.0;  // last horizontal position sample for velocity estimate
  bool haveSample = false;
  double targetYaw = 0.0;  // target yaw (velocity heading when fast enough, otherwise held)
  double lastT = 0.0;
};

inline double WrapPi(double a)
{
  return std::atan2(std::sin(a), std::cos(a));
}

/// Update "forward" yaw: tracks horizontal velocity when |v| >= vmin, otherwise holds previous yaw (initial: bodyYaw).
/// t [s] monotonic GUI clock; tau [s] filter time constant; vwin [s] velocity sampling window.
inline void UpdateYaw(ChaseCamState &s, double t, double x, double y, double bodyYaw,
                      double tau = 0.35, double vmin = 2.0, double vwin = 0.1)
{
  if (!s.init)
  {
    s.init = true;
    s.yaw = s.targetYaw = bodyYaw;
    s.sx = x; s.sy = y; s.st = t; s.haveSample = true;
    s.lastT = t;
    return;
  }
  const double dts = t - s.st;
  if (dts >= vwin)
  {
    const double vx = (x - s.sx) / dts, vy = (y - s.sy) / dts;
    if (std::hypot(vx, vy) >= vmin)
      s.targetYaw = std::atan2(vy, vx);
    s.sx = x; s.sy = y; s.st = t;
  }
  const double dt = t - s.lastT;
  s.lastT = t;
  if (dt > 0.0)
  {
    const double a = 1.0 - std::exp(-dt / std::max(tau, 1e-3));
    s.yaw = WrapPi(s.yaw + a * WrapPi(s.targetYaw - s.yaw));
  }
}

/// Camera position: offset dist*cos(elev) along -yaw and dist*sin(elev) upward from target (px, py, pz).
inline void CameraPosition(const ChaseCamState &s, double px, double py, double pz, double dist, double elevDeg,
                           double out[3])
{
  const double e = elevDeg * M_PI / 180.0;
  const double back = dist * std::cos(e), up = dist * std::sin(e);
  out[0] = px - back * std::cos(s.yaw);
  out[1] = py - back * std::sin(s.yaw);
  out[2] = pz + up;
}
}  // namespace drone_chase
