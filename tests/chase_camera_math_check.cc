// Test harness for ChaseCameraMath.hh (compiled and run by tests/test_chase_camera.py).
#include <cmath>
#include <cstdio>
#include <cstring>
#include "../sim/gazebo/plugins/ChaseCameraMath.hh"
using namespace drone_chase;

int main(int argc, char **argv)
{
  const char *mode = argc > 1 ? argv[1] : "straight";
  ChaseCamState s;
  const double dt = 1.0 / 60.0;
  double x = 100, y = -50, z = 30, yaw0 = 1.0;
  for (int k = 0; k <= 600; ++k)        // 10 s @ 60 Hz
  {
    const double t = k * dt;
    double body = yaw0;
    if (!std::strcmp(mode, "straight")) { x = 100 + 47.0 * t; }                       // fly East at 47 m/s
    else if (!std::strcmp(mode, "hover")) { }                                          // hover in place, body yaw 1.0
    else if (!std::strcmp(mode, "turn"))                                                // East for 5 s, then North
    { if (t < 5) x = 100 + 20 * t; else { x = 200; y = -50 + 20 * (t - 5); } }
    else if (!std::strcmp(mode, "wrap"))                                                // West (yaw ±π) with small noise
    { x = 100 - 15 * t; y = -50 + 0.05 * std::sin(37 * t); }
    UpdateYaw(s, t, x, y, body);
    double c[3];
    CameraPosition(s, x, y, z, 5.0, 15.0, c);
    std::printf("%.4f %.6f %.4f %.4f %.4f %.4f %.4f %.4f\n", t, s.yaw, x, y, z, c[0], c[1], c[2]);
  }
  return 0;
}
