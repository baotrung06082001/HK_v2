# ros2_nodes/

ROS 2 (Humble) nodes for `drone_chase`. Each node adapts ROS messages to and from `core/` dataclasses and delegates logic to `core/` (`core/pipeline.py`, `core/mission.py`, `core/planner.py`, etc.). Only `vehicle_interface` depends on MAVROS/ArduPilot.
Coordinate and unit conventions: `docs/CONVENTIONS.md`. Environment and launch setup: `docs/SIM_SETUP.md`.

Nodes run as Python modules inside `.venv` (which includes `numpy`, `cvxpy`, and `MOSEK`) rather than colcon-packaged entry points (system Python lacks the optimization libraries):
`.venv/bin/python -m ros2_nodes.<node> --ros-args -p use_sim_time:=true`.

```
scenario_node (sim only)            chase_node                                vehicle_interface_node
 target truth (sim/scenario) ─/chase/car/truth (Odometry ENU)─▶ chase_monitor (evaluation)
 Gazebo set_pose "Target"
 simulated ISAC (sim/link) ─/chase/isac/measurement (JSON)─▶ EKF ─▶ 60 s pred ─▶ planner ─/chase/plan (JSON)─▶ 20 Hz setpoint
                                                             ▲  /chase/prediction (+path)             /mavros/setpoint_raw/local
                                     /chase/drone/state ─────┘◀──────────────────────────────── /mavros/global_position, vfr_hud,
                                     /chase/drone/ready                                          local_position/velocity_local
                                     /chase/go (Trigger) = "Let's go"
                                     /chase/plan/preview (JSON, pre-Go GUI preview only; not flown by vehicle_interface)
```

| Module | Role |
|---|---|
| `codec.py` | Topic/service names and JSON codecs for `Measurement`, `PlanTable`, `PredictionTable`, and detections (pure Python, unit-tested) |
| `chase_node.py` | `core.pipeline.ChasePipeline`: auto CV/CA/CTRV EKF -> 120-row prediction table + sigma -> SOCP planner and mission state machine (`closed_loop:=false` freezes the prediction after Go) |
| `vehicle_core.py` | Pure Python conversion between GPS/AMSL and project ENU, geoid undulation, EKF origin estimation, and `PlanTable` setpoint sampling |
| `vehicle_interface_node.py` | MAVROS interface: auto-takeoff, hold point, and `SET_POSITION_TARGET_LOCAL_NED` setpoint streaming |
| `scenario_node.py` | Plays `configs/scenarios*` target trajectories and simulated ISAC link (`configs/link_long_range.yaml`), publishing measurements at arrival time |
| `eval_core.py`, `chase_monitor.py` | Ground-truth evaluation metrics: arrival time, tracking error, geometric FOV visibility, camera red-blob detection, and detector recall |

Structured messages are serialized as JSON over `std_msgs/String` rather than custom ROS 2 message interfaces; custom messages can be introduced later for onboard deployment.
