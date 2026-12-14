# Installation and Testing Guide

Target environment: Ubuntu 22.04 LTS, Python 3.10+, NumPy, SciPy, CVXPY, Clarabel (or optional MOSEK), pyproj, and PySide6.

## 1. Environment Setup

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt            # core + planner (headless)
# Optional, for the GUI:
pip install -r requirements-gui.txt
```

Run all commands below from the repository root with `PYTHONPATH=.` (`pytest` sets this automatically via `pytest.ini`).

## 2. Quick Check: Planner

```bash
python -m pytest -q tests/test_planner.py tests/test_dnb.py tests/test_direct_intcptv_1.py
```

Covers exact target-state capture, velocity/acceleration/jerk/tilt/thrust bounds, delay compensation (`tau`), FOV and safety-distance constraints, FPV thrust-limited dynamics, Direct Intercept (`DI_v1`), and seamless approach modes (`DnB` / `UtI` / `DnBR` / `UtR`).

## 3. Full Test Suite

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

Runs all core (EKF, predictor, SOCP planner, Direct Intercept, visual follow), ROS pure-Python helpers, simulation/terrain/birds, and GUI tests. Without PySide6 (`requirements.txt` only), GUI test files skip automatically.

## 4. Submodule Test Suites

```bash
python -m pytest -q last_phase_guidance/tests
"Drone Detection/.venv/bin/python" -m unittest discover -s "Drone Detection/tests" -v
```

## 5. Launching the Internal GUI

```bash
python -m gui --dataset data/aircraft_meta.json      # or data/bird_meta.json (3D)
```

The SOCP planner is used automatically when `cvxpy` is installed; otherwise the GUI falls back to `StraightLineStubPlanner`. The internal simulator assumes an ideal drone (`tau = 0`).

## 6. Troubleshooting

- `ModuleNotFoundError: No module named 'pyproj' / 'cvxpy'` — run `pip install -r requirements.txt` inside the active virtual environment.
- Frequent `SolverError` or `status=fallback_brake` — inspect `plan.info`; a zero-drag retry executes before falling back to braking.
- GUI tests hang or fail with an `xcb` error — export `QT_QPA_PLATFORM=offscreen`.
- Solver performance differences — verify installed `cvxpy` / `clarabel` (or `Mosek`) versions via `pip list | grep -iE "cvxpy|clarabel|mosek"`.
