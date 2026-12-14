import math

import numpy as np
import pytest

from core.models import CTRV, ConstantVelocity, CTRVParams, CVParams, MotionModel


def num_jac(fun, x, eps=1e-6):
    x = np.asarray(x, float)
    f0 = np.asarray(fun(x))
    J = np.zeros((f0.size, x.size))
    for i in range(x.size):
        d = np.zeros(x.size)
        d[i] = eps
        J[:, i] = (np.asarray(fun(x + d)) - np.asarray(fun(x - d))) / (2 * eps)
    return J


@pytest.mark.parametrize("tau", [None, 4.0])
def test_ctrv_jacobians_match_numeric(tau):
    m = CTRV(CTRVParams(tau_omega_s=tau))
    rng = np.random.default_rng(1)
    for _ in range(200):
        x = np.array([rng.normal() * 50, rng.normal() * 50, rng.uniform(0.5, 30), rng.uniform(-3, 3),
                      rng.choice([0.0, 1e-6, -1e-5, rng.normal() * 0.5])])
        dt = float(rng.choice([0.05, 0.1, 0.5]))
        assert np.allclose(m.F(x, dt), num_jac(lambda y: m.f(y, dt), x), atol=1e-6)
        assert np.allclose(m.H(x), num_jac(m.h, x), atol=1e-6)


def test_cv_jacobians_and_linearity():
    m = ConstantVelocity()
    x = np.array([1.0, 2.0, 3.0, -4.0])
    assert np.allclose(m.F(x, 0.5), num_jac(lambda y: m.f(y, 0.5), x))
    assert np.allclose(m.H(x), np.eye(4))
    assert np.allclose(m.h(x), x)


def test_ctrv_omega_to_zero_is_continuous_and_matches_straight_line():
    """As omega -> 0, the Taylor branch matches the sin/theta branch, and omega = 0 yields an exact straight line."""
    m = CTRV()
    x = np.array([5.0, -3.0, 12.0, 0.7, 0.0])
    dt = 0.5
    straight = np.array([5.0 + 12 * dt * math.cos(0.7), -3.0 + 12 * dt * math.sin(0.7), 12.0, 0.7, 0.0])
    assert np.allclose(m.f(x, dt), straight, atol=1e-12)
    prev = m.f(x, dt)
    for om in (1e-12, 1e-9, 1e-6, 1e-4, 1e-3):                 # crosses theta_series_eps threshold
        xx = x.copy()
        xx[4] = om
        cur = m.f(xx, dt)
        assert np.all(np.isfinite(cur))
        assert np.linalg.norm(cur[:2] - straight[:2]) < 12 * dt * abs(om) * dt        # O(omega) difference
        assert np.linalg.norm(cur[:2] - prev[:2]) < 0.5                                # no step discontinuity
        prev = cur
    # continuity of F across the branch threshold
    eps = m.p.theta_series_eps
    om_c = 2 * eps / dt
    Fa = m.F(np.array([0, 0, 10.0, 0.3, om_c * 0.999]), dt)
    Fb = m.F(np.array([0, 0, 10.0, 0.3, om_c * 1.001]), dt)
    assert np.allclose(Fa, Fb, atol=1e-5)


def test_ctrv_arc_is_exact():
    m = CTRV()
    v, om, psi0, dt = 10.0, 0.4, 0.3, 2.0
    x1 = m.f(np.array([0, 0, v, psi0, om]), dt)
    R = v / om
    assert np.isclose(x1[0], R * (math.sin(psi0 + om * dt) - math.sin(psi0)))
    assert np.isclose(x1[1], -R * (math.cos(psi0 + om * dt) - math.cos(psi0)))
    assert np.isclose(x1[3], psi0 + om * dt)


def test_ctrv_low_speed_freezes_heading_and_inflates_q():
    m = CTRV(CTRVParams(v_freeze_mps=0.3, sigma_psi_stop_rad=0.2))
    x = np.array([1.0, 2.0, 0.1, 1.0, 0.5])               # v = 0.1 < 0.3 with nonzero omega in state
    y = m.f(x, 0.5)
    assert y[3] == pytest.approx(1.0)                      # heading frozen
    assert y[4] == 0.0                                     # omega -> 0
    F = m.F(x, 0.5)
    assert F[3, 4] == 0.0 and F[4, 4] == 0.0 and F[3, 3] == 1.0
    Q = m.Q(x, 0.5)
    assert Q[3, 3] == pytest.approx(0.2 ** 2 * 0.5)        # Q_psi = sigma_psi_stop^2 * dt
    assert Q[4, 4] == pytest.approx(m.p.init_sigma_omega_rad_s ** 2) and Q[3, 4] == 0.0   # omega resets to prior, uncorrelated with psi
    H = m.H(x)
    assert np.all(H[2:, 3] == 0.0) and H[2, 2] == pytest.approx(math.cos(1.0))     # heading is unobservable when stopped
    assert np.any(m.H(np.array([1.0, 2.0, 5.0, 1.0, 0.5]))[2:, 3] != 0.0)
    # above threshold: heading advances with omega
    z = m.f(np.array([1.0, 2.0, 5.0, 1.0, 0.5]), 0.5)
    assert z[3] == pytest.approx(1.25)
    assert m.Q(np.array([0, 0, 5.0, 1.0, 0.5]), 0.5)[4, 4] > 0.0


@pytest.mark.parametrize("model", [CTRV(), CTRV(CTRVParams(tau_omega_s=5.0)), ConstantVelocity()])
def test_q_symmetric_psd(model):
    x = np.array([0, 0, 10.0, 0.4, 0.1])[:model.n] if model.n == 5 else np.array([0, 0, 8.0, 6.0])
    for dt in (0.02, 0.1, 0.5, 2.0):
        Q = model.Q(x, dt)
        assert np.allclose(Q, Q.T)
        assert np.linalg.eigvalsh(Q).min() > -1e-12 * max(1.0, np.abs(Q).max())


def test_q_consistent_under_step_splitting():
    """P(0 -> 1 s) via one step vs ten 0.1 s steps: exact for CV, within 1% for CTRV (omega = 0)."""
    for model, x in ((ConstantVelocity(), np.array([0, 0, 10.0, 0.0])),
                     (CTRV(), np.array([0, 0, 10.0, 0.0, 0.0]))):
        def run(n):
            P = np.zeros((model.n, model.n))
            xx = x.copy()
            for _ in range(n):
                F, Q = model.F(xx, 1.0 / n), model.Q(xx, 1.0 / n)
                P = F @ P @ F.T + Q
                xx = model.f(xx, 1.0 / n)
            return P
        P1, P10 = run(1), run(10)
        tol = 1e-9 if model.n == 4 else 0.01
        assert np.allclose(P1[:2, :2], P10[:2, :2], rtol=tol, atol=1e-12)
        if model.n == 5:                                   # heading and turn-rate block
            assert np.allclose(P1[3:, 3:], P10[3:, 3:], rtol=tol)


def test_angle_helpers():
    m = CTRV()
    x = m.normalize(np.array([0, 0, -1.0, 3 * math.pi, 0.0]))
    assert x[2] == 0.0 and -math.pi <= x[3] < math.pi
    d = m.residual(np.array([0, 0, 1, math.pi - 0.01, 0]), np.array([0, 0, 1, -math.pi + 0.01, 0]))
    assert d[3] == pytest.approx(-0.02)


def test_initial_state():
    m = CTRV()
    Rp, Rv = np.eye(2) * 0.25, np.eye(2) * 0.04
    x, P = m.initial_state([1.0, 2.0], [0.0, 10.0], Rp, Rv)
    assert x[2] == pytest.approx(10.0) and x[3] == pytest.approx(math.pi / 2)
    assert P[3, 3] == pytest.approx(0.04 / 100.0)           # sigma_psi^2 = sigma_v^2 / v^2
    xs, Ps = m.initial_state([1.0, 2.0], [0.01, 0.0], Rp, Rv)  # below speed threshold: unknown heading
    assert Ps[3, 3] == pytest.approx(math.pi ** 2)
    xk, Pk = m.initial_state([1.0, 2.0], [0.01, 0.0], Rp, Rv, prior=(np.array([0, 0, 0.0, 0.8, 0.0]), np.diag([1, 1, 1, 0.01, 1.0])))
    assert xk[3] == pytest.approx(0.8) and Pk[3, 3] < 0.1                          # re-init while stopped preserves prior heading
    x0, P0 = m.initial_state([1.0, 2.0], None, Rp, None)
    assert P0[2, 2] > 1.0 and P0[3, 3] > 1.0
    cv = ConstantVelocity()
    xc, Pc = cv.initial_state([1.0, 2.0], [3.0, 4.0], Rp, Rv)
    assert np.allclose(xc, [1, 2, 3, 4]) and np.allclose(Pc[2:, 2:], Rv)


def test_interface_is_abstract_and_extensible():
    with pytest.raises(TypeError):
        MotionModel()                                      # type: ignore[abstract]

    class Drift(ConstantVelocity):                         # custom model subclasses the abstract interface
        name = "drift"
    assert Drift().n == 4


def test_regularize_decouples_heading_only_when_stopped():
    m = CTRV()
    A = np.random.default_rng(0).normal(size=(5, 5))
    P = A @ A.T + np.eye(5)
    stopped, moving = np.array([0, 0, 0.1, 0.3, 0.0]), np.array([0, 0, 8.0, 0.3, 0.1])
    Q = m.regularize(stopped, P)
    assert np.all(Q[3, :3] == 0.0) and np.all(Q[:3, 3] == 0.0) and Q[3, 3] == P[3, 3] and Q[3, 4] == P[3, 4]
    assert np.linalg.eigvalsh(Q).min() > 0.0                      # remains positive definite
    assert np.array_equal(m.regularize(moving, P), P)


def test_start_noise_isotropic_only_when_frozen():
    base = CTRV(CTRVParams(sigma_start_mps2=0.0))
    start = CTRV(CTRVParams(sigma_start_mps2=3.0))
    x = np.array([0, 0, 0.0, 0.0, 0.0])
    d = start.Q(x, 0.5) - base.Q(x, 0.5)
    assert d[0, 0] == pytest.approx(9.0 * 0.5 ** 3 / 3) and d[1, 1] == pytest.approx(9.0 * 0.5 ** 3 / 3)
    xm = np.array([0, 0, 5.0, 0.0, 0.0])
    assert np.allclose(start.Q(xm, 0.5), base.Q(xm, 0.5))


def test_degenerate_flag_and_prediction_model_split():
    from core.ekf import TrackerConfig
    m = CTRV()
    P = np.eye(5)
    P[3, 3] = 4.0
    assert m.is_degenerate(np.array([0, 0, 10.0, 0, 0]), P) and not m.is_degenerate(np.array([0, 0, 0.1, 0, 0]), P)
    cfg = TrackerConfig()
    assert cfg.make_pred_model().p.sigma_alpha_rad_s2 > cfg.make_model().p.sigma_alpha_rad_s2
    assert TrackerConfig.from_dict({"pred_ctrv": None}).make_pred_model().p == TrackerConfig().ctrv
    with pytest.raises(ValueError):
        TrackerConfig.from_dict({"bogus": 1})


# ------------------------------------------------------------------ CA
from core.models import CAParams, ConstantAcceleration  # noqa: E402


@pytest.mark.parametrize("tau", [None, 3.0])
def test_ca_exact_discretisation_and_splitting(tau):
    m = ConstantAcceleration(CAParams(sigma_j_mps3=0.7, tau_a_s=tau))
    x = np.array([1.0, 2.0, 3.0, -1.0, 0.5, -0.2])
    if tau is None:                                       # pure CA: p' = p + v*dt + 0.5*a*dt^2
        y = m.f(x, 2.0)
        np.testing.assert_allclose(y, [1 + 6 + 1.0, 2 - 2 - 0.4, 3 + 1.0, -1 - 0.4, 0.5, -0.2])
        q = 0.7 ** 2
        Q = m.Q(x, 1.0)
        assert Q[0, 0] == pytest.approx(q / 20) and Q[0, 2] == pytest.approx(q / 8) and Q[4, 4] == pytest.approx(q)
    else:                                                 # Singer: acceleration decays as exp(-dt/tau)
        assert m.f(x, 3.0)[4] == pytest.approx(0.5 * math.exp(-1.0))
    P1 = m.F(x, 1.0) @ np.eye(6) @ m.F(x, 1.0).T + m.Q(x, 1.0)
    P = np.eye(6)
    for _ in range(10):
        P = m.F(x, 0.1) @ P @ m.F(x, 0.1).T + m.Q(x, 0.1)
    np.testing.assert_allclose(P, P1, rtol=1e-9, atol=1e-12)          # exact under step splitting
    assert np.linalg.eigvalsh(m.Q(x, 0.5)).min() > -1e-12
    np.testing.assert_allclose(m.H(x) @ x, m.h(x))
    xi, Pi = m.initial_state(np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.eye(2), np.eye(2) * 0.1)
    assert xi.shape == (6,) and Pi[4, 4] == pytest.approx(4.0) and m.heading(xi) == pytest.approx(math.atan2(4, 3))
