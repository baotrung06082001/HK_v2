import math

import numpy as np
import pytest
from pyproj import Geod

from core.geo import (
    GeoFrame,
    Origin,
    _enu_axes_in_ecef,
    bearing_to_yaw_enu,
    swap_ned_enu,
    wrap_pi,
    yaw_enu_to_bearing,
)

ORIGIN = Origin(36.6372, 127.4897, 60.0)
R_EARTH = 6_378_137.0
GEOD = Geod(ellps="WGS84")


@pytest.fixture(scope="module")
def frame():
    return GeoFrame(ORIGIN)


def _geo_err_m(lat1, lon1, alt1, lat2, lon2, alt2):
    """Approximate metric distance between two geodetic points (spherical approximation)."""
    dn = np.deg2rad(lat1 - lat2) * R_EARTH
    de = np.deg2rad(lon1 - lon2) * R_EARTH * np.cos(np.deg2rad(lat1))
    return np.sqrt(dn**2 + de**2 + (alt1 - alt2) ** 2)


# --- Position ---
def test_origin_maps_to_zero(frame):
    enu = frame.geodetic_to_enu(ORIGIN.lat_deg, ORIGIN.lon_deg, ORIGIN.alt_m)
    assert enu.shape == (3,)
    np.testing.assert_allclose(enu, 0.0, atol=1e-6)


def test_roundtrip_enu_geo_enu_below_1mm(frame):
    rng = np.random.default_rng(0)
    enu = np.column_stack([
        rng.uniform(-20e3, 20e3, 1000),
        rng.uniform(-20e3, 20e3, 1000),
        rng.uniform(-50.0, 500.0, 1000),
    ])
    lat, lon, alt = frame.enu_to_geodetic(enu)
    back = frame.geodetic_to_enu(lat, lon, alt)
    assert np.max(np.linalg.norm(back - enu, axis=1)) < 1e-3


def test_roundtrip_geo_enu_geo_below_1mm(frame):
    rng = np.random.default_rng(1)
    lat = ORIGIN.lat_deg + rng.uniform(-0.18, 0.18, 1000)   # ≈ ±20 km
    lon = ORIGIN.lon_deg + rng.uniform(-0.22, 0.22, 1000)
    alt = rng.uniform(0.0, 500.0, 1000)
    lat2, lon2, alt2 = frame.enu_to_geodetic(frame.geodetic_to_enu(lat, lon, alt))
    assert np.max(_geo_err_m(lat, lon, alt, lat2, lon2, alt2)) < 1e-3


@pytest.mark.parametrize("az_deg", [0.0, 90.0, 180.0, 270.0, 33.0])
def test_horizontal_distance_matches_geodesic(frame, az_deg):
    """Point 1 km from origin at azimuth az matches geodesic distance, bearing, and curvature drop."""
    d = 1000.0
    lon2, lat2, _ = GEOD.fwd(ORIGIN.lon_deg, ORIGIN.lat_deg, az_deg, d)
    e, n, u = frame.geodetic_to_enu(lat2, lon2, ORIGIN.alt_m)
    assert math.hypot(e, n) == pytest.approx(d, abs=1e-2)
    assert u == pytest.approx(-d**2 / (2 * R_EARTH), abs=2e-2)  # curvature drop ~ -7.8 cm
    bearing = math.atan2(e, n)  # clockwise from North
    assert wrap_pi(bearing - math.radians(az_deg)) == pytest.approx(0.0, abs=1e-4)


def test_pure_altitude_is_up(frame):
    e, n, u = frame.geodetic_to_enu(ORIGIN.lat_deg, ORIGIN.lon_deg, ORIGIN.alt_m + 123.4)
    assert (e, n) == pytest.approx((0.0, 0.0), abs=1e-6)
    assert u == pytest.approx(123.4, abs=1e-6)


def test_shapes_broadcast(frame):
    assert frame.geodetic_to_enu(36.6, 127.5, 60.0).shape == (3,)
    assert frame.geodetic_to_enu(np.full(5, 36.6), np.full(5, 127.5), 60.0).shape == (5, 3)
    assert frame.geodetic_to_enu(np.full((2, 4), 36.6), 127.5, 60.0).shape == (2, 4, 3)
    lat, lon, alt = frame.enu_to_geodetic([10.0, 20.0, 5.0])
    assert np.ndim(lat) == 0 and np.ndim(alt) == 0
    lat, _, _ = frame.enu_to_geodetic(np.zeros((7, 3)))
    assert lat.shape == (7,)


def test_enu_axes_orthonormal_right_handed():
    R = _enu_axes_in_ecef(ORIGIN.lat_deg, ORIGIN.lon_deg)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_origin_from_json_and_validation(tmp_path):
    p = tmp_path / "o.json"
    p.write_text('{"lat_deg": 36.6, "lon_deg": 127.5, "alt_m": 60.0, "alt_datum": "AMSL"}')
    o = Origin.from_json(p)
    assert (o.lat_deg, o.lon_deg, o.alt_m, o.alt_datum) == (36.6, 127.5, 60.0, "AMSL")
    with pytest.raises(ValueError):
        Origin(91.0, 0.0)
    with pytest.raises(ValueError):
        Origin(0.0, 181.0)


# --- Velocity ---
def test_swap_ned_enu_is_involution():
    v = np.array([3.0, -4.0, 1.5])  # N, E, D
    np.testing.assert_array_equal(swap_ned_enu(v), [-4.0, 3.0, -1.5])
    np.testing.assert_array_equal(swap_ned_enu(swap_ned_enu(v)), v)


def test_vel_without_latlon_is_pure_swap(frame):
    v_ned = np.array([[10.0, 2.0, -1.0], [0.0, -5.0, 0.3]])
    np.testing.assert_array_equal(frame.vel_ned_to_enu(v_ned), swap_ned_enu(v_ned))
    np.testing.assert_array_equal(frame.vel_enu_to_ned(swap_ned_enu(v_ned)), v_ned)


def test_vel_at_origin_equals_swap(frame):
    v_ned = np.array([7.0, -3.0, 0.5])
    got = frame.vel_ned_to_enu(v_ned, ORIGIN.lat_deg, ORIGIN.lon_deg)
    np.testing.assert_allclose(got, swap_ned_enu(v_ned), atol=1e-12)


def test_vel_roundtrip_and_norm(frame):
    rng = np.random.default_rng(2)
    n = 500
    lat = ORIGIN.lat_deg + rng.uniform(-0.2, 0.2, n)
    lon = ORIGIN.lon_deg + rng.uniform(-0.2, 0.2, n)
    v_ned = rng.normal(0.0, 20.0, (n, 3))
    v_enu = frame.vel_ned_to_enu(v_ned, lat, lon)
    np.testing.assert_allclose(np.linalg.norm(v_enu, axis=1), np.linalg.norm(v_ned, axis=1), rtol=1e-12)
    np.testing.assert_allclose(frame.vel_enu_to_ned(v_enu, lat, lon), v_ned, atol=1e-9)


def test_meridian_convergence(frame):
    """Northward velocity east of origin rotates westward by meridian convergence dlon * sin(lat) in origin ENU."""
    dlon = 0.05  # deg ~ 4.5 km
    v = frame.vel_ned_to_enu([1.0, 0.0, 0.0], ORIGIN.lat_deg, ORIGIN.lon_deg + dlon)
    gamma = math.atan2(-v[0], v[1])
    expected = math.radians(dlon) * math.sin(math.radians(ORIGIN.lat_deg))
    assert gamma == pytest.approx(expected, rel=1e-3)


# --- Angles ---
def test_wrap_pi_range():
    a = np.linspace(-10.0, 10.0, 2001)
    w = wrap_pi(a)
    assert np.all(w >= -math.pi) and np.all(w < math.pi)
    np.testing.assert_allclose(np.sin(w), np.sin(a), atol=1e-12)
    np.testing.assert_allclose(np.cos(w), np.cos(a), atol=1e-12)
    assert wrap_pi(math.pi) == pytest.approx(-math.pi)


@pytest.mark.parametrize("bearing_deg, psi", [
    (0.0, math.pi / 2), (90.0, 0.0), (180.0, -math.pi / 2), (270.0, -math.pi),
])
def test_bearing_yaw(bearing_deg, psi):
    got = bearing_to_yaw_enu(math.radians(bearing_deg))
    assert wrap_pi(got - psi) == pytest.approx(0.0, abs=1e-12)
    assert yaw_enu_to_bearing(psi) == pytest.approx(math.radians(bearing_deg) % (2 * math.pi), abs=1e-12)


def test_bearing_yaw_roundtrip():
    b = np.linspace(0.0, 2 * math.pi, 100, endpoint=False)
    np.testing.assert_allclose(yaw_enu_to_bearing(bearing_to_yaw_enu(b)), b, atol=1e-12)
