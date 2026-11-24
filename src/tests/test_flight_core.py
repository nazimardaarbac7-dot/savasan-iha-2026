"""Unit tests for common geometry, Dubins HSS avoidance, GeofenceGuardian, and takeoff/landing builders."""

from __future__ import annotations

import json
import math
from pathlib import Path

from pymavlink import mavutil

from src.common.geo import (
    Origin,
    bearing_deg,
    enu_to_wgs84,
    enu_yaw_rad_to_heading_deg,
    haversine_m,
    heading_deg_to_enu_yaw_rad,
    point_in_polygon_xy,
    segment_intersects_circle_2d,
    wgs84_to_enu,
)
from src.flight_core.dubins_avoidance import (
    GeofenceGuardian,
    HssCircle,
    compute_dubins_path,
    plan_hss_free_path,
)
from src.flight_core.takeoff_landing import (
    build_landing_mission,
    build_patrol_mission,
    build_takeoff_mission,
)


def _load_arena_geometry():
    cfg_path = Path(__file__).resolve().parents[2] / "mock_server" / "arena_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    orig = Origin(**cfg["origin"])
    poly_xy = [wgs84_to_enu(p["lat"], p["lon"], orig.alt, orig)[:2] for p in cfg["geofence"]["polygon"]]
    hss = []
    for z in cfg["hss_zones"]:
        ex, ny, _ = wgs84_to_enu(z["hssEnlem"], z["hssBoylam"], orig.alt, orig)
        hss.append(HssCircle(zone_id=int(z["id"]), cx=ex, cy=ny, radius_m=float(z["hssYaricap"])))
    return cfg, orig, poly_xy, hss


def test_wgs84_enu_roundtrip_and_bearings() -> None:
    orig = Origin(37.9776, 41.8417, 610.0)
    lat, lon, alt = enu_to_wgs84(180.0, 120.0, 0.0, orig)
    e, n, u = wgs84_to_enu(lat, lon, alt, orig)
    assert abs(e - 180.0) < 0.05
    assert abs(n - 120.0) < 0.05
    assert abs(u) < 0.01

    dist = haversine_m(orig.lat, orig.lon, lat, lon)
    assert abs(dist - math.hypot(180.0, 120.0)) < 1.5

    assert abs(bearing_deg(orig.lat, orig.lon, orig.lat + 0.001, orig.lon) - 0.0) < 0.5
    assert abs(bearing_deg(orig.lat, orig.lon, orig.lat, orig.lon + 0.001) - 90.0) < 0.5

    yaw = heading_deg_to_enu_yaw_rad(90.0)
    assert abs(yaw - 0.0) < 1e-6
    assert abs(enu_yaw_rad_to_heading_deg(math.pi / 2.0) - 0.0) < 1e-6


def test_dubins_path_endpoint_and_spacing() -> None:
    path = compute_dubins_path((0.0, 0.0, math.pi / 2.0), (200.0, 200.0, 0.0), turn_radius_m=55.0, step_m=15.0)
    assert path.length_m > math.hypot(200.0, 200.0)
    gx, gy = path.waypoints_xy[-1]
    assert math.hypot(gx - 200.0, gy - 200.0) < 1.5


def test_hss_avoidance_clears_single_and_multi_cylinders() -> None:
    _, _, poly_xy, hss = _load_arena_geometry()
    # Direct path cuts straight through HSS zone 1 (-160, 140, r=60)
    path1 = plan_hss_free_path(
        start_xy=(-340.0, 140.0),
        start_yaw_enu_rad=0.0,
        goal_xy=(40.0, 140.0),
        hss_circles=hss,
        turn_radius_m=55.0,
        safety_margin_m=30.0,
        polygon_xy=poly_xy,
    )
    assert len(path1.waypoints_xy) >= 4
    for i in range(1, len(path1.waypoints_xy)):
        ax, ay = path1.waypoints_xy[i - 1]
        bx, by = path1.waypoints_xy[i]
        assert point_in_polygon_xy(bx, by, poly_xy)
        for z in hss:
            assert not segment_intersects_circle_2d(ax, ay, bx, by, z.cx, z.cy, z.radius_m + 15.0)

    # Diagonal path cutting near both HSS zones
    path2 = plan_hss_free_path(
        start_xy=(-300.0, 260.0),
        start_yaw_enu_rad=-math.pi / 4.0,
        goal_xy=(350.0, -300.0),
        hss_circles=hss,
        turn_radius_m=55.0,
        safety_margin_m=28.0,
        polygon_xy=poly_xy,
    )
    for i in range(1, len(path2.waypoints_xy)):
        ax, ay = path2.waypoints_xy[i - 1]
        bx, by = path2.waypoints_xy[i]
        assert point_in_polygon_xy(bx, by, poly_xy)
        for z in hss:
            assert not segment_intersects_circle_2d(ax, ay, bx, by, z.cx, z.cy, z.radius_m + 10.0)


def test_geofence_guardian_recovery() -> None:
    cfg, _, poly_xy, _ = _load_arena_geometry()
    guardian = GeofenceGuardian(
        poly_xy,
        min_alt_m=cfg["geofence"]["min_alt_m"],
        max_alt_m=cfg["geofence"]["max_alt_m"],
    )
    safe, rec = guardian.check_and_recover(0.0, 0.0, 100.0)
    assert safe and rec is None

    # Near East geofence wall (polygon extends to +600m)
    safe2, rec2 = guardian.check_and_recover(560.0, 0.0, 100.0)
    assert not safe2 and rec2 is not None
    assert rec2[0] < 560.0

    # Altitude breach
    safe3, rec3 = guardian.check_and_recover(0.0, 0.0, 245.0)
    assert not safe3 and rec3 is not None
    assert 45.0 <= rec3[2] <= 230.0


def test_mission_builders_structure() -> None:
    _, orig, poly_xy, hss = _load_arena_geometry()
    tk = build_takeoff_mission(orig, runway_heading_deg=0.0, target_alt_m=80.0)
    assert tk[1].command == mavutil.mavlink.MAV_CMD_NAV_TAKEOFF
    assert tk[2].command == mavutil.mavlink.MAV_CMD_NAV_LOITER_UNLIM

    patrol = build_patrol_mission(
        orig,
        start_enu=(-60.0, 340.0),
        start_heading_deg=14.0,
        patrol_waypoints_enu=[(350.0, 220.0), (460.0, -80.0), (380.0, -340.0), (350.0, -40.0)],
        hss_circles=hss,
        polygon_xy=poly_xy,
    )
    assert patrol[-1].command == mavutil.mavlink.MAV_CMD_DO_JUMP
    jump_target = patrol[int(patrol[-1].param1)]
    j_e, j_n, _ = wgs84_to_enu(jump_target.lat, jump_target.lon, jump_target.alt_m, orig)
    assert math.hypot(j_e - 350.0, j_n - 220.0) < 5.0, f"DO_JUMP should loop to patrol_waypoints_enu[0], not {(j_e, j_n)}"
    for wp in patrol[:-1]:
        if wp.command == mavutil.mavlink.MAV_CMD_NAV_WAYPOINT:
            ex, ny, _ = wgs84_to_enu(wp.lat, wp.lon, wp.alt_m, orig)
            assert point_in_polygon_xy(ex, ny, poly_xy)
            for z in hss:
                assert math.hypot(ex - z.cx, ny - z.cy) >= z.radius_m + 10.0

    land = build_landing_mission(orig)
    cmds = [wp.command for wp in land]
    assert mavutil.mavlink.MAV_CMD_DO_LAND_START in cmds
    assert cmds[-1] == mavutil.mavlink.MAV_CMD_NAV_LAND
    assert len(land) == 6

    # Landing from NE (300, 150) where straight line to downwind (170, -340) cuts straight through HSS #2 (220, -160, r=75)
    land_hss = build_landing_mission(
        orig,
        runway_center_x=0.0,
        approach_alt_m=55.0,
        start_enu=(300.0, 150.0),
        start_heading_deg=180.0,
        hss_circles=hss,
        polygon_xy=poly_xy,
    )
    assert len(land_hss) > 6, "Expected HSS-free Dubins detour waypoints to be prepended before downwind"
    nav_pts = [(300.0, 150.0)]
    for wp in land_hss[1:]:
        if wp.command == mavutil.mavlink.MAV_CMD_DO_LAND_START:
            break
        if wp.command == mavutil.mavlink.MAV_CMD_NAV_WAYPOINT:
            ex, ny, _ = wgs84_to_enu(wp.lat, wp.lon, wp.alt_m, orig)
            nav_pts.append((ex, ny))
    for i in range(1, len(nav_pts)):
        ax, ay = nav_pts[i - 1]
        bx, by = nav_pts[i]
        for z in hss:
            assert not segment_intersects_circle_2d(ax, ay, bx, by, z.cx, z.cy, z.radius_m + 10.0)
