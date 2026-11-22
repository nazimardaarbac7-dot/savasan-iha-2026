"""Live 3D Gazebo Harmonic Flight Core verification: takeoff -> Dubins HSS avoidance -> RTL -> landing."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, "/workspace")

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

from src.common.geo import (
    Origin,
    enu_to_wgs84,
    heading_deg_to_enu_yaw_rad,
    wgs84_to_enu,
)
from src.common.server_client import CompetitionServerClient
from src.flight_core.dubins_avoidance import (
    GeofenceGuardian,
    HssCircle,
    plan_hss_free_path,
)
from src.flight_core.mavlink_client import ArduPlaneClient, MissionWaypoint
from src.flight_core.takeoff_landing import (
    execute_autonomous_landing,
    execute_autonomous_takeoff,
)
from pymavlink import mavutil


def capture_airborne_frame(out_jpg: str, timeout_s: float = 15.0) -> dict:
    rclpy.init()
    info = {}

    class Snap(Node):
        def __init__(self) -> None:
            super().__init__("phase2_airborne_snap")
            self.sub = self.create_subscription(Image, "/uav_0/camera/image_raw", self._cb, 1)

        def _cb(self, msg: Image) -> None:
            if info:
                return
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))
            bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.imwrite(out_jpg, bgr)
            info["shape"] = list(bgr.shape)
            info["mean_brightness"] = round(float(bgr.mean()), 2)

    node = Snap()
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline and not info:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not info:
        raise RuntimeError("Failed to capture airborne nose camera frame")
    return info


def fly_guided_waypoint(
    client: ArduPlaneClient,
    origin: Origin,
    east: float,
    north: float,
    alt_agl: float,
    hss_circles: list[HssCircle],
    guardian: GeofenceGuardian,
    accept_radius_m: float = 55.0,
    timeout_s: float = 90.0,
) -> float:
    """Fly to target ENU waypoint in GUIDED mode while tracking minimum HSS clearance."""
    lat, lon, _ = enu_to_wgs84(east, north, alt_agl, origin)
    if not client.set_mode("GUIDED"):
        raise RuntimeError("Could not enter GUIDED mode")
    min_hss_clearance = float("inf")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = client.get_state()
        cur_e, cur_n, _ = wgs84_to_enu(st.lat, st.lon, st.alt_agl, origin)
        safe, recovery = guardian.check_and_recover(cur_e, cur_n, st.alt_agl)
        if not safe and recovery is not None:
            rlat, rlon, _ = enu_to_wgs84(recovery[0], recovery[1], recovery[2], origin)
            client.goto_guided(rlat, rlon, recovery[2])
        else:
            client.goto_guided(lat, lon, alt_agl)

        for z in hss_circles:
            clearance = math.hypot(cur_e - z.cx, cur_n - z.cy) - z.radius_m
            min_hss_clearance = min(min_hss_clearance, clearance)
        if math.hypot(cur_e - east, cur_n - north) <= accept_radius_m:
            return min_hss_clearance
        time.sleep(0.5)
    raise TimeoutError(f"Did not reach GUIDED waypoint ({east:.1f}, {north:.1f}) within {timeout_s}s")


def main() -> int:
    server_url = os.environ.get("MOCK_SERVER_URL", "http://mock-server:8000")
    srv = CompetitionServerClient(base_url=server_url, kadi="takim1", sifre="sifre1", team_id=1)
    for _ in range(30):
        try:
            srv.login()
            break
        except Exception:
            time.sleep(1.0)
    else:
        srv.login()
    srv.admin_reset()
    cfg = srv.get_arena_config()
    origin = Origin(**cfg["origin"])
    poly_xy = [wgs84_to_enu(p["lat"], p["lon"], origin.alt, origin)[:2] for p in cfg["geofence"]["polygon"]]
    guardian = GeofenceGuardian(
        poly_xy,
        min_alt_m=cfg["geofence"]["min_alt_m"],
        max_alt_m=cfg["geofence"]["max_alt_m"],
    )
    hss_raw = srv.get_hss_zones()
    hss_circles = []
    for z in hss_raw:
        hx, hy, _ = wgs84_to_enu(z["hssEnlem"], z["hssBoylam"], origin.alt, origin)
        hss_circles.append(HssCircle(zone_id=int(z["id"]), cx=hx, cy=hy, radius_m=float(z["hssYaricap"])))

    client = ArduPlaneClient("tcp:127.0.0.1:5763")
    st0 = None
    for _ in range(25):
        try:
            st0 = client.connect(timeout_s=10.0)
            break
        except Exception:
            time.sleep(1.5)
    if st0 is None:
        st0 = client.connect(timeout_s=25.0)
    print(f"[verify_phase2] Connected SITL: alt={st0.alt_agl:.1f}m mode={st0.mode}", flush=True)

    failsafe_cfg = client.configure_failsafe()
    assert failsafe_cfg["FS_SHORT_ACTN"] == 1.0 and failsafe_cfg["FS_LONG_ACTN"] == 1.0

    # 2A. Autonomous Takeoff
    print("[verify_phase2] Starting Test 2A: Autonomous Takeoff...", flush=True)
    tk_state = execute_autonomous_takeoff(client, origin, target_alt_m=85.0, timeout_s=110.0)
    print(f"[verify_phase2] Airborne! alt={tk_state.alt_agl:.1f}m airspeed={tk_state.airspeed:.1f}m/s", flush=True)

    cam_info = capture_airborne_frame("/workspace/sim/artifacts/phase2_airborne_cam.jpg")

    # 2B. Live 3D Dubins HSS Avoidance Flight
    # Stage East of HSS Zone 1 (-160, 140, r=60) -> (60, 150) using accept_radius > WP_LOITER_RAD
    print("[verify_phase2] Starting Test 2B: Staging East of HSS Zone 1 then crossing around it...", flush=True)
    min_clr = float("inf")
    min_clr = min(
        min_clr,
        fly_guided_waypoint(client, origin, 60.0, 150.0, 95.0, hss_circles, guardian, accept_radius_m=95.0, timeout_s=120.0),
    )

    cur_st = client.get_state()
    cur_e, cur_n, _ = wgs84_to_enu(cur_st.lat, cur_st.lon, cur_st.alt_agl, origin)
    goal_xy = (-320.0, 140.0)  # Directly behind HSS Zone 1 (-160, 140, r=60)
    detour = plan_hss_free_path(
        (cur_e, cur_n),
        heading_deg_to_enu_yaw_rad(cur_st.heading_deg),
        goal_xy,
        hss_circles=hss_circles,
        polygon_xy=poly_xy,
        turn_radius_m=55.0,
        safety_margin_m=30.0,
        step_m=90.0,
    )
    print(f"[verify_phase2] Planned {len(detour.waypoints_xy)} HSS-free Dubins waypoints; flying AUTO detour...", flush=True)
    detour_wps = [
        MissionWaypoint(0, mavutil.mavlink.MAV_CMD_NAV_WAYPOINT, cur_st.lat, cur_st.lon, 95.0)
    ]
    for seq_idx, (wx, wy) in enumerate(detour.waypoints_xy[1:], start=1):
        wlat, wlon, _ = enu_to_wgs84(wx, wy, 95.0, origin)
        is_last = seq_idx == len(detour.waypoints_xy) - 1
        cmd = mavutil.mavlink.MAV_CMD_NAV_LOITER_UNLIM if is_last else mavutil.mavlink.MAV_CMD_NAV_WAYPOINT
        p2 = 0.0 if is_last else 45.0
        p3 = 75.0 if is_last else 0.0
        detour_wps.append(MissionWaypoint(seq_idx, cmd, wlat, wlon, 95.0, param2=p2, param3=p3))

    client.upload_mission(detour_wps)
    client.set_current_mission_seq(1)
    assert client.set_mode("AUTO"), "Failed to switch to AUTO for HSS detour"

    detour_deadline = time.monotonic() + 140.0
    arrived = False
    while time.monotonic() < detour_deadline:
        st = client.get_state()
        ce, cn, _ = wgs84_to_enu(st.lat, st.lon, st.alt_agl, origin)
        for z in hss_circles:
            min_clr = min(min_clr, math.hypot(ce - z.cx, cn - z.cy) - z.radius_m)
        if math.hypot(ce - goal_xy[0], cn - goal_xy[1]) <= 95.0:
            arrived = True
            break
        time.sleep(0.5)
    assert arrived, "Did not reach goal (-320, 140) behind HSS Zone 1 in time"

    # Briefly verify RTL mode switch
    assert client.set_mode("RTL"), "Failed to switch to RTL mode"
    time.sleep(2.0)

    board = srv.get_scoreboard()
    team1 = [t for t in board["teams"] if t["takim_numarasi"] == 1][0]
    assert team1["hss_seconds"] == 0.0, f"HSS violated! hss_seconds={team1['hss_seconds']}"
    assert team1["geofence_penalized"] is False, "Geofence penalized!"
    assert min_clr > 0.0, f"Entered HSS boundary! min_clearance={min_clr:.1f}m"

    # 2C. Autonomous Runway Landing
    print("[verify_phase2] Starting Test 2C: Autonomous 3-Leg Runway Landing...", flush=True)
    land_state = execute_autonomous_landing(client, origin, approach_alt_m=55.0, timeout_s=220.0)
    print(f"[verify_phase2] Landed! alt={land_state.alt_agl:.1f}m gspd={land_state.groundspeed:.1f}m/s", flush=True)

    client.close()
    srv.close()

    summary = {
        "failsafe": failsafe_cfg,
        "takeoff": {"alt_agl": round(tk_state.alt_agl, 2), "airspeed": round(tk_state.airspeed, 2)},
        "airborne_camera": cam_info,
        "hss_avoidance": {
            "detour_waypoints": len(detour.waypoints_xy),
            "min_hss_clearance_m": round(min_clr, 2),
            "server_hss_seconds": team1["hss_seconds"],
            "geofence_penalized": team1["geofence_penalized"],
        },
        "landing": {
            "alt_agl": round(land_state.alt_agl, 2),
            "groundspeed": round(land_state.groundspeed, 2),
            "armed": land_state.armed,
        },
    }
    print(json.dumps(summary, indent=2))
    print("PHASE2_VERIFICATION_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
