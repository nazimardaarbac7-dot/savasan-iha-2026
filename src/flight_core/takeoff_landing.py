"""Fixed-wing autonomous runway takeoff, HSS-safe patrol, and 3-leg landing procedures."""

from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence, Tuple

from pymavlink import mavutil

from src.common.geo import Origin, enu_to_wgs84, heading_deg_to_enu_yaw_rad, wgs84_to_enu
from src.flight_core.dubins_avoidance import HssCircle, plan_hss_free_path
from src.flight_core.mavlink_client import ArduPlaneClient, MissionWaypoint, PlaneState


def _enu_wp(
    seq: int,
    command: int,
    east_m: float,
    north_m: float,
    alt_m: float,
    origin: Origin,
    param1: float = 0.0,
    param2: float = 0.0,
    param3: float = 0.0,
    param4: float = 0.0,
) -> MissionWaypoint:
    lat, lon, _ = enu_to_wgs84(east_m, north_m, alt_m, origin)
    return MissionWaypoint(
        seq=seq,
        command=command,
        lat=lat,
        lon=lon,
        alt_m=alt_m,
        param1=param1,
        param2=param2,
        param3=param3,
        param4=param4,
    )


def build_takeoff_mission(
    origin: Origin,
    runway_heading_deg: float = 0.0,
    target_alt_m: float = 80.0,
    pitch_deg: float = 15.0,
    climb_dist_m: float = 350.0,
) -> List[MissionWaypoint]:
    """Build ArduPlane AUTO takeoff + initial climb + safe loiter mission."""
    hdg_rad = math.radians(runway_heading_deg)
    east = climb_dist_m * math.sin(hdg_rad)
    north = climb_dist_m * math.cos(hdg_rad)
    return [
        _enu_wp(0, mavutil.mavlink.MAV_CMD_NAV_WAYPOINT, 0.0, 0.0, 0.0, origin),
        _enu_wp(
            1,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            east,
            north,
            target_alt_m,
            origin,
            param1=pitch_deg,
        ),
        _enu_wp(
            2,
            mavutil.mavlink.MAV_CMD_NAV_LOITER_UNLIM,
            east,
            north,
            target_alt_m,
            origin,
            param3=90.0,
        ),
    ]


def build_patrol_mission(
    origin: Origin,
    start_enu: Tuple[float, float],
    start_heading_deg: float,
    patrol_waypoints_enu: Sequence[Tuple[float, float]],
    hss_circles: Sequence[HssCircle],
    polygon_xy: Sequence[Tuple[float, float]],
    cruise_alt_m: float = 95.0,
) -> List[MissionWaypoint]:
    """Build an HSS-free Dubins patrol mission looping across patrol_waypoints_enu."""
    if not patrol_waypoints_enu:
        raise ValueError("patrol_waypoints_enu cannot be empty")
    items: List[MissionWaypoint] = [
        _enu_wp(0, mavutil.mavlink.MAV_CMD_NAV_WAYPOINT, start_enu[0], start_enu[1], cruise_alt_m, origin)
    ]
    cur_xy = start_enu
    cur_yaw = heading_deg_to_enu_yaw_rad(start_heading_deg)
    seq = 1
    for goal_xy in patrol_waypoints_enu:
        path = plan_hss_free_path(
            cur_xy,
            cur_yaw,
            goal_xy,
            hss_circles=hss_circles,
            polygon_xy=polygon_xy,
            turn_radius_m=55.0,
            safety_margin_m=30.0,
            step_m=45.0,
        )
        for wx, wy in path.waypoints_xy[1:]:
            items.append(
                _enu_wp(seq, mavutil.mavlink.MAV_CMD_NAV_WAYPOINT, wx, wy, cruise_alt_m, origin, param2=25.0)
            )
            seq += 1
        cur_yaw = math.atan2(goal_xy[1] - cur_xy[1], goal_xy[0] - cur_xy[0])
        cur_xy = goal_xy

    # Loop back to first mission waypoint cleanly
    items.append(
        MissionWaypoint(
            seq=seq,
            command=mavutil.mavlink.MAV_CMD_DO_JUMP,
            lat=0.0,
            lon=0.0,
            alt_m=0.0,
            param1=1.0,
            param2=-1.0,
            frame=mavutil.mavlink.MAV_FRAME_MISSION,
        )
    )
    return items


def build_landing_mission(
    origin: Origin,
    runway_center_x: float = 0.0,
    approach_alt_m: float = 55.0,
) -> List[MissionWaypoint]:
    """Build 3-leg fixed-wing runway landing mission aligned along North (+Y) runway."""
    return [
        _enu_wp(0, mavutil.mavlink.MAV_CMD_NAV_WAYPOINT, runway_center_x, 0.0, 0.0, origin),
        _enu_wp(
            1,
            mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
            runway_center_x + 170.0,
            -340.0,
            approach_alt_m,
            origin,
            param2=35.0,
        ),
        _enu_wp(
            2,
            mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
            runway_center_x,
            -440.0,
            38.0,
            origin,
            param2=30.0,
        ),
        MissionWaypoint(
            seq=3,
            command=mavutil.mavlink.MAV_CMD_DO_LAND_START,
            lat=0.0,
            lon=0.0,
            alt_m=0.0,
            frame=mavutil.mavlink.MAV_FRAME_MISSION,
        ),
        _enu_wp(
            4,
            mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
            runway_center_x,
            -260.0,
            22.0,
            origin,
            param2=20.0,
        ),
        _enu_wp(
            5,
            mavutil.mavlink.MAV_CMD_NAV_LAND,
            runway_center_x,
            90.0,
            0.0,
            origin,
        ),
    ]


def execute_autonomous_takeoff(
    client: ArduPlaneClient,
    origin: Origin,
    target_alt_m: float = 80.0,
    runway_heading_deg: float = 0.0,
    timeout_s: float = 90.0,
) -> PlaneState:
    """Upload takeoff mission, arm, enter AUTO, and climb until target altitude is reached."""
    mission = build_takeoff_mission(origin, runway_heading_deg=runway_heading_deg, target_alt_m=target_alt_m)
    client.upload_mission(mission)
    client.set_current_mission_seq(1)
    if not client.set_mode("AUTO"):
        raise RuntimeError(f"Failed to switch to AUTO mode: {client.recent_status_texts()[-5:]}")
    if not client.arm(force=True):
        raise RuntimeError(f"Failed to arm ArduPlane: {client.recent_status_texts()[-5:]}")

    deadline = time.monotonic() + timeout_s
    min_required_alt = target_alt_m * 0.80
    while time.monotonic() < deadline:
        st = client.get_state()
        if st.alt_agl >= min_required_alt and st.airspeed >= 11.0:
            return st
        time.sleep(0.5)

    last = client.get_state()
    raise TimeoutError(
        f"Takeoff did not reach {min_required_alt:.1f}m within {timeout_s}s "
        f"(last alt={last.alt_agl:.1f}m, aspd={last.airspeed:.1f}m/s, mode={last.mode})"
    )


def execute_autonomous_landing(
    client: ArduPlaneClient,
    origin: Origin,
    approach_alt_m: float = 55.0,
    timeout_s: float = 180.0,
) -> PlaneState:
    """Upload 3-leg landing mission, fly approach & flare, and wait for touchdown."""
    st = client.get_state()
    east, north, _ = wgs84_to_enu(st.lat, st.lon, st.alt_agl, origin)
    mission = build_landing_mission(origin, runway_center_x=0.0, approach_alt_m=approach_alt_m)

    # Start at leg 1 (downwind entry) or leg 2 (base-to-final) depending on position
    start_seq = 2 if east < 60.0 and north < -150.0 else 1
    client.upload_mission(mission)
    client.set_current_mission_seq(start_seq)
    if not client.set_mode("AUTO"):
        raise RuntimeError("Failed to enter AUTO mode for landing")

    deadline = time.monotonic() + timeout_s
    low_speed_since: Optional[float] = None
    while time.monotonic() < deadline:
        st = client.get_state()
        if st.alt_agl <= 2.5 and st.groundspeed <= 5.5 and st.mission_seq >= 4:
            if low_speed_since is None:
                low_speed_since = time.monotonic()
            elif time.monotonic() - low_speed_since >= 2.0:
                if st.armed:
                    client.disarm(force=True)
                return client.get_state()
        else:
            low_speed_since = None
        time.sleep(0.5)

    last = client.get_state()
    raise TimeoutError(
        f"Autonomous landing did not touch down within {timeout_s}s "
        f"(alt={last.alt_agl:.1f}m, gspd={last.groundspeed:.1f}m/s, seq={last.mission_seq})"
    )
