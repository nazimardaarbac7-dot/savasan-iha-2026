"""Fixed-wing autonomous runway takeoff, HSS-safe patrol, and 3-leg landing procedures."""

from __future__ import annotations

import math
import time
from typing import Callable, List, Optional, Sequence, Tuple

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
    loop_start_seq = 1
    for wp_idx, goal_xy in enumerate(patrol_waypoints_enu):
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
        if wp_idx == 0:
            # Subsequent laps jump directly to the first patrol box corner, NOT the initial takeoff transit!
            loop_start_seq = max(1, seq - 1)
        cur_yaw = math.atan2(goal_xy[1] - cur_xy[1], goal_xy[0] - cur_xy[0])
        cur_xy = goal_xy

    # Plan HSS-free closing leg from last patrol corner back to patrol_waypoints_enu[0]
    if len(patrol_waypoints_enu) > 1:
        closing = plan_hss_free_path(
            cur_xy,
            cur_yaw,
            patrol_waypoints_enu[0],
            hss_circles=hss_circles,
            polygon_xy=polygon_xy,
            turn_radius_m=55.0,
            safety_margin_m=30.0,
            step_m=45.0,
        )
        for wx, wy in closing.waypoints_xy[1:-1]:
            if math.hypot(wx - patrol_waypoints_enu[0][0], wy - patrol_waypoints_enu[0][1]) < 30.0:
                continue
            items.append(
                _enu_wp(seq, mavutil.mavlink.MAV_CMD_NAV_WAYPOINT, wx, wy, cruise_alt_m, origin, param2=25.0)
            )
            seq += 1

    # Loop cleanly back to the first patrol box waypoint (skipping initial transit leg)
    items.append(
        MissionWaypoint(
            seq=seq,
            command=mavutil.mavlink.MAV_CMD_DO_JUMP,
            lat=0.0,
            lon=0.0,
            alt_m=0.0,
            param1=float(loop_start_seq),
            param2=-1.0,
            frame=mavutil.mavlink.MAV_FRAME_MISSION,
        )
    )
    return items


def build_landing_mission(
    origin: Origin,
    runway_center_x: float = 0.0,
    approach_alt_m: float = 55.0,
    start_enu: Optional[Tuple[float, float]] = None,
    start_heading_deg: float = 0.0,
    hss_circles: Optional[Sequence[HssCircle]] = None,
    polygon_xy: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[MissionWaypoint]:
    """Build 3-leg fixed-wing runway landing mission aligned along North (+Y) runway.

    When ``start_enu`` and ``hss_circles`` are provided, prepends HSS-free Dubins
    transit waypoints from ``start_enu`` to the safe approach entry so the aircraft
    never cuts through an exclusion zone (e.g. HSS #2) on its way to downwind/base.
    """
    items: List[MissionWaypoint] = [
        _enu_wp(0, mavutil.mavlink.MAV_CMD_NAV_WAYPOINT, runway_center_x, 0.0, 0.0, origin)
    ]
    seq = 1

    downwind_xy = (runway_center_x + 170.0, -320.0)
    base_xy = (runway_center_x, -360.0)
    # When West of HSS #2 (x < 210, y < 200), route directly to HSS-clear base entry instead of
    # swinging East around HSS #2 toward downwind!
    skip_downwind = bool(start_enu is not None and start_enu[0] < 210.0 and start_enu[1] < 200.0)
    entry_xy = base_xy if skip_downwind else downwind_xy

    if start_enu is not None and hss_circles:
        transit = plan_hss_free_path(
            start_xy=start_enu,
            start_yaw_enu_rad=heading_deg_to_enu_yaw_rad(start_heading_deg),
            goal_xy=entry_xy,
            hss_circles=hss_circles,
            polygon_xy=polygon_xy,
            turn_radius_m=55.0,
            safety_margin_m=30.0,
            step_m=95.0,
        )
        last_added = start_enu
        for wx, wy in transit.waypoints_xy[1:-1]:
            if math.hypot(wx - entry_xy[0], wy - entry_xy[1]) < 55.0:
                continue
            if math.hypot(wx - last_added[0], wy - last_added[1]) < 55.0:
                continue
            items.append(
                _enu_wp(
                    seq,
                    mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
                    wx,
                    wy,
                    approach_alt_m,
                    origin,
                    param2=40.0,
                )
            )
            last_added = (wx, wy)
            seq += 1

    if not skip_downwind:
        items.append(
            _enu_wp(
                seq,
                mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
                downwind_xy[0],
                downwind_xy[1],
                approach_alt_m,
                origin,
                param2=35.0,
            )
        )
        seq += 1

    items.append(
        _enu_wp(
            seq,
            mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
            base_xy[0],
            base_xy[1],
            32.0,
            origin,
            param2=30.0,
        )
    )
    seq += 1

    items.append(
        MissionWaypoint(
            seq=seq,
            command=mavutil.mavlink.MAV_CMD_DO_LAND_START,
            lat=0.0,
            lon=0.0,
            alt_m=0.0,
            frame=mavutil.mavlink.MAV_FRAME_MISSION,
        )
    )
    seq += 1

    items.append(
        _enu_wp(
            seq,
            mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
            runway_center_x,
            -210.0,
            18.0,
            origin,
            param2=20.0,
        )
    )
    seq += 1

    items.append(
        _enu_wp(
            seq,
            mavutil.mavlink.MAV_CMD_NAV_LAND,
            runway_center_x,
            20.0,
            0.0,
            origin,
        )
    )
    return items


def execute_autonomous_takeoff(
    client: ArduPlaneClient,
    origin: Origin,
    target_alt_m: float = 80.0,
    runway_heading_deg: float = 0.0,
    timeout_s: float = 90.0,
    stop_fn: Optional[Callable[[], bool]] = None,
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
        if stop_fn is not None and stop_fn():
            return client.get_state()
        st = client.get_state()
        if st.alt_agl >= min_required_alt and st.airspeed >= 11.0:
            return st
        time.sleep(0.25)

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
    hss_circles: Optional[Sequence[HssCircle]] = None,
    polygon_xy: Optional[Sequence[Tuple[float, float]]] = None,
) -> PlaneState:
    """Upload 3-leg landing mission, fly approach & flare, and wait for touchdown."""
    st = client.get_state()
    east, north, _ = wgs84_to_enu(st.lat, st.lon, st.alt_agl, origin)
    mission = build_landing_mission(
        origin,
        runway_center_x=0.0,
        approach_alt_m=approach_alt_m,
        start_enu=(east, north),
        start_heading_deg=st.heading_deg,
        hss_circles=hss_circles,
        polygon_xy=polygon_xy,
    )

    client.upload_mission(mission)
    client.set_current_mission_seq(1)
    if not client.set_mode("AUTO"):
        raise RuntimeError("Failed to enter AUTO mode for landing")

    final_leg_seq = max(1, len(mission) - 2)
    deadline = time.monotonic() + timeout_s
    low_speed_since: Optional[float] = None
    while time.monotonic() < deadline:
        st = client.get_state()
        if st.alt_agl <= 2.5 and st.groundspeed <= 5.5 and st.mission_seq >= final_leg_seq:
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
