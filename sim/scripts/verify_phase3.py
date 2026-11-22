"""Live 3-plane 3D Gazebo Harmonic Phase 3 verification:
Rival fleet takeoff & HSS-free patrols -> ownship takeoff ->
Stage A: 3D APN interception of Target 1 + nose-cam snapshot ->
Stage B: Consecutive lock-on blacklist & dynamic switch to Target 2 ->
Stage C: Tail-threat evasion break-turn ->
Stage D: Judge scoreboard 0 HSS / 0 geofence violations + RTL.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, "/workspace")

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

from sim.scripts.rival_autopilot import RivalFleetController, load_arena_geometry
from src.autonomy.behavior_tree import AutonomyBlackboard, MissionAutonomyTree
from src.common.geo import Origin, enu_to_wgs84, wrap_heading_deg, wgs84_to_enu
from src.common.server_client import CompetitionServerClient
from src.flight_core.dubins_avoidance import HssCircle
from src.flight_core.mavlink_client import ArduPlaneClient, PlaneState
from src.flight_core.takeoff_landing import execute_autonomous_takeoff
from src.guidance.target_selector import RivalTrack, parse_rival_tracks, propagate_tracks


def _wrap_deg_diff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def capture_airborne_frame(out_jpg: str, timeout_s: float = 15.0) -> dict:
    """Capture a single nose-camera RGB frame via ROS 2 and save as JPEG."""
    rclpy.init()
    info: dict = {}

    class Snap(Node):
        def __init__(self) -> None:
            super().__init__("phase3_pursuit_snap")
            self.sub = self.create_subscription(Image, "/uav_0/camera/image_raw", self._cb, 1)

        def _cb(self, msg: Image) -> None:
            if info:
                return
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))
            bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
            Path(out_jpg).parent.mkdir(parents=True, exist_ok=True)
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
        raise RuntimeError("Failed to capture Phase 3 nose camera frame")
    return info


def wait_for_server_tracks(
    server: CompetitionServerClient,
    own_state_fn,
    origin: Origin,
    min_rivals: int = 2,
    timeout_s: float = 20.0,
) -> List[RivalTrack]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = own_state_fn()
        resp = server.send_telemetry(
            lat=st.lat,
            lon=st.lon,
            alt_agl=st.alt_agl,
            pitch_deg=st.pitch_deg,
            heading_deg=st.heading_deg,
            roll_deg=st.roll_deg,
            speed_mps=st.groundspeed or st.airspeed,
            battery_pct=st.battery_pct,
            autonomous=1,
        )
        tracks = parse_rival_tracks(resp.get("konumBilgileri", []), own_team_id=1, origin=origin, min_alt_agl_m=25.0)
        if len(tracks) >= min_rivals:
            return tracks
        time.sleep(0.9)
    raise TimeoutError(f"Expected {min_rivals} airborne rival tracks from mock server within {timeout_s}s")


def _track_distance(own_enu: tuple[float, float, float], tr: RivalTrack) -> float:
    return math.sqrt(
        (tr.east_m - own_enu[0]) ** 2
        + (tr.north_m - own_enu[1]) ** 2
        + (tr.alt_agl - own_enu[2]) ** 2
    )


def _min_hss_clearance(enu_xy: tuple[float, float], hss_circles: List[HssCircle]) -> float:
    return min(math.hypot(enu_xy[0] - h.cx, enu_xy[1] - h.cy) - h.radius_m for h in hss_circles)


def _state_to_enu_agl(st: PlaneState, origin: Origin) -> tuple[float, float, float]:
    oe, on, _ = wgs84_to_enu(st.lat, st.lon, st.alt_agl, origin)
    return (oe, on, float(st.alt_agl))


def _synthetic_tail_threat(
    own_state: PlaneState,
    own_enu: tuple[float, float, float],
    origin: Origin,
    dist_m: float = 75.0,
) -> RivalTrack:
    hr = math.radians(own_state.heading_deg)
    te = own_enu[0] - dist_m * math.sin(hr)
    tn = own_enu[1] - dist_m * math.cos(hr)
    tu = own_enu[2]
    lat, lon, _ = enu_to_wgs84(te, tn, tu, origin)
    spd = 23.0
    return RivalTrack(
        team_id=99,
        lat=lat,
        lon=lon,
        alt_agl=tu,
        east_m=te,
        north_m=tn,
        heading_deg=own_state.heading_deg,
        speed_mps=spd,
        vx_e=spd * math.sin(hr),
        vy_n=spd * math.cos(hr),
        vz_u=0.0,
        time_lag_s=0.0,
        timestamp=time.monotonic(),
    )


def main() -> None:
    arena_cfg = Path("/workspace/mock_server/arena_config.json")
    origin, polygon_xy, hss_circles = load_arena_geometry(arena_cfg)

    server = CompetitionServerClient(base_url="http://mock-server:8000", kadi="takim1", sifre="sifre1", team_id=1)
    server.admin_reset()
    server.login()

    fleet = RivalFleetController(config_path=arena_cfg)
    own = ArduPlaneClient("tcp:127.0.0.1:5763")
    cam_out = "/workspace/sim/artifacts/phase3_pursuit_cam.jpg"
    cam_info: Optional[dict] = None
    min_hss_clearance = float("inf")
    last_cmd_aspd = -1.0

    def step_guidance(
        tree: MissionAutonomyTree,
        bb: AutonomyBlackboard,
        cached_tracks: List[RivalTrack],
        last_srv_poll: float,
        extra_rivals: Optional[List[RivalTrack]] = None,
    ):
        nonlocal min_hss_clearance, last_cmd_aspd
        now = time.monotonic()
        if now - last_srv_poll >= 0.95:
            st_poll = own.get_state()
            resp = server.send_telemetry(
                lat=st_poll.lat,
                lon=st_poll.lon,
                alt_agl=st_poll.alt_agl,
                pitch_deg=st_poll.pitch_deg,
                heading_deg=st_poll.heading_deg,
                roll_deg=st_poll.roll_deg,
                speed_mps=st_poll.groundspeed or st_poll.airspeed,
                battery_pct=st_poll.battery_pct,
                autonomous=1,
            )
            cached_tracks = parse_rival_tracks(
                resp.get("konumBilgileri", []), own_team_id=1, origin=origin, now=now, min_alt_agl_m=20.0
            )
            last_srv_poll = now

        st = own.get_state()
        oe, on, oz = _state_to_enu_agl(st, origin)
        min_hss_clearance = min(min_hss_clearance, _min_hss_clearance((oe, on), hss_circles))

        rivals_now = propagate_tracks(cached_tracks, now=now)
        if extra_rivals:
            rivals_now = rivals_now + list(extra_rivals)

        bb.own_state = st
        bb.own_enu = (oe, on, oz)
        bb.rivals = rivals_now
        bb.hss_circles = hss_circles
        bb.now_s = now

        res = tree.tick(bb)
        cmd = res.command
        if cmd.mode == "RTL":
            own.set_mode("RTL")
        else:
            own.goto_guided(cmd.carrot_lat, cmd.carrot_lon, cmd.carrot_alt_agl)
            if abs(cmd.desired_airspeed_mps - last_cmd_aspd) >= 0.9:
                own.set_airspeed(cmd.desired_airspeed_mps)
                last_cmd_aspd = cmd.desired_airspeed_mps
        return res, st, (oe, on, oz), rivals_now, cached_tracks, last_srv_poll

    try:
        # 1. Launch Rival 1 & Rival 2 onto HSS-free patrol orbits
        rival_states = fleet.launch_all(timeout_s=115.0, stagger_s=3.5)
        fleet.close()
        print(
            "[verify_phase3] Rivals airborne:",
            {tid: (round(s.alt_agl, 1), round(s.airspeed, 1), s.mode) for tid, s in rival_states.items()},
            flush=True,
        )

        # 2. Launch Ownship and verify failsafe + climb
        own.connect(timeout_s=25.0)
        own.configure_failsafe()
        own.set_param("AIRSPEED_CRUISE", 21.0)
        own.set_param("TRIM_THROTTLE", 80.0)
        tk_state = execute_autonomous_takeoff(own, origin, target_alt_m=85.0, timeout_s=95.0)
        if not own.set_mode("GUIDED"):
            raise RuntimeError("Ownship failed to switch to GUIDED")
        print(
            f"[verify_phase3] Ownship airborne: alt={tk_state.alt_agl:.1f}m aspd={tk_state.airspeed:.1f}m/s",
            flush=True,
        )

        # 3. Wait for live 1 Hz mock-server rival telemetry
        cached_tracks = wait_for_server_tracks(server, own.get_state, origin, min_rivals=2, timeout_s=25.0)
        last_srv_poll = time.monotonic()

        tree = MissionAutonomyTree(
            origin=origin,
            polygon_xy=polygon_xy,
            min_alt_m=30.0,
            max_alt_m=250.0,
            cruise_alt_m=90.0,
            cruise_speed_mps=21.0,
        )
        st0 = own.get_state()
        enu0 = _state_to_enu_agl(st0, origin)
        bb = AutonomyBlackboard(own_state=st0, own_enu=enu0, rivals=cached_tracks, hss_circles=hss_circles)

        # ------------------------------------------------------------------
        # Stage A: Air-to-Air Interception of Target 1 (up to 85s)
        # ------------------------------------------------------------------
        target1_id: Optional[int] = None
        initial_dist_t1: Optional[float] = None
        min_dist_t1 = float("inf")
        deadline_a = time.monotonic() + 85.0
        last_log_a = time.monotonic()

        while time.monotonic() < deadline_a:
            res, st, own_enu, rivals_now, cached_tracks, last_srv_poll = step_guidance(
                tree, bb, cached_tracks, last_srv_poll
            )
            if target1_id is None and res.selected_target is not None:
                target1_id = res.selected_target.track.team_id
            d1_cur = float("nan")
            r1_spd = float("nan")
            if target1_id is not None:
                tr1 = next((tr for tr in rivals_now if tr.team_id == target1_id), None)
                if tr1 is not None:
                    d1 = _track_distance(own_enu, tr1)
                    d1_cur = d1
                    r1_spd = tr1.speed_mps
                    if initial_dist_t1 is None:
                        initial_dist_t1 = d1
                    min_dist_t1 = min(min_dist_t1, d1)
                    if d1 <= 125.0 and cam_info is None:
                        cam_info = capture_airborne_frame(cam_out, timeout_s=10.0)
                    if min_dist_t1 <= 85.0:
                        break
            if time.monotonic() - last_log_a >= 10.0:
                print(
                    f"[verify_phase3][A] branch={res.active_branch} target={target1_id} "
                    f"dist={d1_cur:.1f}m own_aspd={st.airspeed:.1f} rival_spd={r1_spd:.1f} "
                    f"hss_clr={min_hss_clearance:.1f}m",
                    flush=True,
                )
                last_log_a = time.monotonic()
            time.sleep(0.2)

        assert target1_id is not None and initial_dist_t1 is not None, "Stage A never acquired Target 1"
        closed_t1 = initial_dist_t1 - min_dist_t1
        assert (min_dist_t1 <= 95.0) or (closed_t1 >= 100.0 and min_dist_t1 <= 110.0), (
            f"Stage A failed intercept: target={target1_id}, init={initial_dist_t1:.1f}m, "
            f"min={min_dist_t1:.1f}m, closed={closed_t1:.1f}m"
        )
        print(
            f"[verify_phase3] Stage A PASS: target={target1_id} init={initial_dist_t1:.1f}m "
            f"min={min_dist_t1:.1f}m closed={closed_t1:.1f}m",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage B: Blacklist Target 1 & Switch to Target 2 (up to 60s)
        # ------------------------------------------------------------------
        bb.last_locked_team_id = target1_id
        bb.active_target_id = None
        target2_id: Optional[int] = None
        initial_dist_t2: Optional[float] = None
        min_dist_t2 = float("inf")
        deadline_b = time.monotonic() + 60.0
        last_log_b = time.monotonic()

        while time.monotonic() < deadline_b:
            res, st, own_enu, rivals_now, cached_tracks, last_srv_poll = step_guidance(
                tree, bb, cached_tracks, last_srv_poll
            )
            if res.active_branch == "AirToAirPursuit" and res.selected_target is not None:
                sel_id = res.selected_target.track.team_id
                assert sel_id != target1_id, f"TargetSelector illegally repeated blacklisted team {target1_id}"
                if target2_id is None:
                    target2_id = sel_id
            d2_cur = float("nan")
            r2_spd = float("nan")
            if target2_id is not None:
                tr2 = next((tr for tr in rivals_now if tr.team_id == target2_id), None)
                if tr2 is not None:
                    d2 = _track_distance(own_enu, tr2)
                    d2_cur = d2
                    r2_spd = tr2.speed_mps
                    if initial_dist_t2 is None:
                        initial_dist_t2 = d2
                    min_dist_t2 = min(min_dist_t2, d2)
                    if initial_dist_t2 - min_dist_t2 >= 55.0 and min_dist_t2 <= 140.0:
                        break
            if time.monotonic() - last_log_b >= 10.0:
                print(
                    f"[verify_phase3][B] branch={res.active_branch} target={target2_id} "
                    f"dist={d2_cur:.1f}m own_aspd={st.airspeed:.1f} rival_spd={r2_spd:.1f} "
                    f"hss_clr={min_hss_clearance:.1f}m",
                    flush=True,
                )
                last_log_b = time.monotonic()
            time.sleep(0.2)

        assert target2_id is not None and target2_id != target1_id, "Stage B did not switch to a different target"
        assert initial_dist_t2 is not None
        closed_t2 = initial_dist_t2 - min_dist_t2
        assert closed_t2 >= 40.0 or min_dist_t2 <= 95.0, (
            f"Stage B failed to close on target {target2_id}: init={initial_dist_t2:.1f}m, "
            f"min={min_dist_t2:.1f}m, closed={closed_t2:.1f}m"
        )
        print(
            f"[verify_phase3] Stage B PASS: switched {target1_id} -> {target2_id}, "
            f"init={initial_dist_t2:.1f}m min={min_dist_t2:.1f}m closed={closed_t2:.1f}m",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage C: Live Tail-Threat Evasion Break-Turn (6.5s)
        # ------------------------------------------------------------------
        tree.threat_detector.reset()
        st_ev0 = own.get_state()
        entry_hdg = st_ev0.heading_deg
        max_abs_roll = abs(st_ev0.roll_deg)
        max_hdg_change = 0.0
        saw_evasion_branch = False
        deadline_c = time.monotonic() + 6.5

        while time.monotonic() < deadline_c:
            st_cur = own.get_state()
            enu_cur = _state_to_enu_agl(st_cur, origin)
            synth = _synthetic_tail_threat(st_cur, enu_cur, origin, dist_m=72.0)
            res, st, own_enu, _, cached_tracks, last_srv_poll = step_guidance(
                tree, bb, cached_tracks, last_srv_poll, extra_rivals=[synth]
            )
            if res.active_branch == "TailEvasion":
                saw_evasion_branch = True
            max_abs_roll = max(max_abs_roll, abs(st.roll_deg))
            max_hdg_change = max(max_hdg_change, abs(_wrap_deg_diff(st.heading_deg, entry_hdg)))
            time.sleep(0.2)

        assert saw_evasion_branch, "Stage C did not enter TailEvasion branch"
        assert max_abs_roll >= 20.0 or max_hdg_change >= 25.0, (
            f"Stage C insufficient break-turn: max_abs_roll={max_abs_roll:.1f}deg, "
            f"max_hdg_change={max_hdg_change:.1f}deg"
        )
        print(
            f"[verify_phase3] Stage C PASS: max_abs_roll={max_abs_roll:.1f}deg, "
            f"max_hdg_change={max_hdg_change:.1f}deg",
            flush=True,
        )

        # Capture pursuit camera snapshot if Stage A stayed between 125m..85m without triggering <=125m check
        if cam_info is None:
            cam_info = capture_airborne_frame(cam_out, timeout_s=10.0)

        # ------------------------------------------------------------------
        # Stage D: RTL & Judge Scoreboard Compliance Verification
        # ------------------------------------------------------------------
        if not own.set_mode("RTL"):
            raise RuntimeError("Stage D failed to enter RTL")
        time.sleep(2.0)

        sb = server.get_scoreboard()
        teams_sb: Dict[int, dict] = {int(t["takim_numarasi"]): t for t in sb.get("teams", [])}
        assert {1, 2, 3}.issubset(teams_sb.keys()), f"Missing teams in scoreboard: {list(teams_sb.keys())}"
        t1_sb = teams_sb[1]
        assert float(t1_sb.get("hss_seconds", 0.0)) == 0.0, f"HSS violation recorded: {t1_sb}"
        assert bool(t1_sb.get("geofence_penalized", False)) is False, f"Geofence penalty recorded: {t1_sb}"
        assert min_hss_clearance > 0.0, f"Local HSS clearance dropped to {min_hss_clearance:.2f}m"

        summary = {
            "takeoff": {"alt_agl": round(tk_state.alt_agl, 2), "airspeed": round(tk_state.airspeed, 2)},
            "rivals_airborne": {
                str(tid): {"alt_agl": round(s.alt_agl, 1), "airspeed": round(s.airspeed, 1)}
                for tid, s in rival_states.items()
            },
            "stage_a_interception": {
                "target_team_id": target1_id,
                "initial_dist_m": round(initial_dist_t1, 1),
                "min_dist_m": round(min_dist_t1, 1),
                "closed_m": round(closed_t1, 1),
            },
            "stage_b_target_switch": {
                "blacklisted_team_id": target1_id,
                "new_target_team_id": target2_id,
                "initial_dist_m": round(initial_dist_t2, 1),
                "min_dist_m": round(min_dist_t2, 1),
                "closed_m": round(closed_t2, 1),
            },
            "stage_c_evasion": {
                "tail_evasion_triggered": saw_evasion_branch,
                "max_abs_roll_deg": round(max_abs_roll, 1),
                "max_heading_change_deg": round(max_hdg_change, 1),
            },
            "stage_d_compliance": {
                "min_hss_clearance_m": round(min_hss_clearance, 2),
                "server_hss_seconds": t1_sb.get("hss_seconds"),
                "server_geofence_penalized": t1_sb.get("geofence_penalized"),
                "rtl_mode": own.get_state().mode,
            },
            "nose_camera": cam_info,
        }
        print(json.dumps(summary, indent=2), flush=True)
        print("PHASE3_VERIFICATION_PASS", flush=True)
    finally:
        fleet.close()
        own.close()
        server.close()


if __name__ == "__main__":
    main()
