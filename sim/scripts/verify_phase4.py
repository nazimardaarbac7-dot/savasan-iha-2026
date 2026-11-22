"""Live 3D Gazebo Harmonic Phase 4 verification:
- Part 1: Pure pixel GazeboAirTargetDetector + BoT-SORT CMC + IBVS + 4.15s A_V/A_H Lock-On (+500 pts)
- Part 2: >=100m Kamikaze Dive + WeChatQRCode Perspective Decode + Pull-up (+300 pts)
- Part 3: Constant-FPS MP4 video compliance + Scoreboard (>=800 pts, 0 HSS, 0 Fence) + RTL.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, "/workspace")

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

from sim.scripts.rival_autopilot import RivalFleetController, RivalPlaneSpec, load_arena_geometry
from src.autonomy.behavior_tree import AutonomyBlackboard, MissionAutonomyTree
from src.common.geo import Origin, wgs84_to_enu
from src.common.server_client import CompetitionServerClient
from src.flight_core.dubins_avoidance import HssCircle
from src.flight_core.mavlink_client import ArduPlaneClient, PlaneState
from src.flight_core.takeoff_landing import execute_autonomous_takeoff
from src.guidance.apn_guidance import APNGuidance
from src.guidance.target_selector import RivalTrack, parse_rival_tracks, propagate_tracks
from src.vision.detector import HybridDetector
from src.vision.ibvs import IBVSController
from src.vision.kamikaze import KamikazeMissionController, QrDetection, QrKamikazeReader
from src.vision.lockon_engine import LockOnEngine, LockOnStatus
from src.vision.tracker import BoTSORTTracker, TrackedTarget
from src.vision.video_recorder import EvaluationVideoRecorder


def _state_to_enu_agl(st: PlaneState, origin: Origin) -> Tuple[float, float, float]:
    oe, on, _ = wgs84_to_enu(st.lat, st.lon, st.alt_agl, origin)
    return (oe, on, float(st.alt_agl))


def _min_hss_clearance(enu_xy: Tuple[float, float], hss_circles: List[HssCircle]) -> float:
    return min(math.hypot(enu_xy[0] - h.cx, enu_xy[1] - h.cy) - h.radius_m for h in hss_circles)


class NoseCameraStream:
    """Thread-safe background ROS 2 subscriber for /uav_0/camera/image_raw."""

    def __init__(self, topic: str = "/uav_0/camera/image_raw") -> None:
        self.topic = topic
        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._frame_seq: int = 0
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ros2-nose-cam")
        self._thread.start()

    def _run(self) -> None:
        rclpy.init()
        stream = self

        class CamNode(Node):
            def __init__(self) -> None:
                super().__init__("phase4_nose_cam_sub")
                self.sub = self.create_subscription(Image, stream.topic, self._cb, 5)

            def _cb(self, msg: Image) -> None:
                arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))
                bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
                with stream._lock:
                    stream._latest_bgr = bgr
                    stream._latest_ts = time.monotonic()
                    stream._frame_seq += 1

        node = CamNode()
        try:
            while not self._stop_evt.is_set():
                rclpy.spin_once(node, timeout_sec=0.05)
        finally:
            node.destroy_node()
            rclpy.shutdown()

    def get_latest(self) -> Tuple[int, float, Optional[np.ndarray]]:
        with self._lock:
            if self._latest_bgr is None:
                return 0, 0.0, None
            return self._frame_seq, self._latest_ts, self._latest_bgr.copy()

    def wait_for_frame(self, timeout_s: float = 15.0) -> np.ndarray:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            _, _, img = self.get_latest()
            if img is not None:
                return img
            time.sleep(0.1)
        raise TimeoutError("Timed out waiting for nose camera frame")

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)


def wait_for_server_tracks(
    server: CompetitionServerClient,
    own_state_fn,
    origin: Origin,
    min_rivals: int = 2,
    timeout_s: float = 25.0,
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
        time.sleep(0.8)
    raise TimeoutError(f"Expected {min_rivals} airborne rivals on mock server within {timeout_s}s")


def _select_primary_visual_track(
    tracks: List[TrackedTarget],
    preferred_id: Optional[int] = None,
    width: int = 640,
    height: int = 480,
) -> Optional[TrackedTarget]:
    if not tracks:
        return None
    if preferred_id is not None:
        match = next((t for t in tracks if t.track_id == preferred_id), None)
        if match is not None:
            return match
    # Prefer tracks inside A_V with largest area, tie-breaking by proximity to frame center
    return max(
        tracks,
        key=lambda t: (
            1.0 if (0.25 * width <= t.cx <= 0.75 * width and 0.10 * height <= t.cy <= 0.90 * height) else 0.0,
            t.w * t.h - 0.15 * math.hypot(t.cx - 0.5 * width, t.cy - 0.5 * height),
        ),
    )


def main() -> None:
    arena_cfg = Path("/workspace/mock_server/arena_config.json")
    with arena_cfg.open("r", encoding="utf-8") as fh:
        cfg_raw = json.load(fh)
    origin, polygon_xy, hss_circles = load_arena_geometry(arena_cfg)
    qr_enu_xy = (
        float(cfg_raw["qr_target"]["local_enu_xyz"][0]),
        float(cfg_raw["qr_target"]["local_enu_xyz"][1]),
    )

    server = CompetitionServerClient(base_url="http://mock-server:8000", kadi="takim1", sifre="sifre1", team_id=1)
    server.admin_reset()
    server.login()
    server.get_server_time()

    rival_specs = [
        RivalPlaneSpec(
            team_id=2,
            endpoint="tcp:127.0.0.1:5773",
            cruise_alt_m=85.0,
            cruise_airspeed_mps=11.5,
            runway_heading_deg=352.0,
            patrol_waypoints_enu=[(80.0, 260.0), (420.0, 260.0), (420.0, 20.0), (80.0, 20.0)],
            trim_throttle=43.0,
        ),
        RivalPlaneSpec(
            team_id=3,
            endpoint="tcp:127.0.0.1:5783",
            cruise_alt_m=95.0,
            cruise_airspeed_mps=11.5,
            runway_heading_deg=8.0,
            patrol_waypoints_enu=[(-140.0, -140.0), (-380.0, -140.0), (-380.0, -360.0), (-140.0, -360.0)],
            trim_throttle=43.0,
        ),
    ]
    fleet = RivalFleetController(specs=rival_specs, config_path=arena_cfg)
    own = ArduPlaneClient("tcp:127.0.0.1:5763")

    cam_stream = NoseCameraStream("/uav_0/camera/image_raw")
    artifacts = Path("/workspace/sim/artifacts")
    eval_mp4 = artifacts / "phase4_eval.mp4"
    lock_jpg = artifacts / "phase4_lockon_frame.jpg"
    qr_jpg = artifacts / "phase4_kamikaze_qr.jpg"
    qr_closest_jpg = artifacts / "phase4_kamikaze_closest.jpg"
    recorder = EvaluationVideoRecorder(eval_mp4, width=640, height=480, fps=20.0)

    detector = HybridDetector()
    tracker = BoTSORTTracker(min_hits=2)
    ibvs = IBVSController(base_speed_mps=11.0, max_speed_mps=20.5, min_speed_mps=10.2)
    lock_engine = LockOnEngine(required_duration_s=4.15, max_gap_s=0.200, min_size_ratio=0.05)
    qr_reader = QrKamikazeReader()
    kamikaze_ctrl = KamikazeMissionController(
        qr_enu_xy=qr_enu_xy,
        origin=origin,
        ip_enu_xy=(180.0, 240.0),
        pre_ip_enu_xy=(180.0, 410.0),
        exit_enu_xy=(-40.0, -240.0),
        min_dive_start_alt_m=106.0,
        approach_alt_m=114.0,
        dive_target_alt_m=4.0,
        pullup_alt_m=11.5,
    )

    min_hss_clearance = float("inf")
    last_cmd_aspd = -1.0
    last_cmd_trim = 88.0
    lock_event_ack = None
    kamikaze_ack = None
    kamikaze_result = None

    def apply_speed_cmd(desired_speed: float, alt_deficit_m: float = 0.0) -> None:
        nonlocal last_cmd_aspd, last_cmd_trim
        eff_speed = max(desired_speed, 15.0) if alt_deficit_m > 3.0 else desired_speed
        if abs(eff_speed - last_cmd_aspd) >= 0.7:
            own.set_airspeed(eff_speed)
            last_cmd_aspd = eff_speed
        trim = max(44.0, min(82.0, 44.0 + (eff_speed - 10.2) * (82.0 - 44.0) / (20.5 - 10.2)))
        if alt_deficit_m > 3.0:
            trim = max(trim, 82.0)
        if abs(trim - last_cmd_trim) >= 4.0:
            own.set_param("TRIM_THROTTLE", round(trim, 1))
            last_cmd_trim = trim

    try:
        cam_stream.start()
        cam_stream.wait_for_frame(timeout_s=15.0)

        # 1. Launch Rivals onto racetrack patrols
        rival_states = fleet.launch_all(timeout_s=120.0, stagger_s=3.5)
        fleet.close()
        print("[verify_phase4] Rivals airborne:", {k: round(v.alt_agl, 1) for k, v in rival_states.items()}, flush=True)

        # 2. Launch Ownship to 85m AGL with altitude-priority TECS (no ballooning)
        own.connect(timeout_s=25.0)
        own.configure_failsafe()
        own.set_param("ALT_SLOPE_MIN", 0.0)
        own.set_param("ALT_SLOPE_MAXHGT", 0.0)
        own.set_param("TECS_HDEM_TCONST", 1.0)
        own.set_param("TECS_SPDWEIGHT", 0.0)
        own.set_param("TECS_SINK_MAX", 10.0)
        own.set_param("AIRSPEED_CRUISE", 18.0)
        own.set_param("TRIM_THROTTLE", 80.0)
        last_cmd_trim = 80.0
        tk_state = execute_autonomous_takeoff(own, origin, target_alt_m=85.0, timeout_s=95.0)
        if not own.set_mode("GUIDED"):
            raise RuntimeError("Ownship failed to switch to GUIDED")
        print(f"[verify_phase4] Ownship airborne: alt={tk_state.alt_agl:.1f}m aspd={tk_state.airspeed:.1f}m/s", flush=True)

        cached_tracks = wait_for_server_tracks(server, own.get_state, origin, min_rivals=2, timeout_s=25.0)
        last_srv_poll = time.monotonic()

        apn = APNGuidance(trail_distance_m=22.0, pursuit_max_speed_mps=21.5, pursuit_min_speed_mps=10.5)
        tree = MissionAutonomyTree(
            origin=origin,
            polygon_xy=polygon_xy,
            min_alt_m=30.0,
            max_alt_m=250.0,
            cruise_alt_m=85.0,
            cruise_speed_mps=20.0,
            apn_guidance=apn,
        )
        st0 = own.get_state()
        bb = AutonomyBlackboard(
            own_state=st0,
            own_enu=_state_to_enu_agl(st0, origin),
            rivals=cached_tracks,
            hss_circles=hss_circles,
        )

        # ------------------------------------------------------------------
        # PART 1: Pure Vision BoT-SORT + IBVS + 4.15s A_V/A_H Lock-On (up to 120s)
        # ------------------------------------------------------------------
        print("[verify_phase4] Starting Part 1: Air-to-Air Visual Lock-On...", flush=True)
        deadline_p1 = time.monotonic() + 140.0
        last_guided_tx = 0.0
        last_log_p1 = time.monotonic()
        max_seen_size = 0.0
        best_lock_elapsed = 0.0

        while time.monotonic() < deadline_p1 and lock_event_ack is None:
            loop_t0 = time.monotonic()
            st = own.get_state()
            own_enu = _state_to_enu_agl(st, origin)
            min_hss_clearance = min(min_hss_clearance, _min_hss_clearance((own_enu[0], own_enu[1]), hss_circles))

            if loop_t0 - last_srv_poll >= 0.95:
                # Poll server telemetry and stream active lock status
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
                cached_tracks = parse_rival_tracks(resp.get("konumBilgileri", []), 1, origin, now=loop_t0, min_alt_agl_m=20.0)
                last_srv_poll = loop_t0

            rivals_now = propagate_tracks(cached_tracks, now=loop_t0)
            _, _, frame_bgr = cam_stream.get_latest()
            tracked: List[TrackedTarget] = []
            primary_trk: Optional[TrackedTarget] = None
            lock_st: Optional[LockOnStatus] = None
            bb.visual_lock_command = None

            if frame_bgr is not None:
                dets = detector.detect(frame_bgr)
                tracked = tracker.update(frame_bgr, dets)
                pref_id = lock_engine._active_track_id if lock_engine._start_mono is not None else None
                primary_trk = _select_primary_visual_track(tracked, preferred_id=pref_id, width=640, height=480)
                if primary_trk is not None:
                    sz = max(primary_trk.w / 640.0, primary_trk.h / 480.0)
                    max_seen_size = max(max_seen_size, sz)
                    # Closest predicted rival track for target_team_id metadata + speed reference
                    assoc_rival = min(
                        rivals_now,
                        key=lambda r: math.hypot(r.east_m - own_enu[0], r.north_m - own_enu[1]),
                        default=None,
                    )
                    assoc_tid = assoc_rival.team_id if assoc_rival else 2
                    assoc_spd = assoc_rival.speed_mps if assoc_rival else 11.5
                    bb.visual_lock_command = ibvs.compute_command(
                        target=primary_trk,
                        frame_shape=frame_bgr.shape[:2],
                        own_state=st,
                        own_enu=own_enu,
                        hss_circles=hss_circles,
                        safety_filter=tree.safety_filter,
                        rival_speed_mps=assoc_spd,
                        dt_s=0.05,
                    )
                    lock_st = lock_engine.update(
                        target=primary_trk,
                        frame_shape=frame_bgr.shape[:2],
                        now_mono=loop_t0,
                        server_time_fn=server.estimated_server_time_dict,
                        target_team_id=assoc_tid,
                    )
                else:
                    lock_st = lock_engine.update(
                        target=None,
                        frame_shape=frame_bgr.shape[:2],
                        now_mono=loop_t0,
                        server_time_fn=server.estimated_server_time_dict,
                    )
                best_lock_elapsed = max(best_lock_elapsed, lock_st.elapsed_s)

            bb.own_state = st
            bb.own_enu = own_enu
            bb.rivals = rivals_now
            bb.hss_circles = hss_circles
            bb.last_locked_team_id = lock_engine.last_locked_team_id
            bb.now_s = loop_t0
            res = tree.tick(bb)

            if frame_bgr is not None:
                annotated = recorder.write_frame(
                    frame_bgr=frame_bgr,
                    server_time_dict=server.estimated_server_time_dict(),
                    own_state=st,
                    bt_branch=res.active_branch,
                    tracks=tracked,
                    lock_status=lock_st,
                )
                if lock_st is not None and lock_st.completed_event is not None:
                    evt = lock_st.completed_event
                    cv2.imwrite(str(lock_jpg), annotated)
                    lock_event_ack = server.send_lockon(
                        evt.start_time, evt.end_time, autonomous=1, target_team_id=evt.target_team_id
                    )
                    assert lock_event_ack.get("accepted") is True, f"Server rejected lock-on: {lock_event_ack}"
                    print(
                        f"[verify_phase4] Part 1 PASS: Lock-On accepted (+500 pts)! team={evt.target_team_id} "
                        f"dur={evt.duration_s:.2f}s bbox={evt.bbox_xyxy}",
                        flush=True,
                    )
                    break

            guided_period = 0.20 if res.active_branch == "VisualLockOnIBVS" else 0.35
            if loop_t0 - last_guided_tx >= guided_period:
                cmd = res.command
                own.goto_guided(cmd.carrot_lat, cmd.carrot_lon, cmd.carrot_alt_agl)
                tgt_alt_def = (res.selected_target.track.alt_agl - own_enu[2]) if res.selected_target else (cmd.desired_alt_agl - own_enu[2])
                apply_speed_cmd(cmd.desired_airspeed_mps, alt_deficit_m=max(0.0, tgt_alt_def))
                last_guided_tx = loop_t0

            if loop_t0 - last_log_p1 >= 6.0:
                sel_tid = res.selected_target.track.team_id if res.selected_target else None
                sel_d = res.selected_target.distance_m if res.selected_target else 999.0
                tgt_alt = res.selected_target.track.alt_agl if res.selected_target else 0.0
                cur_sz = max(primary_trk.w / 640.0, primary_trk.h / 480.0) if primary_trk else 0.0
                lock_now = lock_st.elapsed_s if lock_st else 0.0
                print(
                    f"[verify_phase4][P1] branch={res.active_branch} tgt={sel_tid} dist={sel_d:.1f}m "
                    f"alt={own_enu[2]:.1f}/{tgt_alt:.1f}m aspd={st.airspeed:.1f} trks={len(tracked)} "
                    f"cur_sz={cur_sz:.3f} max_sz={max_seen_size:.3f} lock={lock_now:.2f}s (best={best_lock_elapsed:.2f}s)",
                    flush=True,
                )
                last_log_p1 = loop_t0

            dt_sleep = 0.05 - (time.monotonic() - loop_t0)
            if dt_sleep > 0:
                time.sleep(dt_sleep)

        assert lock_event_ack is not None, (
            f"Part 1 failed to complete 4.15s visual lock-on within 120s "
            f"(max_seen_size={max_seen_size:.3f}, best_lock_elapsed={best_lock_elapsed:.2f}s)"
        )

        # ------------------------------------------------------------------
        # PART 2: >=100m Kamikaze Dive + WeChatQRCode Decode + Pull-up (+300 pts)
        # ------------------------------------------------------------------
        print("[verify_phase4] Starting Part 2: >=100m Kamikaze QR Dive...", flush=True)
        bb.visual_lock_command = None
        kamikaze_ctrl.start()
        prev_kami_phase = kamikaze_ctrl.phase
        deadline_p2 = time.monotonic() + 175.0
        last_log_p2 = time.monotonic()
        best_qr_dist = float("inf")
        dive_params_applied = False

        while time.monotonic() < deadline_p2 and not (kamikaze_ack is not None and kamikaze_ctrl.phase == "COMPLETED"):
            loop_t0 = time.monotonic()
            st = own.get_state()
            own_enu = _state_to_enu_agl(st, origin)
            min_hss_clearance = min(min_hss_clearance, _min_hss_clearance((own_enu[0], own_enu[1]), hss_circles))

            if loop_t0 - last_srv_poll >= 0.95:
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
                cached_tracks = parse_rival_tracks(resp.get("konumBilgileri", []), 1, origin, now=loop_t0, min_alt_agl_m=20.0)
                last_srv_poll = loop_t0

            _, _, frame_bgr = cam_stream.get_latest()
            qr_det: Optional[QrDetection] = None
            dist_qr = math.hypot(qr_enu_xy[0] - own_enu[0], qr_enu_xy[1] - own_enu[1])

            if frame_bgr is not None and kamikaze_ctrl.phase in ("DIVE", "PULL_UP") and dist_qr <= 75.0 and kamikaze_ack is None:
                qr_det = qr_reader.detect_and_decode(frame_bgr)
                if dist_qr < best_qr_dist:
                    best_qr_dist = dist_qr
                    cv2.imwrite(str(qr_closest_jpg), frame_bgr)

            phase_now, cmd_k, res_k = kamikaze_ctrl.step(
                own_state=st,
                own_enu=own_enu,
                hss_circles=hss_circles,
                safety_filter=tree.safety_filter,
                qr_det=qr_det,
                server_time_fn=server.estimated_server_time_dict,
            )

            if phase_now != prev_kami_phase:
                print(
                    f"[verify_phase4][P2] transition {prev_kami_phase} -> {phase_now} "
                    f"(alt={own_enu[2]:.1f}m, dist_qr={dist_qr:.1f}m)",
                    flush=True,
                )
                if phase_now == "DIVE" and not dive_params_applied:
                    own.goto_guided(cmd_k.carrot_lat, cmd_k.carrot_lon, cmd_k.carrot_alt_agl)
                    last_guided_tx = loop_t0
                    own.set_param("TECS_SINK_MAX", 15.0)
                    own.set_param("PTCH_LIM_MIN_DEG", -39.0)
                    own.set_param("TRIM_THROTTLE", 38.0)
                    last_cmd_trim = 38.0
                    dive_params_applied = True
                elif phase_now == "PULL_UP" and dive_params_applied:
                    own.goto_guided(cmd_k.carrot_lat, cmd_k.carrot_lon, cmd_k.carrot_alt_agl)
                    last_guided_tx = loop_t0
                    own.set_param("PTCH_LIM_MIN_DEG", -25.0)
                    own.set_param("TECS_SINK_MAX", 10.0)
                    own.set_param("TRIM_THROTTLE", 90.0)
                    own.set_airspeed(22.0)
                    last_cmd_trim = 90.0
                    last_cmd_aspd = 22.0
                    dive_params_applied = False
                prev_kami_phase = phase_now

            # Follow uninterrupted -36 deg dive glidepath throughout DIVE phase, then use BehaviorTree + apply_speed_cmd on PULL_UP
            if phase_now == "DIVE":
                cmd = cmd_k
                active_branch = "KamikazeDive"
            else:
                bb.own_state = st
                bb.own_enu = own_enu
                bb.rivals = []  # Focus Kamikaze run once Part 1 interception is proven
                bb.hss_circles = hss_circles
                bb.kamikaze_command = cmd_k
                bb.now_s = loop_t0
                res = tree.tick(bb)
                cmd = res.command
                active_branch = res.active_branch

            if frame_bgr is not None:
                annotated = recorder.write_frame(
                    frame_bgr=frame_bgr,
                    server_time_dict=server.estimated_server_time_dict(),
                    own_state=st,
                    bt_branch=f"{active_branch}:{phase_now}",
                    qr_det=qr_det,
                )
                if qr_det is not None and not qr_jpg.exists():
                    cv2.imwrite(str(qr_jpg), annotated)

            if res_k is not None and kamikaze_ack is None:
                kamikaze_result = res_k
                kamikaze_ack = server.send_kamikaze(res_k.start_time, res_k.end_time, res_k.qr_text)
                assert kamikaze_ack.get("accepted") is True, f"Server rejected Kamikaze: {kamikaze_ack}"
                print(
                    f"[verify_phase4] Part 2 QR PASS: Kamikaze accepted (+300 pts)! qr='{res_k.qr_text}' "
                    f"dive_start_alt={res_k.dive_start_alt_agl_m:.1f}m; completing pull-up climb...",
                    flush=True,
                )
            if kamikaze_ack is not None and phase_now == "COMPLETED":
                print(
                    f"[verify_phase4] Part 2 PASS: Pull-up completed safely (min_alt={kamikaze_ctrl.min_alt_during_dive:.1f}m)!",
                    flush=True,
                )
                break

            guided_period = 1.0 if phase_now == "DIVE" else 0.35
            if loop_t0 - last_guided_tx >= guided_period:
                own.goto_guided(cmd.carrot_lat, cmd.carrot_lon, cmd.carrot_alt_agl)
                if phase_now != "DIVE":
                    apply_speed_cmd(cmd.desired_airspeed_mps, alt_deficit_m=max(0.0, cmd.desired_alt_agl - own_enu[2]))
                last_guided_tx = loop_t0

            if loop_t0 - last_log_p2 >= 8.0:
                print(
                    f"[verify_phase4][P2] phase={phase_now} alt={own_enu[2]:.1f}m pitch={st.pitch_deg:.1f} "
                    f"dist_qr={dist_qr:.1f}m passes={kamikaze_ctrl.passes_attempted}",
                    flush=True,
                )
                last_log_p2 = loop_t0

            dt_sleep = 0.05 - (time.monotonic() - loop_t0)
            if dt_sleep > 0:
                time.sleep(dt_sleep)

        if dive_params_applied:
            own.set_param("TECS_SINK_MAX", 10.0)
            own.set_param("PTCH_LIM_MIN_DEG", -25.0)
            own.set_param("TRIM_THROTTLE", 88.0)

        assert kamikaze_ack is not None, (
            f"Part 2 failed Kamikaze QR decode within 175s (phase={kamikaze_ctrl.phase}, "
            f"passes={kamikaze_ctrl.passes_attempted}, best_qr_dist={best_qr_dist:.1f}m, "
            f"closest_saved={qr_closest_jpg})"
        )

        # ------------------------------------------------------------------
        # PART 3: RTL + MP4 Verification + Judge Scoreboard
        # ------------------------------------------------------------------
        own.set_mode("RTL")
        time.sleep(1.5)
        recorder.close()

        cap = cv2.VideoCapture(str(eval_mp4))
        assert cap.isOpened(), "Failed to re-open evaluation MP4"
        mp4_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        mp4_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        mp4_fps = float(cap.get(cv2.CAP_PROP_FPS))
        mp4_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert mp4_w >= 640 and mp4_h >= 480 and mp4_fps >= 15.0 and mp4_frames >= 60

        sb = server.get_scoreboard()
        teams_sb: Dict[int, dict] = {int(t["takim_numarasi"]): t for t in sb.get("teams", [])}
        t1_sb = teams_sb[1]
        assert int(t1_sb["autonomous_lockons"]) >= 1
        assert bool(t1_sb["kamikaze_done"]) is True
        assert float(t1_sb["total_score"]) >= 800.0
        assert float(t1_sb["hss_seconds"]) == 0.0
        assert bool(t1_sb["geofence_penalized"]) is False
        assert min_hss_clearance > 0.0

        summary = {
            "part1_lockon": {
                "ack": lock_event_ack,
                "max_seen_size_ratio": round(max_seen_size, 3),
                "proof_jpg": str(lock_jpg),
            },
            "part2_kamikaze": {
                "ack": kamikaze_ack,
                "qr_text": kamikaze_result.qr_text if kamikaze_result else None,
                "dive_start_alt_agl_m": round(kamikaze_result.dive_start_alt_agl_m, 1) if kamikaze_result else None,
                "min_alt_agl_m": round(kamikaze_result.min_alt_agl_m, 1) if kamikaze_result else None,
                "in_av_confirmed": kamikaze_result.in_av_confirmed if kamikaze_result else False,
                "proof_jpg": str(qr_jpg),
            },
            "part3_video_and_scoreboard": {
                "mp4_path": str(eval_mp4),
                "resolution": [mp4_w, mp4_h],
                "fps": mp4_fps,
                "frames": mp4_frames,
                "total_score": t1_sb["total_score"],
                "autonomous_lockons": t1_sb["autonomous_lockons"],
                "kamikaze_done": t1_sb["kamikaze_done"],
                "hss_seconds": t1_sb["hss_seconds"],
                "geofence_penalized": t1_sb["geofence_penalized"],
                "min_hss_clearance_m": round(min_hss_clearance, 2),
                "rtl_mode": own.get_state().mode,
            },
        }
        print(json.dumps(summary, indent=2), flush=True)
        print("PHASE4_VERIFICATION_PASS", flush=True)
    finally:
        recorder.close()
        cam_stream.stop()
        fleet.close()
        own.close()
        server.close()


if __name__ == "__main__":
    main()
