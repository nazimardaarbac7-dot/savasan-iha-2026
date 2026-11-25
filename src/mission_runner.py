"""Unified TEKNOFEST 2026 Savasan IHA Autonomous Competition Mission Runner.

Supports two mission modes:
  - competition (default): Continuous autonomous hunting & air-to-air lock-ons (+500 each,
    auto-switching non-blacklisted targets). Executes Kamikaze QR dive (+300) ONLY when
    commanded by the GCS operator (then resumes hunting), and lands when LAND is commanded.
  - demo (--demo / --mode demo): Single automated end-to-end proof sortie
    (Takeoff -> Lock-On #1 -> Blacklist Target Switch -> >=100m Kamikaze QR -> 3-Leg Landing).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.autonomy.behavior_tree import AutonomyBlackboard, MissionAutonomyTree
from src.common.geo import Origin, wgs84_to_enu
from src.common.server_client import CompetitionServerClient
from src.flight_core.dubins_avoidance import HssCircle
from src.flight_core.mavlink_client import ArduPlaneClient, PlaneState
from src.flight_core.takeoff_landing import build_landing_mission, execute_autonomous_takeoff
from src.guidance.apn_guidance import APNGuidance
from src.guidance.particle_filter import MultiTargetParticleTracker
from src.guidance.target_selector import RivalTrack, parse_rival_tracks
from src.vision.detector import BaseDetector, GazeboAirTargetDetector, HybridDetector
from src.vision.ibvs import IBVSController
from src.vision.kamikaze import KamikazeMissionController, QrDetection, QrKamikazeReader
from src.vision.lockon_engine import LockOnEngine, LockOnStatus
from src.vision.projection_gate import TelemetryVisualFusionGate
from src.vision.tracker import BoTSORTTracker, TrackedTarget
from src.vision.video_recorder import EvaluationVideoRecorder


def _replace_with_drvfs_retry(tmp: Path, path: Path, fallback_write: Any) -> bool:
    """Replace `path` from `tmp`, tolerating transient Windows/WSL2 DrvFs reader locks."""
    for attempt in range(4):
        try:
            os.replace(tmp, path)
            return True
        except (PermissionError, OSError):
            if attempt < 3:
                time.sleep(0.005)
    # Windows host reader (uvicorn/Chrome) can lock target across 9P DrvFs; fall back cleanly.
    try:
        fallback_write()
        return True
    except OSError:
        return False
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write JSON via temp file + os.replace with Windows/DrvFs lock fallback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(payload, encoding="utf-8")
    except OSError:
        return
    _replace_with_drvfs_retry(tmp, path, lambda: path.write_text(payload, encoding="utf-8"))


def atomic_write_jpeg(path: Path, frame_bgr: np.ndarray, quality: int = 82) -> bool:
    """Atomically encode & write JPEG via temp file + os.replace (UTF-8 & DrvFs safe)."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    raw = bytes(buf)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_bytes(raw)
    except OSError:
        return False
    return _replace_with_drvfs_retry(tmp, path, lambda: path.write_bytes(raw))


class GcsCommandPoller:
    """Poll and deduplicate operator commands written by Web GCS to gcs_command.json."""

    def __init__(self, cmd_path: Path) -> None:
        self.cmd_path = cmd_path
        self._last_seen_id: Optional[int] = None
        if self.cmd_path.exists():
            try:
                existing = json.loads(self.cmd_path.read_text(encoding="utf-8"))
                self._last_seen_id = int(existing.get("command_id", 0))
            except Exception:
                self._last_seen_id = None

    def poll(self) -> Optional[str]:
        if not self.cmd_path.exists():
            return None
        try:
            data = json.loads(self.cmd_path.read_text(encoding="utf-8"))
            cmd_id = int(data.get("command_id", 0))
            cmd = str(data.get("command", "")).strip().upper()
            if not cmd or cmd_id == self._last_seen_id:
                return None
            self._last_seen_id = cmd_id
            return cmd
        except Exception:
            return None


def create_detector(mode: str, model_path: Optional[str] = None) -> BaseDetector:
    """Instantiate vision detector according to CLI flag ('auto'|'hybrid'|'gazebo'|'openvino'|'onnx'|'tensorrt')."""
    lower = mode.strip().lower()
    if lower == "gazebo":
        return GazeboAirTargetDetector()
    return HybridDetector(model_path=model_path)


def build_rival_specs(rival_count: int = 2) -> list:
    """Build 2, 4, 6, or 8 vertically separated HSS-clear ArduPlane patrol specs matching arena_config.json."""
    from sim.scripts.rival_autopilot import RivalPlaneSpec

    specs = [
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
        RivalPlaneSpec(
            team_id=4,
            endpoint="tcp:127.0.0.1:5793",
            cruise_alt_m=106.0,
            cruise_airspeed_mps=12.0,
            runway_heading_deg=346.0,
            patrol_waypoints_enu=[(-360.0, 390.0), (40.0, 390.0), (40.0, 250.0), (-360.0, 290.0)],
            trim_throttle=44.0,
        ),
        RivalPlaneSpec(
            team_id=5,
            endpoint="tcp:127.0.0.1:5803",
            cruise_alt_m=74.0,
            cruise_airspeed_mps=11.5,
            runway_heading_deg=14.0,
            patrol_waypoints_enu=[(350.0, 220.0), (460.0, -80.0), (380.0, -340.0), (350.0, -40.0)],
            trim_throttle=43.0,
        ),
        RivalPlaneSpec(
            team_id=6,
            endpoint="tcp:127.0.0.1:5813",
            cruise_alt_m=118.0,
            cruise_airspeed_mps=12.0,
            runway_heading_deg=340.0,
            patrol_waypoints_enu=[(-420.0, 120.0), (-310.0, 120.0), (-310.0, -110.0), (-420.0, -110.0)],
            trim_throttle=44.0,
        ),
        RivalPlaneSpec(
            team_id=7,
            endpoint="tcp:127.0.0.1:5823",
            cruise_alt_m=64.0,
            cruise_airspeed_mps=11.5,
            runway_heading_deg=20.0,
            patrol_waypoints_enu=[(-80.0, -300.0), (140.0, -300.0), (140.0, -450.0), (-80.0, -450.0)],
            trim_throttle=43.0,
        ),
        RivalPlaneSpec(
            team_id=8,
            endpoint="tcp:127.0.0.1:5833",
            cruise_alt_m=130.0,
            cruise_airspeed_mps=12.5,
            runway_heading_deg=334.0,
            patrol_waypoints_enu=[(120.0, 440.0), (440.0, 440.0), (440.0, 300.0), (120.0, 300.0)],
            trim_throttle=45.0,
        ),
        RivalPlaneSpec(
            team_id=9,
            endpoint="tcp:127.0.0.1:5843",
            cruise_alt_m=142.0,
            cruise_airspeed_mps=12.5,
            runway_heading_deg=26.0,
            patrol_waypoints_enu=[(-430.0, 440.0), (-260.0, 440.0), (-260.0, 280.0), (-430.0, 280.0)],
            trim_throttle=45.0,
        ),
    ]
    count = max(1, min(len(specs), int(rival_count)))
    return specs[:count]


def _state_to_enu_agl(st: PlaneState, origin: Origin) -> Tuple[float, float, float]:
    oe, on, _ = wgs84_to_enu(st.lat, st.lon, st.alt_agl, origin)
    return (oe, on, float(st.alt_agl))


def _min_hss_clearance(enu_xy: Tuple[float, float], hss_circles: List[HssCircle]) -> float:
    if not hss_circles:
        return 9999.0
    return min(math.hypot(enu_xy[0] - h.cx, enu_xy[1] - h.cy) - h.radius_m for h in hss_circles)


def _select_primary_visual_track(
    tracks: Sequence[TrackedTarget],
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
    return max(
        tracks,
        key=lambda t: (
            1.0 if (0.25 * width <= t.cx <= 0.75 * width and 0.10 * height <= t.cy <= 0.90 * height) else 0.0,
            t.w * t.h - 0.15 * math.hypot(t.cx - 0.5 * width, t.cy - 0.5 * height),
        ),
    )


def _fallback_team_from_label(label: str) -> int:
    """Map detector color label fallback to team_id when no 3D rival sits in nose cone."""
    low = (label or "").lower()
    if "crimson" in low or "red" in low:
        return 2
    if "violet" in low or "purple" in low:
        return 6
    if "magenta" in low or "pink" in low:
        return 4
    if "orange" in low:
        return 5
    if "amber" in low or "yellow" in low:
        return 3
    return 3


def associate_visual_target_to_rival(
    vis: TrackedTarget,
    frame_width: int,
    own_enu: Tuple[float, float, float],
    own_heading_deg: float,
    rivals: Sequence[RivalTrack],
    hfov_rad: float = 0.88,
    max_cone_deg: float = 48.0,
    max_range_m: float = 600.0,
) -> Optional[RivalTrack]:
    """Associate a 2D nose-camera target with the geometrically consistent 3D rival ahead.

    Rejects rivals outside the forward camera cone (behind or abeam ownship) and scores
    forward candidates by pixel-azimuth agreement, 3D range, altitude delta, and color cue.
    """
    if not rivals:
        return None

    half_w = max(1.0, 0.5 * float(frame_width))
    nx = max(-1.2, min(1.2, (vis.cx - half_w) / half_w))
    cam_az_deg = math.degrees(math.atan(nx * math.tan(0.5 * hfov_rad)))
    low_label = (vis.label or "").lower()

    best_rival: Optional[RivalTrack] = None
    best_cost = float("inf")
    ox, oy, oz = own_enu

    for r in rivals:
        dx = r.east_m - ox
        dy = r.north_m - oy
        dz = r.alt_agl - oz
        dist_h = math.hypot(dx, dy)
        dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist_h < 2.0 or dist_3d > max_range_m:
            continue

        brg_deg = math.degrees(math.atan2(dx, dy)) % 360.0
        rel_az_deg = (brg_deg - own_heading_deg + 180.0) % 360.0 - 180.0
        if abs(rel_az_deg) > max_cone_deg:
            continue

        az_err_deg = abs(rel_az_deg - cam_az_deg)
        color_bias = 0.0
        if (
            ("crimson" in low_label and r.team_id in (2, 9))
            or ("amber" in low_label and r.team_id in (3, 8))
            or ("magenta" in low_label and r.team_id in (4, 7))
            or ("orange" in low_label and r.team_id == 5)
            or ("violet" in low_label and r.team_id == 6)
        ):
            color_bias = -6.0

        cost = az_err_deg + 0.035 * dist_3d + 0.12 * abs(dz) + color_bias
        if cost < best_cost:
            best_cost = cost
            best_rival = r

    return best_rival


def select_non_blacklisted_visual_target(
    vis_tracks: Sequence[TrackedTarget],
    rivals: Sequence[RivalTrack],
    own_enu: Tuple[float, float, float],
    own_heading_deg: float,
    frame_width: int,
    frame_height: int,
    last_locked_team_id: Optional[int] = None,
    preferred_track_id: Optional[int] = None,
    own_state: Optional[PlaneState] = None,
    fusion_gate: Optional[TelemetryVisualFusionGate] = None,
) -> Tuple[Optional[TrackedTarget], Optional[RivalTrack], Optional[int]]:
    """Select the highest-priority visual track verified by 3D->2D projection and excluding blacklisted team."""
    if not vis_tracks:
        return None, None, None

    eligible_tracks: List[TrackedTarget] = []
    assoc_map: Dict[int, Tuple[Optional[RivalTrack], int]] = {}
    st_ref = own_state if own_state is not None else PlaneState(heading_deg=own_heading_deg)

    for vt in vis_tracks:
        if fusion_gate is not None and rivals:
            fmatch = fusion_gate.match_and_verify(
                vis=vt,
                rivals=rivals,
                own_enu=own_enu,
                own_state=st_ref,
                frame_shape=(frame_height, frame_width),
            )
            if not fmatch.verified:
                continue  # Reject false-positive detection (HSS cylinder, ground clutter, person, cloud)
            assoc = fmatch.rival
            lock_team = fmatch.team_id if fmatch.team_id is not None else _fallback_team_from_label(vt.label)
        else:
            assoc = associate_visual_target_to_rival(
                vis=vt,
                frame_width=frame_width,
                own_enu=own_enu,
                own_heading_deg=own_heading_deg,
                rivals=rivals,
            )
            lock_team = assoc.team_id if assoc is not None else _fallback_team_from_label(vt.label)

        if last_locked_team_id is not None and lock_team == last_locked_team_id:
            continue
        eligible_tracks.append(vt)
        assoc_map[vt.track_id] = (assoc, lock_team)

    if not eligible_tracks:
        return None, None, None

    chosen = _select_primary_visual_track(
        eligible_tracks,
        preferred_id=preferred_track_id,
        width=frame_width,
        height=frame_height,
    )
    if chosen is None:
        return None, None, None
    assoc_rival, lock_team = assoc_map[chosen.track_id]
    return chosen, assoc_rival, lock_team


def _hss_zones_to_circles(zones: Sequence[Dict[str, Any]], origin: Origin) -> List[HssCircle]:
    """Convert server /api/hss_koordinatlari records into active local ENU HssCircles."""
    circles: List[HssCircle] = []
    for z in zones:
        if z.get("active", True) is False:
            continue
        ex, ny, _ = wgs84_to_enu(float(z["hssEnlem"]), float(z["hssBoylam"]), origin.alt, origin)
        circles.append(HssCircle(zone_id=int(z["id"]), cx=ex, cy=ny, radius_m=float(z["hssYaricap"])))
    return circles


class NoseCameraSubscriber:
    """Thread-safe lazy ROS 2 subscriber for fixed nose-camera frames."""

    def __init__(self, topic: str = "/uav_0/camera/image_raw") -> None:
        self.topic = topic
        self._lock = threading.Lock()
        self._latest_bgr: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="runner-nose-cam")
        self._thread.start()

    def _run(self) -> None:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Image

        if not rclpy.ok():
            rclpy.init()
        sub_self = self

        class RunnerCamNode(Node):
            def __init__(self) -> None:
                super().__init__("competition_mission_cam_sub")
                self.sub = self.create_subscription(Image, sub_self.topic, self._cb, 5)

            def _cb(self, msg: Image) -> None:
                arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))
                bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
                with sub_self._lock:
                    sub_self._latest_bgr = bgr
                    sub_self._frame_seq += 1

        node = RunnerCamNode()
        try:
            while not self._stop_evt.is_set() and rclpy.ok():
                try:
                    rclpy.spin_once(node, timeout_sec=0.05)
                except Exception:
                    break
        finally:
            try:
                node.destroy_node()
            except Exception:
                pass
            if rclpy.ok():
                try:
                    rclpy.shutdown()
                except Exception:
                    pass

    def get_latest(self) -> Tuple[int, Optional[np.ndarray]]:
        with self._lock:
            if self._latest_bgr is None:
                return 0, None
            return self._frame_seq, self._latest_bgr.copy()

    def wait_for_frame(self, timeout_s: float = 15.0) -> np.ndarray:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            _, img = self.get_latest()
            if img is not None:
                return img
            time.sleep(0.1)
        raise TimeoutError("Timed out waiting for nose camera frame")

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)


@dataclass(frozen=True)
class CompetitionConfig:
    """Runtime configuration for CompetitionMissionRunner."""

    mock_url: str = "http://mock-server:8000"
    mavlink_url: str = "tcp:127.0.0.1:5763"
    arena_config_path: Path = Path("/workspace/mock_server/arena_config.json")
    artifacts_dir: Path = Path("/workspace/sim/artifacts")
    detector_mode: str = "auto"
    model_path: Optional[str] = None
    mission_mode: str = "competition"  # 'competition' or 'demo'
    rival_count: int = 2
    launch_rivals: bool = True
    reset_scoreboard: bool = True

    @property
    def demo_mode(self) -> bool:
        return self.mission_mode.strip().lower() == "demo"


def _load_arena_geometry(config_path: Path) -> Tuple[Origin, List[Tuple[float, float]], List[HssCircle], Tuple[float, float]]:
    from sim.scripts.rival_autopilot import load_arena_geometry

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    origin, polygon_xy, hss_circles = load_arena_geometry(config_path)
    qr_enu = (
        float(raw["qr_target"]["local_enu_xyz"][0]),
        float(raw["qr_target"]["local_enu_xyz"][1]),
    )
    return origin, polygon_xy, hss_circles, qr_enu


def run_competition(cfg: CompetitionConfig) -> Dict[str, Any]:
    """Execute TEKNOFEST sortie in either operator-driven competition or E2E demo mode."""
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    origin, polygon_xy, hss_circles, qr_enu_xy = _load_arena_geometry(cfg.arena_config_path)

    stop_requested = False

    def _on_signal(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    server = CompetitionServerClient(base_url=cfg.mock_url, kadi="takim1", sifre="sifre1", team_id=1)
    own = ArduPlaneClient(cfg.mavlink_url)
    cam = NoseCameraSubscriber("/uav_0/camera/image_raw")
    cmd_poller = GcsCommandPoller(cfg.artifacts_dir / "gcs_command.json")

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    eval_mp4 = cfg.artifacts_dir / f"competition_match_eval_{run_stamp}.mp4"
    lock_jpg = cfg.artifacts_dir / "e2e_lockon_frame.jpg"
    qr_jpg = cfg.artifacts_dir / "e2e_kamikaze_qr.jpg"
    last_jpg = cfg.artifacts_dir / "competition_match_eval_last.jpg"
    live_hud_jpg = cfg.artifacts_dir / "live_hud_frame.jpg"
    live_state_json = cfg.artifacts_dir / "live_mission_state.json"

    recorder = EvaluationVideoRecorder(eval_mp4, width=640, height=480, fps=20.0)
    detector = create_detector(cfg.detector_mode, cfg.model_path)
    tracker = BoTSORTTracker(min_hits=2)
    ibvs = IBVSController(base_speed_mps=11.0, max_speed_mps=20.5, min_speed_mps=10.2)
    lock_engine = LockOnEngine(required_duration_s=4.15, max_gap_s=0.200, min_size_ratio=0.05)
    fusion_gate = TelemetryVisualFusionGate(
        hfov_rad=0.88,
        max_acquire_angle_deg=16.0,
        max_hold_angle_deg=19.0,
        max_mismatch_s=0.75,
    )
    qr_reader = QrKamikazeReader()
    kamikaze_ctrl = KamikazeMissionController(
        qr_enu_xy=qr_enu_xy,
        origin=origin,
        ip_enu_xy=(qr_enu_xy[0], qr_enu_xy[1] + 120.0),
        pre_ip_enu_xy=(qr_enu_xy[0], qr_enu_xy[1] + 265.0),
        exit_enu_xy=(-40.0, -240.0),
        min_dive_start_alt_m=106.0,
        approach_alt_m=114.0,
        dive_target_alt_m=0.0,
        pullup_alt_m=18.0,
    )
    pf_tracker = MultiTargetParticleTracker(origin=origin, num_particles=400)

    fleet = None
    min_hss_clearance = float("inf")
    last_cmd_aspd = -1.0
    last_cmd_trim = 80.0
    last_srv_poll = 0.0
    last_hss_poll = 0.0
    last_srv_err_log = 0.0
    last_guided_tx = 0.0
    last_gcs_publish = 0.0
    last_hud_publish = 0.0
    cached_tracks: List[RivalTrack] = []
    latest_lock_telemetry: Tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
    lock_ack: Optional[Dict[str, Any]] = None
    locked_team_id: Optional[int] = None
    lockon_count = 0
    switched_target_ids: List[int] = []
    kamikaze_ack: Optional[Dict[str, Any]] = None
    kamikaze_result = None
    takeoff_state: Optional[PlaneState] = None
    landing_state: Optional[PlaneState] = None

    def publish_gcs_state(
        mission_phase: str,
        bt_branch: str,
        target_team_id: Optional[int],
        lock_status: Optional[LockOnStatus],
        rec_active: bool = True,
        force: bool = False,
    ) -> None:
        nonlocal last_gcs_publish
        now = time.monotonic()
        if not force and (now - last_gcs_publish < 0.25):
            return
        last_gcs_publish = now
        atomic_write_json(
            live_state_json,
            {
                "bt_branch": bt_branch,
                "mission_phase": mission_phase,
                "mission_mode": cfg.mission_mode,
                "target_team_id": target_team_id,
                "lock_duration_s": round(lock_status.elapsed_s, 2) if lock_status else 0.0,
                "lock_required_s": lock_engine.required_duration_s,
                "lock_valid": bool(lock_status and lock_status.valid_this_frame),
                "lockon_count": lockon_count,
                "kamikaze_phase": kamikaze_ctrl.phase,
                "kamikaze_qr_text": kamikaze_result.qr_text if kamikaze_result else None,
                "min_hss_clearance_m": round(min_hss_clearance, 2) if math.isfinite(min_hss_clearance) else None,
                "recording_active": rec_active,
                "video_path": str(eval_mp4),
                "updated_at_unix": round(time.time(), 3),
            },
        )

    def maybe_publish_hud(annotated_bgr: np.ndarray) -> None:
        nonlocal last_hud_publish
        now = time.monotonic()
        if now - last_hud_publish >= 0.14:
            last_hud_publish = now
            atomic_write_jpeg(live_hud_jpg, annotated_bgr, quality=80)

    def safe_set_param(name: str, value: float, timeout_s: float = 2.0, confirm: bool = True) -> None:
        try:
            if confirm:
                own.set_param(name, value, timeout_s=timeout_s)
            else:
                own.set_param_nowait(name, value)
        except Exception as exc:
            try:
                own.set_param_nowait(name, value)
            except Exception:
                pass
            print(f"[mission_runner] Non-fatal MAVLink param '{name}={value}' warning: {exc}", flush=True)

    def apply_speed_cmd(desired_speed: float, alt_deficit_m: float = 0.0) -> None:
        nonlocal last_cmd_aspd, last_cmd_trim
        eff_speed = max(desired_speed, 15.0) if alt_deficit_m > 3.0 else desired_speed
        if abs(eff_speed - last_cmd_aspd) >= 0.7:
            own.set_airspeed(eff_speed)
            last_cmd_aspd = eff_speed
        trim = max(44.0, min(88.0, 44.0 + (eff_speed - 10.2) * (82.0 - 44.0) / (20.5 - 10.2)))
        if alt_deficit_m > 8.0:
            trim = max(trim, 88.0)
        elif alt_deficit_m > 3.0:
            trim = max(trim, 82.0)
        if abs(trim - last_cmd_trim) >= 4.0:
            safe_set_param("TRIM_THROTTLE", round(trim, 1), confirm=False)
            last_cmd_trim = trim

    def poll_hss_if_due(loop_t0: float) -> None:
        nonlocal last_hss_poll, hss_circles, last_srv_err_log
        if loop_t0 - last_hss_poll < 3.0:
            return
        last_hss_poll = loop_t0
        try:
            zones = server.get_hss_zones()
            hss_circles = _hss_zones_to_circles(zones, origin)
        except Exception as exc:
            if loop_t0 - last_srv_err_log >= 5.0:
                print(f"[mission_runner] Transient HSS poll error (keeping cached zones): {exc}", flush=True)
                last_srv_err_log = loop_t0

    def poll_telemetry_if_due(st: PlaneState, loop_t0: float) -> None:
        nonlocal last_srv_poll, cached_tracks, last_srv_err_log
        poll_hss_if_due(loop_t0)
        if loop_t0 - last_srv_poll >= 0.95:
            last_srv_poll = loop_t0
            l_act, l_cx, l_cy, l_w, l_h = latest_lock_telemetry
            try:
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
                    lockon_active=l_act,
                    target_cx=l_cx,
                    target_cy=l_cy,
                    target_w=l_w,
                    target_h=l_h,
                )
                cached_tracks = parse_rival_tracks(
                    resp.get("konumBilgileri", []),
                    1,
                    origin,
                    now=loop_t0,
                    min_alt_agl_m=20.0,
                )
                pf_tracker.ingest_server_tracks(cached_tracks, now_s=loop_t0)
            except Exception as exc:
                server._logged_in = False
                if loop_t0 - last_srv_err_log >= 5.0:
                    print(f"[mission_runner] Transient telemetry HTTP error (continuing flight): {exc}", flush=True)
                    last_srv_err_log = loop_t0

    def step_pursuit_tick(
        st: PlaneState,
        own_enu: Tuple[float, float, float],
        loop_t0: float,
        tree: MissionAutonomyTree,
        bb: AutonomyBlackboard,
        phase_label: str,
        enable_lockon: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[int], str]:
        nonlocal last_guided_tx, locked_team_id, lockon_count, lock_ack, latest_lock_telemetry, last_srv_err_log
        prop_tracks = pf_tracker.predict_all(now_s=loop_t0)
        _, frame_bgr = cam.get_latest()
        vis_tracks: List[TrackedTarget] = []
        lock_st: Optional[LockOnStatus] = None
        new_lock_ack: Optional[Dict[str, Any]] = None
        bb.visual_lock_command = None

        if enable_lockon and frame_bgr is not None:
            dets = detector.detect(frame_bgr)
            vis_tracks = tracker.update(frame_bgr, dets)
            pref_id = lock_engine._active_track_id if lock_engine._start_mono is not None else None
            chosen_vis, assoc_rival, lock_team = select_non_blacklisted_visual_target(
                vis_tracks=vis_tracks,
                rivals=prop_tracks,
                own_enu=own_enu,
                own_heading_deg=st.heading_deg,
                frame_width=frame_bgr.shape[1],
                frame_height=frame_bgr.shape[0],
                last_locked_team_id=lock_engine.last_locked_team_id,
                preferred_track_id=pref_id,
                own_state=st,
                fusion_gate=fusion_gate,
            )
            if chosen_vis is not None and lock_team is not None:
                # Continuous multi-second 3D projection audit during active lock-on
                lock_consistent, _ = fusion_gate.audit_active_lock(
                    locked_team_id=lock_team,
                    vis=chosen_vis,
                    rivals=prop_tracks,
                    own_enu=own_enu,
                    own_state=st,
                    frame_shape=frame_bgr.shape[:2],
                    now_mono=loop_t0,
                )
                if not lock_consistent:
                    chosen_vis = None
                    lock_team = None
            if chosen_vis is not None and lock_team is not None:
                tgt_spd = assoc_rival.speed_mps if assoc_rival else 11.5
                bb.visual_lock_command = ibvs.compute_command(
                    target=chosen_vis,
                    frame_shape=frame_bgr.shape[:2],
                    own_state=st,
                    own_enu=own_enu,
                    hss_circles=hss_circles,
                    safety_filter=tree.safety_filter,
                    rival_speed_mps=tgt_spd,
                    dt_s=0.05,
                )
                prev_locked_tid = lock_engine.last_locked_team_id
                lock_st = lock_engine.update(
                    target=chosen_vis,
                    frame_shape=frame_bgr.shape[:2],
                    now_mono=loop_t0,
                    server_time_fn=server.estimated_server_time_dict,
                    target_team_id=lock_team,
                )
                if lock_st.completed_event is not None:
                    evt = lock_st.completed_event
                    ack_resp: Optional[Dict[str, Any]] = None
                    for attempt in range(2):
                        try:
                            ack_resp = server.send_lockon(
                                evt.start_time,
                                evt.end_time,
                                autonomous=1,
                                target_team_id=evt.target_team_id,
                            )
                            break
                        except Exception as exc:
                            server._logged_in = False
                            if attempt == 0:
                                time.sleep(0.15)
                            elif loop_t0 - last_srv_err_log >= 5.0:
                                print(f"[mission_runner] Transient send_lockon error: {exc}", flush=True)
                                last_srv_err_log = loop_t0
                    if ack_resp is not None and ack_resp.get("accepted"):
                        new_lock_ack = ack_resp
                        lock_ack = ack_resp
                        locked_team_id = evt.target_team_id
                        lockon_count += 1
                        bb.last_locked_team_id = evt.target_team_id
                    else:
                        # Keep local blacklist synchronized with judge server when claim failed or was rejected
                        reasons = ack_resp.get("reasons", []) if isinstance(ack_resp, dict) else []
                        if not any("consecutive_same_target" in str(r) for r in reasons):
                            lock_engine.rollback_last_lock(prev_locked_tid)
                            bb.last_locked_team_id = prev_locked_tid
                        if isinstance(ack_resp, dict):
                            print(f"[mission_runner] Lock-On rejected by server (team={evt.target_team_id}): {ack_resp}", flush=True)
            else:
                ibvs.reset()
                fusion_gate.reset_hold()
                lock_st = lock_engine.update(
                    target=None,
                    frame_shape=frame_bgr.shape[:2],
                    now_mono=loop_t0,
                    server_time_fn=server.estimated_server_time_dict,
                )
        else:
            ibvs.reset()
            fusion_gate.reset_hold()

        if (
            enable_lockon
            and lock_st is not None
            and (lock_st.active or lock_st.completed_event is not None)
            and lock_st.bbox_xyxy is not None
        ):
            bx1, by1, bx2, by2 = lock_st.bbox_xyxy
            latest_lock_telemetry = (
                1,
                int(round(0.5 * (bx1 + bx2))),
                int(round(0.5 * (by1 + by2))),
                int(max(0, bx2 - bx1)),
                int(max(0, by2 - by1)),
            )
        else:
            latest_lock_telemetry = (0, 0, 0, 0, 0)

        bb.own_state = st
        bb.own_enu = own_enu
        bb.rivals = prop_tracks
        bb.pursuit_enabled = enable_lockon
        bb.hss_circles = hss_circles
        bb.last_locked_team_id = lock_engine.last_locked_team_id
        bb.now_s = loop_t0
        res = tree.tick(bb)
        sel_tid = res.selected_target.track.team_id if res.selected_target else None

        if frame_bgr is not None:
            annotated = recorder.write_frame(
                frame_bgr=frame_bgr,
                server_time_dict=server.estimated_server_time_dict(),
                own_state=st,
                bt_branch=res.active_branch,
                tracks=vis_tracks,
                lock_status=lock_st,
            )
            maybe_publish_hud(annotated)
            if new_lock_ack is not None and new_lock_ack.get("accepted"):
                atomic_write_jpeg(lock_jpg, annotated, quality=92)
                atomic_write_jpeg(cfg.artifacts_dir / f"lockon_{lockon_count}.jpg", annotated, quality=90)
            atomic_write_jpeg(last_jpg, annotated, quality=85)

        publish_gcs_state(phase_label, res.active_branch, sel_tid, lock_st)

        guided_period = 0.20 if res.active_branch == "VisualLockOnIBVS" else 0.35
        if loop_t0 - last_guided_tx >= guided_period:
            own.goto_guided(res.command.carrot_lat, res.command.carrot_lon, res.command.carrot_alt_agl)
            tgt_alt_def = (res.selected_target.track.alt_agl - own_enu[2]) if res.selected_target else (res.command.desired_alt_agl - own_enu[2])
            apply_speed_cmd(res.command.desired_airspeed_mps, alt_deficit_m=max(0.0, tgt_alt_def))
            last_guided_tx = loop_t0

        return new_lock_ack, sel_tid, res.active_branch

    def run_kamikaze_maneuver(tree: MissionAutonomyTree, bb: AutonomyBlackboard) -> str:
        """Execute one >=100m Kamikaze QR dive & pull-up recovery.

        Returns one of: 'COMPLETED', 'RTL', 'LAND', 'PATROL', 'PURSUIT', 'TIMEOUT', 'STOPPED'.
        """
        nonlocal last_guided_tx, last_cmd_trim, last_cmd_aspd, kamikaze_ack, kamikaze_result, min_hss_clearance, latest_lock_telemetry, last_srv_err_log
        bb.visual_lock_command = None
        ibvs.reset()
        latest_lock_telemetry = (0, 0, 0, 0, 0)
        kamikaze_ctrl.start()
        prev_kami_phase = kamikaze_ctrl.phase
        dive_params_applied = False
        pending_land = False
        deadline = time.monotonic() + 175.0
        last_log = time.monotonic()
        this_run_ack: Optional[Dict[str, Any]] = None
        pending_kami_res = None

        try:
            while time.monotonic() < deadline and not stop_requested:
                loop_t0 = time.monotonic()
                st = own.get_state()
                own_enu = _state_to_enu_agl(st, origin)
                min_hss_clearance = min(min_hss_clearance, _min_hss_clearance((own_enu[0], own_enu[1]), hss_circles))

                op_cmd = cmd_poller.poll()
                if op_cmd == "RTL":
                    own.set_mode("RTL")
                    return "RTL"
                if op_cmd == "LAND":
                    if prev_kami_phase in ("DIVE", "PULL_UP") and own_enu[2] < 48.0:
                        # Never enter landing nose-down at low altitude; pull up safely first!
                        pending_land = True
                        kamikaze_ctrl.phase = "PULL_UP"
                        print("[mission_runner][KAMIKAZE] LAND queued -> completing safe PULL_UP above 48m first.", flush=True)
                    else:
                        return "LAND"
                if op_cmd == "PATROL" and prev_kami_phase == "CLIMB_TO_IP":
                    return "PATROL"
                if op_cmd in ("PURSUIT", "AUTO_MISSION") and prev_kami_phase == "CLIMB_TO_IP":
                    return "PURSUIT"

                poll_telemetry_if_due(st, loop_t0)

                _, frame_bgr = cam.get_latest()
                qr_det: Optional[QrDetection] = None
                dist_qr = math.hypot(qr_enu_xy[0] - own_enu[0], qr_enu_xy[1] - own_enu[1])
                if frame_bgr is not None and kamikaze_ctrl.phase in ("DIVE", "PULL_UP") and dist_qr <= 95.0 and this_run_ack is None:
                    qr_det = qr_reader.detect_and_decode(frame_bgr)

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
                        f"[mission_runner][KAMIKAZE] transition {prev_kami_phase} -> {phase_now} "
                        f"(alt={own_enu[2]:.1f}m, dist_qr={dist_qr:.1f}m)",
                        flush=True,
                    )
                    if phase_now == "DIVE" and not dive_params_applied:
                        own.goto_guided(cmd_k.carrot_lat, cmd_k.carrot_lon, cmd_k.carrot_alt_agl)
                        last_guided_tx = loop_t0
                        safe_set_param("TECS_SINK_MAX", 22.0, confirm=False)
                        safe_set_param("PTCH_LIM_MIN_DEG", -54.0, confirm=False)
                        safe_set_param("TRIM_THROTTLE", 22.0, confirm=False)
                        last_cmd_trim = 22.0
                        dive_params_applied = True
                    elif phase_now == "PULL_UP" and dive_params_applied:
                        own.goto_guided(cmd_k.carrot_lat, cmd_k.carrot_lon, cmd_k.carrot_alt_agl)
                        last_guided_tx = loop_t0
                        safe_set_param("PTCH_LIM_MIN_DEG", -5.0, confirm=False)
                        safe_set_param("TECS_SINK_MAX", 10.0, confirm=False)
                        safe_set_param("TRIM_THROTTLE", 95.0, confirm=False)
                        own.set_airspeed(22.0)
                        last_cmd_trim = 95.0
                        last_cmd_aspd = 22.0
                        dive_params_applied = False
                    prev_kami_phase = phase_now

                if pending_land and own_enu[2] >= 48.0:
                    return "LAND"

                if phase_now in ("DIVE", "PULL_UP"):
                    cmd = cmd_k
                    active_branch = "KamikazeDive"
                else:
                    bb.own_state = st
                    bb.own_enu = own_enu
                    bb.rivals = []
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
                    maybe_publish_hud(annotated)
                    if qr_det is not None:
                        atomic_write_jpeg(qr_jpg, annotated, quality=92)
                    atomic_write_jpeg(last_jpg, annotated, quality=85)

                if res_k is not None:
                    kamikaze_result = res_k
                    pending_kami_res = res_k

                if pending_kami_res is not None and this_run_ack is None:
                    for attempt in range(2):
                        try:
                            this_run_ack = server.send_kamikaze(
                                pending_kami_res.start_time,
                                pending_kami_res.end_time,
                                pending_kami_res.qr_text,
                            )
                            kamikaze_ack = this_run_ack
                            pending_kami_res = None
                            print(
                                f"[mission_runner] Kamikaze QR decoded: qr='{kamikaze_result.qr_text}' "
                                f"dive_start={kamikaze_result.dive_start_alt_agl_m:.1f}m ack={this_run_ack}",
                                flush=True,
                            )
                            break
                        except Exception as exc:
                            server._logged_in = False
                            if attempt == 0:
                                time.sleep(0.15)
                            elif loop_t0 - last_srv_err_log >= 5.0:
                                print(f"[mission_runner] Transient send_kamikaze error (will retry): {exc}", flush=True)
                                last_srv_err_log = loop_t0

                publish_gcs_state("KAMIKAZE_DIVE", f"{active_branch}:{phase_now}", None, None)

                if phase_now == "COMPLETED":
                    print(
                        f"[mission_runner] Kamikaze pull-up completed safely (min_alt={kamikaze_ctrl.min_alt_during_dive:.1f}m)",
                        flush=True,
                    )
                    return "LAND" if pending_land else "COMPLETED"

                guided_period = 1.0 if phase_now == "DIVE" else 0.35
                if loop_t0 - last_guided_tx >= guided_period:
                    own.goto_guided(cmd.carrot_lat, cmd.carrot_lon, cmd.carrot_alt_agl)
                    if phase_now not in ("DIVE", "PULL_UP"):
                        apply_speed_cmd(cmd.desired_airspeed_mps, alt_deficit_m=max(0.0, cmd.desired_alt_agl - own_enu[2]))
                    last_guided_tx = loop_t0

                if loop_t0 - last_log >= 8.0:
                    print(
                        f"[mission_runner][KAMIKAZE] phase={phase_now} alt={own_enu[2]:.1f}m pitch={st.pitch_deg:.1f} dist_qr={dist_qr:.1f}m",
                        flush=True,
                    )
                    last_log = loop_t0

                dt_sleep = 0.05 - (time.monotonic() - loop_t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)

            if stop_requested:
                return "STOPPED"
            print("[mission_runner][KAMIKAZE] Timed out after 175s before completing dive; resuming normal flight.", flush=True)
            return "LAND" if pending_land else "TIMEOUT"
        finally:
            safe_set_param("TECS_SINK_MAX", 10.0)
            safe_set_param("PTCH_LIM_MIN_DEG", -25.0)
            safe_set_param("TRIM_THROTTLE", 80.0)
            try:
                own.set_airspeed(18.0)
            except Exception:
                pass
            last_cmd_trim = 80.0
            last_cmd_aspd = 18.0
            bb.kamikaze_command = None

    def run_landing_loop() -> Optional[PlaneState]:
        """Execute autonomous 3-leg runway landing while streaming telemetry and HUD."""
        nonlocal min_hss_clearance, latest_lock_telemetry
        latest_lock_telemetry = (0, 0, 0, 0, 0)
        ibvs.reset()
        print("[mission_runner] Autonomous 3-Leg Runway Landing...", flush=True)
        safe_set_param("TRIM_THROTTLE", 88.0)
        safe_set_param("AIRSPEED_CRUISE", 20.0)
        own.set_airspeed(20.0)

        st_pre = own.get_state()
        e_pre, n_pre, _ = wgs84_to_enu(st_pre.lat, st_pre.lon, st_pre.alt_agl, origin)
        landing_mission = build_landing_mission(
            origin,
            runway_center_x=0.0,
            approach_alt_m=50.0,
            start_enu=(e_pre, n_pre),
            start_heading_deg=st_pre.heading_deg,
            hss_circles=hss_circles,
            polygon_xy=polygon_xy,
        )
        own.upload_mission(landing_mission)
        own.set_current_mission_seq(1)
        if not own.set_mode("AUTO"):
            raise RuntimeError("Failed to enter AUTO mode for autonomous landing")

        final_leg_seq = max(1, len(landing_mission) - 2)
        approach_slowdown_applied = False
        deadline = time.monotonic() + 240.0
        low_speed_since: Optional[float] = None
        last_log = time.monotonic()

        while time.monotonic() < deadline and not stop_requested:
            loop_t0 = time.monotonic()
            st = own.get_state()
            own_enu = _state_to_enu_agl(st, origin)
            min_hss_clearance = min(min_hss_clearance, _min_hss_clearance((own_enu[0], own_enu[1]), hss_circles))

            if not approach_slowdown_applied and st.mission_seq >= final_leg_seq:
                safe_set_param("TRIM_THROTTLE", 66.0, confirm=False)
                safe_set_param("AIRSPEED_CRUISE", 14.5, confirm=False)
                own.set_airspeed(14.5)
                approach_slowdown_applied = True

            poll_telemetry_if_due(st, loop_t0)

            _, frame_bgr = cam.get_latest()
            if frame_bgr is not None:
                annotated = recorder.write_frame(
                    frame_bgr,
                    server.estimated_server_time_dict(),
                    st,
                    f"AutonomousLanding:SEQ{st.mission_seq}",
                )
                maybe_publish_hud(annotated)
                atomic_write_jpeg(last_jpg, annotated, quality=85)

            publish_gcs_state("AUTONOMOUS_LANDING", f"AutonomousLanding:SEQ{st.mission_seq}", None, None)

            if st.alt_agl <= 3.0 and st.groundspeed <= 6.0 and st.mission_seq >= final_leg_seq:
                if low_speed_since is None:
                    low_speed_since = loop_t0
                elif loop_t0 - low_speed_since >= 2.8:
                    if st.armed:
                        own.disarm(force=True)
                    landed = own.get_state()
                    print(
                        f"[mission_runner] Landed safely alt={landed.alt_agl:.2f}m gspd={landed.groundspeed:.2f}m/s armed={landed.armed}",
                        flush=True,
                    )
                    return landed
            else:
                low_speed_since = None

            if loop_t0 - last_log >= 8.0:
                print(
                    f"[mission_runner][LAND] seq={st.mission_seq} alt={st.alt_agl:.1f}m "
                    f"gspd={st.groundspeed:.1f}m/s enu=({own_enu[0]:.0f},{own_enu[1]:.0f})",
                    flush=True,
                )
                last_log = loop_t0

            dt_sleep = 0.05 - (time.monotonic() - loop_t0)
            if dt_sleep > 0:
                time.sleep(dt_sleep)
        return None

    try:
        if cfg.reset_scoreboard:
            server.admin_reset()
        server.login()
        server.get_server_time()

        cam.start()
        cam.wait_for_frame(timeout_s=15.0)

        publish_gcs_state("LAUNCHING_RIVALS", "RivalFleetLaunch", None, None, force=True)

        # STAGE 0: Rival Fleet Launch + Failsafe + Autonomous Runway Takeoff
        if cfg.launch_rivals:
            from sim.scripts.rival_autopilot import RivalFleetController

            specs = build_rival_specs(cfg.rival_count)
            fleet = RivalFleetController(specs=specs, config_path=cfg.arena_config_path)
            launch_timeout = 155.0 if cfg.rival_count >= 6 else 120.0
            launch_stagger = 2.5 if cfg.rival_count >= 6 else 3.0
            r_states = fleet.launch_all(timeout_s=launch_timeout, stagger_s=launch_stagger)
            fleet.close()
            fleet = None
            print("[mission_runner] Rivals airborne:", {k: round(v.alt_agl, 1) for k, v in r_states.items()}, flush=True)

        own.connect(timeout_s=25.0)
        own.configure_failsafe()
        own.set_param("ALT_SLOPE_MIN", 0.0)
        own.set_param("ALT_SLOPE_MAXHGT", 0.0)
        own.set_param("TECS_HDEM_TCONST", 1.0)
        own.set_param("TECS_SPDWEIGHT", 0.0)
        own.set_param("TECS_SINK_MAX", 10.0)
        own.set_param("NAVL1_PERIOD", 12.0)
        own.set_param("AIRSPEED_CRUISE", 18.0)
        own.set_param("TRIM_THROTTLE", 80.0)

        publish_gcs_state("TAKEOFF", "AutonomousTakeoff", None, None, force=True)
        takeoff_state = execute_autonomous_takeoff(
            own,
            origin,
            target_alt_m=85.0,
            timeout_s=95.0,
            stop_fn=lambda: stop_requested,
        )
        if not stop_requested:
            if not own.set_mode("GUIDED"):
                raise RuntimeError("Ownship failed to switch to GUIDED")
            print(
                f"[mission_runner] Takeoff complete: alt={takeoff_state.alt_agl:.1f}m aspd={takeoff_state.airspeed:.1f}m/s mode={cfg.mission_mode}",
                flush=True,
            )

        # Wait until rivals appear on server telemetry
        t_wait = time.monotonic() + 25.0
        while time.monotonic() < t_wait and not stop_requested:
            st = own.get_state()
            poll_telemetry_if_due(st, time.monotonic())
            if len(cached_tracks) >= min(2, cfg.rival_count):
                break
            time.sleep(0.5)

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

        if cfg.demo_mode:
            # --------------------------------------------------------------
            # DEMO MODE: Lock-On #1 -> Blacklist Switch -> Kamikaze -> Land
            # --------------------------------------------------------------
            print("[mission_runner] Demo Stage 1: Air-to-Air Pursuit + Lock-On...", flush=True)
            deadline_s1 = time.monotonic() + 145.0
            last_log = time.monotonic()
            while time.monotonic() < deadline_s1 and lock_ack is None and not stop_requested:
                loop_t0 = time.monotonic()
                st = own.get_state()
                own_enu = _state_to_enu_agl(st, origin)
                min_hss_clearance = min(min_hss_clearance, _min_hss_clearance((own_enu[0], own_enu[1]), hss_circles))
                poll_telemetry_if_due(st, loop_t0)
                new_ack, sel_tid, branch = step_pursuit_tick(st, own_enu, loop_t0, tree, bb, "STAGE_1_LOCKON")
                if new_ack is not None:
                    print(f"[mission_runner] Stage 1 PASS: team={locked_team_id} ack={new_ack}", flush=True)
                    break
                if loop_t0 - last_log >= 8.0:
                    print(f"[mission_runner][S1] branch={branch} tgt={sel_tid} alt={own_enu[2]:.1f}m", flush=True)
                    last_log = loop_t0
                dt_sleep = 0.05 - (time.monotonic() - loop_t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)

            if locked_team_id is not None and not stop_requested:
                print(f"[mission_runner] Demo Stage 2: Blacklist switch verification away from team {locked_team_id}...", flush=True)
                bb.visual_lock_command = None
                tracker.reset()
                sw_deadline = time.monotonic() + 12.0
                while time.monotonic() < sw_deadline and not stop_requested:
                    loop_t0 = time.monotonic()
                    st = own.get_state()
                    own_enu = _state_to_enu_agl(st, origin)
                    min_hss_clearance = min(min_hss_clearance, _min_hss_clearance((own_enu[0], own_enu[1]), hss_circles))
                    poll_telemetry_if_due(st, loop_t0)
                    _, sel_tid2, _ = step_pursuit_tick(st, own_enu, loop_t0, tree, bb, "STAGE_2_TARGET_SWITCH", enable_lockon=True)
                    if sel_tid2 is not None and sel_tid2 not in switched_target_ids:
                        switched_target_ids.append(sel_tid2)
                    dt_sleep = 0.05 - (time.monotonic() - loop_t0)
                    if dt_sleep > 0:
                        time.sleep(dt_sleep)
                print(f"[mission_runner] Stage 2 PASS: switched {locked_team_id} -> {switched_target_ids}", flush=True)

            if not stop_requested:
                print("[mission_runner] Demo Stage 3: >=100m Kamikaze QR Dive...", flush=True)
                run_kamikaze_maneuver(tree, bb)

            if not stop_requested:
                landing_state = run_landing_loop()
        else:
            # --------------------------------------------------------------
            # COMPETITION MODE: Continuous hunting & multi-lock until LAND/RTL
            # Executes Kamikaze ONLY when operator presses KAMIKAZE!
            # --------------------------------------------------------------
            print("[mission_runner] Competition Mode ACTIVE: Hunting & locking targets continuously until operator commands KAMIKAZE/LAND.", flush=True)
            active_mission = "PURSUIT"
            last_log = time.monotonic()

            while not stop_requested:
                loop_t0 = time.monotonic()
                st = own.get_state()
                own_enu = _state_to_enu_agl(st, origin)
                min_hss_clearance = min(min_hss_clearance, _min_hss_clearance((own_enu[0], own_enu[1]), hss_circles))

                op_cmd = cmd_poller.poll()
                if op_cmd:
                    print(f"[mission_runner] Operator GCS command received: {op_cmd}", flush=True)
                    if op_cmd == "KAMIKAZE":
                        kami_outcome = run_kamikaze_maneuver(tree, bb)
                        if stop_requested or kami_outcome == "STOPPED":
                            break
                        if kami_outcome == "RTL":
                            active_mission = "RTL"
                            continue
                        if kami_outcome == "LAND":
                            landing_state = run_landing_loop()
                            break
                        if kami_outcome == "PATROL":
                            own.set_mode("GUIDED")
                            tracker.reset()
                            ibvs.reset()
                            active_mission = "PATROL"
                            continue
                        # Automatically resume hunting after Kamikaze pull-up / abort / timeout!
                        own.set_mode("GUIDED")
                        tracker.reset()
                        ibvs.reset()
                        active_mission = "PURSUIT"
                        if kami_outcome == "COMPLETED":
                            print("[mission_runner] Kamikaze complete -> resuming continuous PURSUIT!", flush=True)
                        else:
                            print(f"[mission_runner] Kamikaze exited ({kami_outcome}) -> resuming PURSUIT.", flush=True)
                        continue
                    elif op_cmd == "LAND":
                        landing_state = run_landing_loop()
                        break
                    elif op_cmd == "RTL":
                        own.set_mode("RTL")
                        active_mission = "RTL"
                    elif op_cmd == "PATROL":
                        own.set_mode("GUIDED")
                        ibvs.reset()
                        active_mission = "PATROL"
                    elif op_cmd in ("PURSUIT", "AUTO_MISSION"):
                        own.set_mode("GUIDED")
                        active_mission = "PURSUIT"

                poll_telemetry_if_due(st, loop_t0)

                if active_mission == "RTL":
                    latest_lock_telemetry = (0, 0, 0, 0, 0)
                    _, frame_bgr = cam.get_latest()
                    if frame_bgr is not None:
                        annotated = recorder.write_frame(frame_bgr, server.estimated_server_time_dict(), st, "EmergencyRTL")
                        maybe_publish_hud(annotated)
                        atomic_write_jpeg(last_jpg, annotated, quality=85)
                    publish_gcs_state("RTL", "EmergencyRTL", None, None)
                else:
                    new_ack, sel_tid, branch = step_pursuit_tick(
                        st,
                        own_enu,
                        loop_t0,
                        tree,
                        bb,
                        f"COMPETITION_{active_mission}",
                        enable_lockon=(active_mission == "PURSUIT"),
                    )
                    if new_ack is not None and new_ack.get("accepted"):
                        print(
                            f"[mission_runner] Lock-On #{lockon_count} accepted (+500 pts)! team={locked_team_id}; "
                            "blacklisting target and continuing hunt...",
                            flush=True,
                        )
                        tracker.reset()
                        ibvs.reset()
                        bb.visual_lock_command = None
                    if sel_tid is not None and locked_team_id is not None and sel_tid != locked_team_id and sel_tid not in switched_target_ids:
                        switched_target_ids.append(sel_tid)

                    if loop_t0 - last_log >= 10.0:
                        print(
                            f"[mission_runner][COMP] mode={active_mission} branch={branch} tgt={sel_tid} "
                            f"locks={lockon_count} fp_rej={fusion_gate.rejected_false_positives} "
                            f"alt={own_enu[2]:.1f}m",
                            flush=True,
                        )
                        last_log = loop_t0

                dt_sleep = 0.05 - (time.monotonic() - loop_t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)

        recorder.close()
        cap = cv2.VideoCapture(str(eval_mp4))
        mp4_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.isOpened() else 0
        mp4_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.isOpened() else 0
        mp4_fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 0.0
        mp4_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()

        try:
            sb = server.get_scoreboard()
            t1_sb = next(t for t in sb.get("teams", []) if int(t["takim_numarasi"]) == 1)
        except Exception:
            t1_sb = {
                "total_score": 0.0,
                "autonomous_lockons": lockon_count,
                "kamikaze_done": bool(kamikaze_ack and kamikaze_ack.get("accepted")),
                "hss_seconds": 0.0,
                "geofence_penalized": False,
                "autonomous_ratio": 1.0,
            }

        summary = {
            "mission_mode": cfg.mission_mode,
            "rival_count": cfg.rival_count,
            "stage0_takeoff_alt_m": round(takeoff_state.alt_agl, 1) if takeoff_state else None,
            "stage1_lockon": {
                "ack": lock_ack,
                "locked_team_id": locked_team_id,
                "lockon_count": lockon_count,
                "rejected_false_positives": fusion_gate.rejected_false_positives,
                "aborted_drift_locks": fusion_gate.aborted_drift_locks,
                "proof_jpg": str(lock_jpg),
            },
            "stage2_blacklist_switch": {
                "locked_team_id": locked_team_id,
                "switched_target_ids": switched_target_ids,
                "verified": bool(switched_target_ids and locked_team_id not in switched_target_ids),
            },
            "stage3_kamikaze": {
                "ack": kamikaze_ack,
                "qr_text": kamikaze_result.qr_text if kamikaze_result else None,
                "dive_start_alt_m": round(kamikaze_result.dive_start_alt_agl_m, 1) if kamikaze_result else None,
                "min_alt_m": round(kamikaze_result.min_alt_agl_m, 1) if kamikaze_result else None,
                "in_av_confirmed": kamikaze_result.in_av_confirmed if kamikaze_result else False,
                "proof_jpg": str(qr_jpg),
            },
            "stage4_landing": {
                "completed": landing_state is not None,
                "touchdown_alt_m": round(landing_state.alt_agl, 2) if landing_state else None,
                "groundspeed_mps": round(landing_state.groundspeed, 2) if landing_state else None,
                "armed": landing_state.armed if landing_state else None,
            },
            "video": {
                "mp4_path": str(eval_mp4),
                "resolution": [mp4_w, mp4_h],
                "fps": mp4_fps,
                "frames": mp4_frames,
            },
            "scoreboard": {
                "total_score": t1_sb["total_score"],
                "autonomous_lockons": t1_sb["autonomous_lockons"],
                "kamikaze_done": t1_sb["kamikaze_done"],
                "hss_seconds": t1_sb["hss_seconds"],
                "geofence_penalized": t1_sb["geofence_penalized"],
                "autonomous_ratio": t1_sb["autonomous_ratio"],
                "min_hss_clearance_m": round(min_hss_clearance, 2) if math.isfinite(min_hss_clearance) else None,
            },
        }
        publish_gcs_state("COMPLETED", "MissionComplete", None, None, rec_active=False, force=True)
        print(json.dumps(summary, indent=2), flush=True)

        if cfg.demo_mode and not stop_requested:
            assert int(t1_sb["autonomous_lockons"]) >= 1
            assert summary["stage2_blacklist_switch"]["verified"] is True
            assert bool(t1_sb["kamikaze_done"]) is True
            assert landing_state is not None and landing_state.alt_agl <= 3.5
            assert float(t1_sb["hss_seconds"]) == 0.0
            assert bool(t1_sb["geofence_penalized"]) is False
            assert float(t1_sb["total_score"]) >= 800.0
            assert mp4_w >= 640 and mp4_h >= 480 and mp4_fps >= 15.0 and mp4_frames >= 600
            print("PHASE6_E2E_COMPETITION_PASS", flush=True)

        return summary
    finally:
        recorder.close()
        cam.stop()
        if fleet is not None:
            fleet.close()
        own.close()
        server.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="TEKNOFEST 2026 Savasan IHA Autonomous Mission Runner")
    parser.add_argument("--mode", default="competition", choices=["competition", "demo"])
    parser.add_argument("--demo", action="store_true", help="Shorthand for --mode demo")
    parser.add_argument("--rivals", type=int, default=int(os.environ.get("RIVAL_COUNT", "2")), help="Number of rival aircraft (2, 4, 6, or 8)")
    parser.add_argument("--detector", default="auto", choices=["auto", "hybrid", "gazebo", "openvino", "onnx", "tensorrt"])
    parser.add_argument("--model-path", "--openvino-model", dest="model_path", default=None)
    parser.add_argument("--mock-url", default=os.environ.get("MOCK_SERVER_URL", "http://mock-server:8000"))
    parser.add_argument("--mavlink-url", default="tcp:127.0.0.1:5763")
    parser.add_argument("--arena-config", default="/workspace/mock_server/arena_config.json")
    parser.add_argument("--artifacts-dir", default="/workspace/sim/artifacts")
    parser.add_argument("--no-rivals", action="store_true")
    parser.add_argument("--no-reset", action="store_true")
    args = parser.parse_args()

    mission_mode = "demo" if args.demo else args.mode
    cfg = CompetitionConfig(
        mock_url=args.mock_url,
        mavlink_url=args.mavlink_url,
        arena_config_path=Path(args.arena_config),
        artifacts_dir=Path(args.artifacts_dir),
        detector_mode=args.detector,
        model_path=args.model_path,
        mission_mode=mission_mode,
        rival_count=args.rivals,
        launch_rivals=not args.no_rivals,
        reset_scoreboard=not args.no_reset,
    )
    run_competition(cfg)


if __name__ == "__main__":
    main()
