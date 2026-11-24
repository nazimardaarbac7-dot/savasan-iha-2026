"""Unit tests for Phase 6 MissionRunner helpers (GCS polling, atomic writes, detector factory)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.common.geo import Origin
from src.flight_core.dubins_avoidance import HssCircle
from src.guidance.target_selector import RivalTrack
from src.mission_runner import (
    CompetitionConfig,
    GcsCommandPoller,
    _fallback_team_from_label,
    _hss_zones_to_circles,
    associate_visual_target_to_rival,
    atomic_write_jpeg,
    atomic_write_json,
    build_rival_specs,
    create_detector,
    select_non_blacklisted_visual_target,
)
from src.vision.detector import GazeboAirTargetDetector
from src.vision.tracker import TrackedTarget


def test_atomic_write_json_and_jpeg(tmp_path: Path) -> None:
    json_path = tmp_path / "state" / "live_mission_state.json"
    atomic_write_json(json_path, {"bt_branch": "AirToAirPursuit", "target_team_id": 2})
    assert json.loads(json_path.read_text(encoding="utf-8"))["bt_branch"] == "AirToAirPursuit"
    assert not json_path.with_suffix(".json.tmp").exists()

    jpg_path = tmp_path / "state" / "live_hud_frame.jpg"
    img = np.full((120, 160, 3), (40, 120, 80), dtype=np.uint8)
    assert atomic_write_jpeg(jpg_path, img, quality=85) is True
    assert jpg_path.exists() and jpg_path.stat().st_size > 200
    decoded = cv2.imdecode(np.frombuffer(jpg_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (120, 160, 3)


def test_atomic_write_json_and_jpeg_survive_permission_error(tmp_path: Path, monkeypatch) -> None:
    def _deny_replace(src, dst) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("src.mission_runner.os.replace", _deny_replace)

    json_path = tmp_path / "state" / "locked_state.json"
    atomic_write_json(json_path, {"bt_branch": "KamikazeDive", "score": 300})
    assert json.loads(json_path.read_text(encoding="utf-8"))["bt_branch"] == "KamikazeDive"
    assert not json_path.with_suffix(".json.tmp").exists()

    jpg_path = tmp_path / "state" / "locked_hud.jpg"
    img = np.full((60, 80, 3), (20, 90, 200), dtype=np.uint8)
    assert atomic_write_jpeg(jpg_path, img, quality=80) is True
    assert jpg_path.exists() and jpg_path.stat().st_size > 150
    assert not jpg_path.with_suffix(".jpg.tmp").exists()


def test_gcs_command_poller_deduplication(tmp_path: Path) -> None:
    cmd_path = tmp_path / "gcs_command.json"
    poller = GcsCommandPoller(cmd_path)
    assert poller.poll() is None

    # New command -> returned once, repeated polls return None until command_id changes
    cmd_path.write_text(json.dumps({"command_id": 1001, "command": "kamikaze"}), encoding="utf-8")
    assert poller.poll() == "KAMIKAZE"
    assert poller.poll() is None

    # Next command -> returned cleanly
    cmd_path.write_text(json.dumps({"command_id": 1002, "command": "rtl"}), encoding="utf-8")
    assert poller.poll() == "RTL"
    assert poller.poll() is None

    # Startup ignores stale pre-existing command file
    cmd_path.write_text(json.dumps({"command_id": 2000, "command": "land"}), encoding="utf-8")
    fresh_poller = GcsCommandPoller(cmd_path)
    assert fresh_poller.poll() is None


def test_detector_factory_and_multi_rival_specs() -> None:
    assert isinstance(create_detector("gazebo"), GazeboAirTargetDetector)
    assert create_detector("auto").backend_name == "gazebo_pixel"
    assert create_detector("hybrid").backend_name == "gazebo_pixel"

    assert len(build_rival_specs(2)) == 2
    assert len(build_rival_specs(4)) == 4
    assert len(build_rival_specs(6)) == 6
    specs8 = build_rival_specs(8)
    assert len(specs8) == 8
    assert [s.team_id for s in specs8] == [2, 3, 4, 5, 6, 7, 8, 9]

    # Every pair of rivals flies at a distinct vertical altitude layer (>=10m apart) to prevent mid-air collisions
    alts = sorted(s.cruise_alt_m for s in specs8)
    for i in range(1, len(alts)):
        assert alts[i] - alts[i - 1] >= 10.0, f"Rivals too close vertically: {alts}"

    # Ensure every waypoint of all 8 rival patrol boxes stays cleanly inside geofence and outside both HSS cylinders
    hss = [HssCircle(zone_id=1, cx=-160.0, cy=140.0, radius_m=60.0), HssCircle(zone_id=2, cx=220.0, cy=-160.0, radius_m=75.0)]
    for spec in specs8:
        for wx, wy in spec.patrol_waypoints_enu:
            assert -520.0 <= wx <= 520.0 and -520.0 <= wy <= 520.0, f"Team {spec.team_id} waypoint {(wx, wy)} near fence"
            for z in hss:
                dist = ((wx - z.cx) ** 2 + (wy - z.cy) ** 2) ** 0.5
                assert dist > z.radius_m + 35.0, f"Team {spec.team_id} waypoint {(wx, wy)} too close to HSS {z}"

    cfg = CompetitionConfig(mission_mode="competition", rival_count=8)
    assert cfg.demo_mode is False
    assert CompetitionConfig(mission_mode="demo").demo_mode is True


def test_visual_rival_association_and_blacklist_skip(tmp_path: Path) -> None:
    from sim.scripts.sitl_to_server_bridge import _mission_runner_owns_ownship_telemetry

    own_enu = (0.0, 0.0, 90.0)
    # Rival 2 is closer (25m) but BEHIND ownship (heading North = 0 deg -> South is behind!)
    rear_r2 = RivalTrack(2, 37.977, 41.841, 90.0, 0.0, -25.0, 0.0, 14.0, 0.0, 14.0, 0.0, 0.0, 10.0)
    # Rival 4 is 110m directly AHEAD of ownship slightly to the right
    front_r4 = RivalTrack(4, 37.978, 41.842, 90.0, 15.0, 110.0, 0.0, 14.0, 0.0, 14.0, 0.0, 0.0, 10.0)
    # Rival 5 is 130m ahead to the left
    front_r5 = RivalTrack(5, 37.978, 41.841, 90.0, -30.0, 130.0, 0.0, 14.0, 0.0, 14.0, 0.0, 0.0, 10.0)

    vis_right = TrackedTarget(1, 340.0, 210.0, 390.0, 250.0, 0.9, 5, 5, 0, 0.0, 0.0, "uav_magenta")
    vis_left = TrackedTarget(2, 220.0, 210.0, 265.0, 245.0, 0.85, 5, 5, 0, 0.0, 0.0, "uav_amber")

    # Must ignore closer rear rival #2 and associate vis_right -> rival #4
    assoc = associate_visual_target_to_rival(vis_right, 640, own_enu, own_heading_deg=0.0, rivals=[rear_r2, front_r4, front_r5])
    assert assoc is not None and assoc.team_id == 4

    # Label fallback supports teams 2..5
    assert _fallback_team_from_label("uav_crimson") == 2
    assert _fallback_team_from_label("uav_amber") == 3
    assert _fallback_team_from_label("uav_magenta") == 4
    assert _fallback_team_from_label("uav_orange") == 5

    # When rival #4 is blacklisted, select_non_blacklisted_visual_target must skip vis_right and select vis_left (rival #5)
    chosen, assoc_r, tid = select_non_blacklisted_visual_target(
        vis_tracks=[vis_right, vis_left],
        rivals=[rear_r2, front_r4, front_r5],
        own_enu=own_enu,
        own_heading_deg=0.0,
        frame_width=640,
        frame_height=480,
        last_locked_team_id=4,
    )
    assert chosen is not None and chosen.track_id == 2
    assert assoc_r is not None and tid == 5

    # If ONLY the blacklisted target is visible, return (None, None, None) so BT breaks away to AirToAirPursuit
    chosen_none, _, tid_none = select_non_blacklisted_visual_target(
        vis_tracks=[vis_right],
        rivals=[front_r4],
        own_enu=own_enu,
        own_heading_deg=0.0,
        frame_width=640,
        frame_height=480,
        last_locked_team_id=4,
    )
    assert chosen_none is None and tid_none is None

    # Dynamic HSS zone conversion filters inactive zones
    orig = Origin(37.9776, 41.8417, 610.0)
    circles = _hss_zones_to_circles(
        [
            {"id": 1, "hssEnlem": 37.97886, "hssBoylam": 41.839873, "hssYaricap": 60.0, "active": True},
            {"id": 2, "hssEnlem": 37.97616, "hssBoylam": 41.844212, "hssYaricap": 75.0, "active": False},
        ],
        orig,
    )
    assert len(circles) == 1 and circles[0].zone_id == 1

    # Bridge ownship telemetry handoff check
    st_file = tmp_path / "live_mission_state.json"
    assert _mission_runner_owns_ownship_telemetry(st_file) is False
    st_file.write_text(json.dumps({"mission_phase": "TAKEOFF"}), encoding="utf-8")
    assert _mission_runner_owns_ownship_telemetry(st_file) is False
    st_file.write_text(json.dumps({"mission_phase": "COMPETITION_PURSUIT"}), encoding="utf-8")
    assert _mission_runner_owns_ownship_telemetry(st_file) is True
    st_file.write_text(json.dumps({"mission_phase": "COMPLETED"}), encoding="utf-8")
    assert _mission_runner_owns_ownship_telemetry(st_file) is False
