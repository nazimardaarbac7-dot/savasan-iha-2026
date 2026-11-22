"""Unit tests for Phase 6 MissionRunner helpers (GCS polling, atomic writes, detector factory)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.common.geo import Origin
from src.flight_core.dubins_avoidance import HssCircle
from src.mission_runner import (
    CompetitionConfig,
    GcsCommandPoller,
    atomic_write_jpeg,
    atomic_write_json,
    build_rival_specs,
    create_detector,
)
from src.vision.detector import GazeboAirTargetDetector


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
    specs4 = build_rival_specs(4)
    assert len(specs4) == 4
    assert [s.team_id for s in specs4] == [2, 3, 4, 5]

    # Ensure every waypoint of all 4 rival patrol boxes stays cleanly outside both HSS cylinders
    hss = [HssCircle(zone_id=1, cx=-160.0, cy=140.0, radius_m=60.0), HssCircle(zone_id=2, cx=220.0, cy=-160.0, radius_m=75.0)]
    for spec in specs4:
        for wx, wy in spec.patrol_waypoints_enu:
            for z in hss:
                dist = ((wx - z.cx) ** 2 + (wy - z.cy) ** 2) ** 0.5
                assert dist > z.radius_m + 35.0, f"Team {spec.team_id} waypoint {(wx, wy)} too close to HSS {z}"

    cfg = CompetitionConfig(mission_mode="competition", rival_count=4)
    assert cfg.demo_mode is False
    assert CompetitionConfig(mission_mode="demo").demo_mode is True
