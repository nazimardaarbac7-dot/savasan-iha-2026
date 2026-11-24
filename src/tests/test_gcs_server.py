"""Unit tests for TEKNOFEST Savasan IHA Web Ground Control Station (FastAPI + WS + MJPEG)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import httpx
import numpy as np

from mock_server.main import create_app as create_mock_server_app
from src.gcs.server import create_app as create_gcs_app


def _make_mock_gcs_client(tmp_path: Path, with_live_frame: bool = False):
    mock_app = create_mock_server_app()
    mock_test_client = TestClient(mock_app)

    # Seed telemetry for Team 1 (ownship) and Team 2 (rival)
    mock_test_client.post("/api/giris", json={"kadi": "takim1", "sifre": "sifre1"})
    st = mock_test_client.get("/api/sunucusaati").json()
    mock_test_client.post(
        "/api/telemetri_gonder",
        json={
            "takim_numarasi": 1,
            "iha_enlem": 37.9776,
            "iha_boylam": 41.8417,
            "iha_irtifa": 88.5,
            "iha_dikilme": 2.1,
            "iha_yonelme": 90.0,
            "iha_yatis": -5.0,
            "iha_hiz": 17.5,
            "iha_batarya": 92,
            "iha_otonom": 1,
            "iha_kilitlenme": 0,
            "hedef_merkez_X": 0,
            "hedef_merkez_Y": 0,
            "hedef_genislik": 0,
            "hedef_yukseklik": 0,
            "gps_saati": st,
        },
    )
    mock_test_client.post("/api/giris", json={"kadi": "takim2", "sifre": "sifre2"})
    mock_test_client.post(
        "/api/telemetri_gonder",
        json={
            "takim_numarasi": 2,
            "iha_enlem": 37.9781,
            "iha_boylam": 41.8424,
            "iha_irtifa": 85.0,
            "iha_dikilme": 0.5,
            "iha_yonelme": 120.0,
            "iha_yatis": 1.0,
            "iha_hiz": 12.0,
            "iha_batarya": 90,
            "iha_otonom": 1,
            "iha_kilitlenme": 0,
            "hedef_merkez_X": 0,
            "hedef_merkez_Y": 0,
            "hedef_genislik": 0,
            "hedef_yukseklik": 0,
            "gps_saati": st,
        },
    )

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    if with_live_frame:
        img = np.full((480, 640, 3), (30, 80, 40), dtype=np.uint8)
        cv2.rectangle(img, (280, 210), (340, 240), (0, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        (art_dir / "live_hud_frame.jpg").write_bytes(bytes(buf))

    (art_dir / "live_mission_state.json").write_text(
        json.dumps(
            {
                "bt_branch": "VisualLockOnIBVS",
                "mission_phase": "STAGE_1_LOCKON",
                "target_team_id": 2,
                "lock_duration_s": 2.45,
                "lock_required_s": 4.15,
                "lock_valid": True,
                "recording_active": True,
            }
        ),
        encoding="utf-8",
    )

    def http_factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_app),
            base_url="http://mock-server",
            timeout=2.0,
        )

    gcs_app = create_gcs_app(
        mock_server_url="http://mock-server",
        artifacts_dir=art_dir,
        cam_snapshot_url="",
        enable_mavlink=False,
        http_client_factory=http_factory,
    )
    return TestClient(gcs_app), art_dir


def test_gcs_index_state_and_websocket(tmp_path: Path) -> None:
    client, _ = _make_mock_gcs_client(tmp_path, with_live_frame=False)

    idx = client.get("/")
    assert idx.status_code == 200
    assert "tactical-map" in idx.text
    assert "col-resizer" in idx.text
    assert "cam-height-resizer" in idx.text
    assert "openCameraModal" in idx.text
    assert "6 Rakip (7 İHA)" in idx.text
    assert "8 Rakip (9 İHA)" in idx.text
    assert "/video_feed" in idx.text
    assert "/static/app.js" in idx.text
    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200 and "/ws/telemetry" in js_res.text and "initPanelResizers" in js_res.text
    assert "setTooltipContent" in js_res.text and "lastHssRenderKey" in js_res.text and "activeIds.has(tid)" in js_res.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["mock_server_connected"] is True

    state = client.get("/api/state").json()
    assert state["connected"] is True
    assert len(state["geofence"]["polygon"]) == 4
    assert len(state["hss_zones"]) == 2
    assert state["ownship"]["takim_numarasi"] == 1
    assert state["ownship"]["min_hss_clearance_m"] > 0
    assert len(state["rivals"]) == 8
    r2 = next(r for r in state["rivals"] if int(r["takim_numarasi"]) == 2)
    assert r2["distance_to_ownship_m"] > 0
    assert state["mission"]["bt_branch"] == "VisualLockOnIBVS"
    assert state["mission"]["stale"] is False

    # WebSocket telemetry push
    with client.websocket_connect("/ws/telemetry") as ws:
        msg = ws.receive_json()
        assert msg["connected"] is True
        assert msg["ownship"]["takim_numarasi"] == 1


def test_gcs_snapshot_priority_and_commands(tmp_path: Path) -> None:
    # 1. Standby fallback when no live HUD image exists
    client_standby, _ = _make_mock_gcs_client(tmp_path, with_live_frame=False)
    snap0 = client_standby.get("/api/snapshot.jpg")
    assert snap0.status_code == 200
    assert snap0.headers["x-frame-source"] == "standby"
    arr0 = np.frombuffer(snap0.content, dtype=np.uint8)
    decoded0 = cv2.imdecode(arr0, cv2.IMREAD_COLOR)
    assert decoded0 is not None and decoded0.shape == (480, 640, 3)

    # 2. Live HUD frame priority + RAM cache resilience + command endpoints
    client_live, art_dir = _make_mock_gcs_client(tmp_path, with_live_frame=True)
    snap1 = client_live.get("/api/snapshot.jpg")
    assert snap1.status_code == 200
    assert snap1.headers["x-frame-source"] == "live_hud"

    # Transient disappearance of live_hud_frame.jpg should serve RAM cache instead of flashing archive/standby
    (art_dir / "live_hud_frame.jpg").unlink()
    snap_cached = client_live.get("/api/snapshot.jpg")
    assert snap_cached.status_code == 200
    assert snap_cached.headers["x-frame-source"] == "live_hud_cached"

    # Mission command queue file
    bad_cmd = client_live.post("/api/command/mission", json={"command": "INVALID_CMD"})
    assert bad_cmd.status_code == 400

    ok_cmd = client_live.post("/api/command/mission", json={"command": "KAMIKAZE"})
    assert ok_cmd.status_code == 200
    assert ok_cmd.json()["command"] == "KAMIKAZE"
    written = json.loads((art_dir / "gcs_command.json").read_text(encoding="utf-8"))
    assert written["command"] == "KAMIKAZE"

    # Toggle HSS zone 1 off -> active count drops to 1, AND zone 1 stays visible (inactive) in /api/state so it can be re-enabled!
    hss_resp = client_live.post("/api/command/hss", json={"zone_id": 1, "active": False})
    assert hss_resp.status_code == 200
    assert hss_resp.json()["server"]["active_count"] == 1
    st_after_off = client_live.get("/api/state").json()
    z_map = {int(z["id"]): z["active"] for z in st_after_off["hss_zones"]}
    assert z_map == {1: False, 2: True}
    hss_re_on = client_live.post("/api/command/hss", json={"zone_id": 1, "active": True})
    assert hss_re_on.status_code == 200 and hss_re_on.json()["server"]["active_count"] == 2

    # Reset match resets mock scoreboard
    rst = client_live.post("/api/command/reset")
    assert rst.status_code == 200
    assert rst.json()["status"] == "reset"


def test_gcs_control_center_system_and_video_endpoints(tmp_path: Path) -> None:
    class FakeProcessManager:
        def __init__(self) -> None:
            self.sim_started = False
            self.mission_started = False

        def get_status(self) -> dict:
            return {
                "environment": {"os": "Linux", "docker_available": True, "nvidia_docker": False, "gpu_mode": "CPU"},
                "containers": {"sim_running": self.sim_started, "mock_server_running": True, "headless": True, "rival_count": 4},
                "mission_process": {"running": self.mission_started, "exit_code": None, "mode": "competition", "rival_count": 4},
                "videos": [],
                "logs": ["[YKI] Ready"],
            }

        def start_sim(self, headless: bool, rival_count: int) -> dict:
            if rival_count not in (2, 4, 6, 8):
                raise ValueError("invalid rival count")
            self.sim_started = True
            return {"status": "started", "headless": headless, "rival_count": rival_count, "gpu_mode": "CPU"}

        def stop_sim(self) -> dict:
            self.sim_started = False
            self.mission_started = False
            return {"status": "stopped"}

        def start_mission(self, mode: str, rival_count: int, detector: str) -> dict:
            if mode not in ("competition", "demo"):
                raise ValueError("invalid mode")
            self.mission_started = True
            return {"status": "started", "mode": mode, "rival_count": rival_count, "detector": detector}

        def stop_mission(self) -> dict:
            self.mission_started = False
            return {"status": "stopped"}

    mock_app = create_mock_server_app()
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "sample.mp4").write_bytes(b"ftypmp42_dummy")

    gcs_app = create_gcs_app(
        mock_server_url="http://mock-server",
        artifacts_dir=art_dir,
        cam_snapshot_url="",
        enable_mavlink=False,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://mock-server"),
        process_manager=FakeProcessManager(),
    )
    client = TestClient(gcs_app)

    assert client.get("/api/system/status").json()["containers"]["sim_running"] is False
    assert client.post("/api/system/sim/start", json={"headless": False, "rival_count": 4}).status_code == 200
    assert client.get("/api/system/status").json()["containers"]["sim_running"] is True
    assert client.post("/api/system/mission/start", json={"mode": "competition", "rival_count": 4, "detector": "auto"}).status_code == 200
    assert client.get("/api/system/status").json()["mission_process"]["running"] is True
    assert client.post("/api/system/mission/stop").status_code == 200
    assert client.post("/api/system/sim/stop").status_code == 200

    # Video serving + traversal guard
    assert client.get("/api/artifacts/video/sample.mp4").status_code == 200
    assert client.get("/api/artifacts/video/..secret.mp4").status_code == 400
    assert client.get("/api/artifacts/video/not_mp4.txt").status_code == 400


def test_process_manager_native_windows_nvidia_detection(tmp_path: Path, monkeypatch) -> None:
    from src.gcs.process_manager import SimulationProcessManager, _CommandResult

    repo = tmp_path / "repo"
    (repo / "docker").mkdir(parents=True, exist_ok=True)
    (repo / "docker" / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (repo / "docker" / "docker-compose.nvidia.yml").write_text("services: {}\n", encoding="utf-8")
    (repo / "docker" / "docker-compose.wsl-nvidia.yml").write_text("services: {}\n", encoding="utf-8")

    monkeypatch.setattr("src.gcs.process_manager.platform.system", lambda: "Windows")
    monkeypatch.setattr("src.gcs.process_manager._find_docker_bin", lambda: "docker.exe")
    monkeypatch.setattr("src.gcs.process_manager._resolve_wsl_distro", lambda: None)
    monkeypatch.setattr(
        "src.gcs.process_manager.detect_hardware_accelerators",
        lambda: {"nvidia_gpu": True, "preferred_backend": "cuda"},
    )

    mgr = SimulationProcessManager(repo, tmp_path / "artifacts")
    assert mgr._use_native_docker is True

    monkeypatch.setattr(
        mgr,
        "_run_native_docker",
        lambda args, cwd=None, extra_env=None, timeout_s=45.0: _CommandResult(
            ok=True, returncode=0, stdout="Docker Desktop map[nvidia:{}]", stderr=""
        ),
    )

    env = mgr.detect_environment(force=True)
    assert env["docker_available"] is True
    assert env["nvidia_docker"] is True
    assert env["gpu_mode"] == "NVIDIA Hardware GL + CUDA"
    assert mgr._compose_args_list(env) == [
        "-f",
        "docker/docker-compose.yml",
        "-f",
        "docker/docker-compose.wsl-nvidia.yml",
    ]

    # Native Linux picks docker-compose.nvidia.yml instead of WSL override
    mgr.is_windows = False
    assert mgr._compose_args_list(env) == [
        "-f",
        "docker/docker-compose.yml",
        "-f",
        "docker/docker-compose.nvidia.yml",
    ]

    # Windows without WSL distro auto-switches GUI request to effective SIM_HEADLESS=1
    mgr.is_windows = True
    seen_env = {}

    def _capture_compose(args, cwd=None, extra_env=None, timeout_s=45.0):
        if extra_env:
            seen_env.update(extra_env)
        return _CommandResult(ok=True, returncode=0, stdout="started", stderr="")

    monkeypatch.setattr(mgr, "_run_native_docker", _capture_compose)
    res_start = mgr.start_sim(headless=False, rival_count=2)
    assert res_start["headless"] is True
    assert seen_env.get("SIM_HEADLESS") == "1"
