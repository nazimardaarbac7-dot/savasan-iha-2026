"""FastAPI + WebSocket + MJPEG Web Ground Control Station for TEKNOFEST Savasan IHA."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
import numpy as np
from pydantic import BaseModel

from src.common.geo import Origin, haversine_m, wgs84_to_enu
from src.gcs.process_manager import SimulationProcessManager

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_ARTIFACTS_DIR = ROOT_DIR / "sim" / "artifacts"
DEFAULT_ARENA_CFG_PATH = ROOT_DIR / "mock_server" / "arena_config.json"

ALLOWED_COMMANDS = {"AUTO_MISSION", "PURSUIT", "KAMIKAZE", "PATROL", "LAND", "RTL"}
MAVLINK_MODE_MAP = {
    "RTL": "RTL",
    "PATROL": "AUTO",
    "AUTO_MISSION": "GUIDED",
    "PURSUIT": "GUIDED",
    "KAMIKAZE": "GUIDED",
}


class MissionCommandRequest(BaseModel):
    """Operator mission command payload from the Web GCS."""

    command: str
    notes: Optional[str] = None


class HssToggleRequest(BaseModel):
    """Toggle active state of an HSS exclusion zone."""

    zone_id: int
    active: bool


class SimStartRequest(BaseModel):
    """Start 3B Gazebo / Headless simulation container stack."""

    headless: bool = False
    rival_count: int = 2


class MissionStartRequest(BaseModel):
    """Launch autonomous mission runner inside simulation container."""

    mode: str = "competition"
    rival_count: int = 2
    detector: str = "auto"


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    for attempt in range(4):
        try:
            os.replace(tmp, path)
            return
        except (PermissionError, OSError):
            if attempt < 3:
                time.sleep(0.005)
    # Fall back to direct write if Windows/WSL2 file reader transiently locks target.
    try:
        path.write_text(payload, encoding="utf-8")
    except OSError:
        pass
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def _compute_hss_clearance_m(
    lat: float,
    lon: float,
    hss_zones: List[Dict[str, Any]],
) -> Optional[float]:
    active_dists = [
        haversine_m(lat, lon, float(z["hssEnlem"]), float(z["hssBoylam"])) - float(z["hssYaricap"])
        for z in hss_zones
        if z.get("active", True)
    ]
    if not active_dists:
        return None
    return round(min(active_dists), 2)


def _load_fallback_arena_config() -> Dict[str, Any]:
    if DEFAULT_ARENA_CFG_PATH.exists():
        try:
            return json.loads(DEFAULT_ARENA_CFG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "arena_name": "TEKNOFEST_SAVASAN_IHA_SIIRT_SIM",
        "origin": {"lat": 37.9776, "lon": 41.8417, "alt": 610.0},
        "geofence": {"min_alt_m": 30.0, "max_alt_m": 250.0, "polygon": []},
        "qr_target": {"qrEnlem": 37.97868, "qrBoylam": 41.843755},
        "hss_zones": [],
        "teams": [],
    }


def _synthesize_standby_jpeg(status_text: str = "NOSE CAMERA STANDBY") -> bytes:
    canvas = np.full((480, 640, 3), (20, 14, 10), dtype=np.uint8)
    for y in range(40, 480, 40):
        cv2.line(canvas, (0, y), (640, y), (38, 28, 20), 1)
    for x in range(40, 640, 40):
        cv2.line(canvas, (x, 0), (x, 480), (38, 28, 20), 1)
    # TEKNOFEST A_V rectangle (25..75% W, 10..90% H)
    cv2.rectangle(canvas, (160, 48), (480, 432), (0, 210, 255), 2)
    cv2.line(canvas, (305, 240), (335, 240), (0, 210, 255), 1)
    cv2.line(canvas, (320, 225), (320, 255), (0, 210, 255), 1)
    cv2.putText(canvas, "TEKNOFEST 2026 SAVASAN IHA // HUD", (142, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 215, 160), 2)
    cv2.putText(canvas, status_text, (195, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 215, 255), 2)
    cv2.putText(canvas, "Waiting for live stream or capture frame", (152, 272), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 180, 195), 1)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return bytes(buf) if ok else b""


class _FrameResolver:
    """Resolve freshest JPEG frame across live HUD artifact, HTTP cam bridge, and saved proofs."""

    def __init__(
        self,
        artifacts_dir: Path,
        cam_snapshot_url: Optional[str],
        http_client_factory: Callable[[], httpx.AsyncClient],
        use_persistent_cam_client: bool = False,
        cam_timeout_s: float = 1.4,
        live_cache_ttl_s: float = 6.0,
    ) -> None:
        self.artifacts_dir = artifacts_dir
        self.cam_snapshot_url = cam_snapshot_url
        self._http_client_factory = http_client_factory
        self._use_persistent_cam_client = use_persistent_cam_client
        self._cam_timeout_s = cam_timeout_s
        self._live_cache_ttl_s = live_cache_ttl_s
        self._cam_client: Optional[httpx.AsyncClient] = None
        self._last_live_bytes: Optional[bytes] = None
        self._last_live_source: str = ""
        self._last_live_mono: float = 0.0
        self._standby_bytes = _synthesize_standby_jpeg()

    def _get_cam_client(self) -> httpx.AsyncClient:
        if self._cam_client is None or self._cam_client.is_closed:
            self._cam_client = httpx.AsyncClient(
                timeout=self._cam_timeout_s,
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            )
        return self._cam_client

    async def aclose(self) -> None:
        if self._cam_client is not None and not self._cam_client.is_closed:
            await self._cam_client.aclose()
        self._cam_client = None

    def _stamp_badge(self, raw_bytes: bytes, badge: str) -> bytes:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return raw_bytes
        cv2.rectangle(img, (10, 444), (310, 472), (15, 18, 28), -1)
        cv2.putText(img, badge, (18, 463), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return bytes(buf) if ok else raw_bytes

    def _cache_live(self, data: bytes, source: str) -> Tuple[bytes, str]:
        self._last_live_bytes = data
        self._last_live_source = source
        self._last_live_mono = time.monotonic()
        return data, source

    async def get_latest_jpeg(self) -> Tuple[bytes, str]:
        live_hud = self.artifacts_dir / "live_hud_frame.jpg"
        try:
            if live_hud.exists() and (time.time() - live_hud.stat().st_mtime) <= 3.5:
                data = live_hud.read_bytes()
                if len(data) > 512:
                    return self._cache_live(data, "live_hud")
        except OSError:
            pass

        if self.cam_snapshot_url:
            try:
                if self._use_persistent_cam_client:
                    resp = await self._get_cam_client().get(self.cam_snapshot_url, timeout=self._cam_timeout_s)
                else:
                    async with self._http_client_factory() as client:
                        resp = await client.get(self.cam_snapshot_url, timeout=self._cam_timeout_s)
                if resp.status_code == 200 and len(resp.content) > 512:
                    return self._cache_live(resp.content, "cam_bridge")
            except Exception:
                pass

        if (
            self._last_live_bytes is not None
            and (time.monotonic() - self._last_live_mono) <= self._live_cache_ttl_s
        ):
            return self._last_live_bytes, f"{self._last_live_source}_cached"

        for candidate in (
            "competition_match_eval_last.jpg",
            "e2e_lockon_frame.jpg",
            "phase4_lockon_frame.jpg",
            "e2e_kamikaze_qr.jpg",
            "phase4_kamikaze_qr.jpg",
        ):
            p = self.artifacts_dir / candidate
            try:
                if p.exists() and p.stat().st_size > 512:
                    return self._stamp_badge(p.read_bytes(), f"ARCHIVE // {candidate}"), "archive"
            except OSError:
                continue

        return self._standby_bytes, "standby"


def _send_mavlink_mode_sync(mavlink_url: str, mode_name: str) -> bool:
    from src.flight_core.mavlink_client import ArduPlaneClient

    client = ArduPlaneClient(mavlink_url)
    try:
        client.connect(timeout_s=3.5)
        return bool(client.set_mode(mode_name, timeout_s=3.0))
    finally:
        client.close()


def create_app(
    mock_server_url: Optional[str] = None,
    artifacts_dir: Optional[Path] = None,
    cam_snapshot_url: Optional[str] = None,
    mavlink_url: Optional[str] = None,
    enable_mavlink: Optional[bool] = None,
    http_client_factory: Optional[Callable[[], httpx.AsyncClient]] = None,
    process_manager: Optional[Any] = None,
) -> FastAPI:
    """Create the FastAPI Web GCS application."""
    srv_url = (mock_server_url or os.environ.get("MOCK_SERVER_URL", "http://127.0.0.1:8000")).rstrip("/")
    art_dir = Path(artifacts_dir or os.environ.get("ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR)))
    cam_url = (
        cam_snapshot_url
        if cam_snapshot_url is not None
        else os.environ.get("CAM_SNAPSHOT_URL", "http://127.0.0.1:8081/snapshot.jpg")
    )
    mav_url = mavlink_url or os.environ.get("MAVLINK_URL", "tcp:127.0.0.1:5763")
    if enable_mavlink is None:
        enable_mavlink = os.environ.get("GCS_ENABLE_MAVLINK", "0").strip() in ("1", "true", "True")

    def default_client_factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=srv_url, timeout=1.5)

    client_factory = http_client_factory or default_client_factory
    fallback_cfg = _load_fallback_arena_config()
    frame_resolver = _FrameResolver(
        art_dir,
        cam_url or None,
        client_factory,
        use_persistent_cam_client=(http_client_factory is None),
    )
    proc_mgr = process_manager or SimulationProcessManager(ROOT_DIR, art_dir)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if sys.platform == "win32":
            loop = asyncio.get_running_loop()
            prev_handler = loop.get_exception_handler()

            def _win_quiet_handler(lp: asyncio.AbstractEventLoop, context: Dict[str, Any]) -> None:
                exc = context.get("exception")
                if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
                    return
                if prev_handler is not None:
                    prev_handler(lp, context)
                else:
                    lp.default_exception_handler(context)

            loop.set_exception_handler(_win_quiet_handler)
        try:
            yield
        finally:
            await frame_resolver.aclose()

    app = FastAPI(title="TEKNOFEST Savasan IHA Web GCS", version="2026.1.0", lifespan=_lifespan)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    state_cache: Dict[str, Any] = {
        "arena_config": fallback_cfg,
        "last_connected": False,
        "last_error": None,
    }

    async def build_gcs_state() -> Dict[str, Any]:
        arena_cfg = state_cache["arena_config"]
        scoreboard: Dict[str, Any] = {}
        server_time: Dict[str, int] = {}
        qr_target: Dict[str, Any] = arena_cfg.get("qr_target", {})
        hss_zones: List[Dict[str, Any]] = list(arena_cfg.get("hss_zones", []))
        connected = False

        try:
            async with client_factory() as client:
                sb_task = client.get("/api/scoreboard")
                cfg_task = client.get("/api/arena_config")
                hss_task = client.get("/api/hss_koordinatlari")
                qr_task = client.get("/api/qr_koordinati")
                sb_resp, cfg_resp, hss_resp, qr_resp = await asyncio.gather(
                    sb_task, cfg_task, hss_task, qr_task, return_exceptions=True
                )

            if isinstance(cfg_resp, httpx.Response) and cfg_resp.status_code == 200:
                arena_cfg = cfg_resp.json()
                state_cache["arena_config"] = arena_cfg

            if isinstance(sb_resp, httpx.Response) and sb_resp.status_code == 200:
                scoreboard = sb_resp.json()
                server_time = scoreboard.get("sunucusaati", {})
                connected = True
                state_cache["last_error"] = None

            if scoreboard.get("hss_zones"):
                hss_zones = scoreboard["hss_zones"]
            elif isinstance(hss_resp, httpx.Response) and hss_resp.status_code == 200:
                hss_zones = hss_resp.json().get("hss_koordinat_bilgileri", hss_zones)

            if isinstance(qr_resp, httpx.Response) and qr_resp.status_code == 200:
                qr_data = qr_resp.json()
                qr_target = {**qr_target, **qr_data}
        except Exception as exc:
            state_cache["last_error"] = str(exc)

        state_cache["last_connected"] = connected
        origin_d = arena_cfg.get("origin", {"lat": 37.9776, "lon": 41.8417, "alt": 610.0})
        origin = Origin(float(origin_d["lat"]), float(origin_d["lon"]), float(origin_d.get("alt", 0.0)))

        teams = scoreboard.get("teams", [])
        ownship: Optional[Dict[str, Any]] = None
        rivals: List[Dict[str, Any]] = []
        own_xy: Optional[Tuple[float, float, float]] = None

        enriched_teams: List[Dict[str, Any]] = []
        for t in teams:
            t_copy = dict(t)
            tel = t_copy.get("last_telemetry")
            if tel:
                clearance = _compute_hss_clearance_m(float(tel["iha_enlem"]), float(tel["iha_boylam"]), hss_zones)
                t_copy["min_hss_clearance_m"] = clearance
                if int(t_copy["takim_numarasi"]) == 1:
                    oe, on, _ = wgs84_to_enu(float(tel["iha_enlem"]), float(tel["iha_boylam"]), origin.alt, origin)
                    own_xy = (oe, on, float(tel["iha_irtifa"]))
            enriched_teams.append(t_copy)

        for t_copy in enriched_teams:
            if int(t_copy["takim_numarasi"]) == 1:
                ownship = t_copy
            else:
                tel = t_copy.get("last_telemetry")
                if tel and own_xy is not None:
                    re, rn, _ = wgs84_to_enu(float(tel["iha_enlem"]), float(tel["iha_boylam"]), origin.alt, origin)
                    t_copy["distance_to_ownship_m"] = round(
                        math.hypot(re - own_xy[0], rn - own_xy[1]),
                        1,
                    )
                rivals.append(t_copy)

        mission_state: Dict[str, Any] = {
            "bt_branch": "Standby",
            "mission_phase": "IDLE",
            "target_team_id": None,
            "lock_duration_s": 0.0,
            "lock_required_s": 4.15,
            "lock_valid": False,
            "kamikaze_phase": "IDLE",
            "kamikaze_qr_text": None,
            "recording_active": False,
            "stale": True,
        }
        state_file = art_dir / "live_mission_state.json"
        if state_file.exists():
            try:
                loaded = json.loads(state_file.read_text(encoding="utf-8"))
                age_s = time.time() - state_file.stat().st_mtime
                mission_state.update(loaded)
                mission_state["stale"] = age_s > 15.0
                mission_state["state_age_s"] = round(age_s, 1)
            except Exception:
                pass

        return {
            "connected": connected,
            "error": state_cache["last_error"],
            "arena_name": scoreboard.get("arena_name", arena_cfg.get("arena_name")),
            "server_time": server_time,
            "origin": origin_d,
            "geofence": arena_cfg.get("geofence", {}),
            "hss_zones": hss_zones,
            "qr_target": qr_target,
            "teams": enriched_teams,
            "ownship": ownship,
            "rivals": rivals,
            "mission": mission_state,
        }

    app.state.build_gcs_state = build_gcs_state

    @app.get("/")
    def index() -> Response:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return JSONResponse({"error": "Frontend assets missing"}, status_code=404)
        return FileResponse(index_file)

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        st = await build_gcs_state()
        return {
            "status": "ok",
            "mock_server_connected": st["connected"],
            "arena_name": st["arena_name"],
            "teams_count": len(st["teams"]),
        }

    @app.get("/api/state")
    async def get_state() -> Dict[str, Any]:
        return await build_gcs_state()

    @app.get("/api/snapshot.jpg")
    async def get_snapshot() -> Response:
        jpg, source = await frame_resolver.get_latest_jpeg()
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store", "X-Frame-Source": source},
        )

    @app.get("/video_feed")
    async def video_feed() -> StreamingResponse:
        async def _mjpeg_gen():
            while True:
                jpg, _ = await frame_resolver.get_latest_jpeg()
                if jpg:
                    header = (
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    yield header + jpg + b"\r\n"
                await asyncio.sleep(0.08)

        return StreamingResponse(
            _mjpeg_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws/telemetry")
    async def telemetry_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                payload = await build_gcs_state()
                await websocket.send_json(payload)
                await asyncio.sleep(0.25)
        except WebSocketDisconnect:
            return
        except Exception:
            with suppress(Exception):
                await websocket.close()

    @app.post("/api/command/mission")
    async def command_mission(req: MissionCommandRequest) -> Dict[str, Any]:
        cmd = req.command.strip().upper()
        if cmd not in ALLOWED_COMMANDS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported mission command '{cmd}'. Allowed: {sorted(ALLOWED_COMMANDS)}",
            )
        record = {
            "command_id": int(time.time() * 1000),
            "command": cmd,
            "notes": req.notes,
            "issued_at_unix": round(time.time(), 3),
        }
        cmd_file = art_dir / "gcs_command.json"
        _atomic_write_json(cmd_file, record)

        mav_sent = False
        if enable_mavlink and cmd in MAVLINK_MODE_MAP:
            with suppress(Exception):
                mav_sent = await asyncio.to_thread(_send_mavlink_mode_sync, mav_url, MAVLINK_MODE_MAP[cmd])

        return {"status": "queued", "command": cmd, "mavlink_mode_applied": mav_sent, "record": record}

    @app.post("/api/command/hss")
    async def command_hss(req: HssToggleRequest) -> Dict[str, Any]:
        try:
            async with client_factory() as client:
                cur_cfg_resp = await client.get("/api/arena_config")
                cur_sb_resp = await client.get("/api/scoreboard")
                zones = []
                if cur_sb_resp.status_code == 200:
                    zones = list(cur_sb_resp.json().get("hss_zones", []))
                if not zones and cur_cfg_resp.status_code == 200:
                    zones = list(cur_cfg_resp.json().get("hss_zones", []))
                if not zones:
                    raise HTTPException(status_code=404, detail="No HSS zones available")
                updated = False
                for z in zones:
                    if int(z["id"]) == int(req.zone_id):
                        z["active"] = bool(req.active)
                        updated = True
                if not updated:
                    raise HTTPException(status_code=404, detail=f"HSS zone {req.zone_id} not found")
                post_resp = await client.post("/api/admin/hss", json={"hss_zones": zones})
                post_resp.raise_for_status()
                return {"status": "updated", "zone_id": req.zone_id, "active": req.active, "server": post_resp.json()}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Mock server error: {exc}") from exc

    @app.post("/api/command/reset")
    async def command_reset() -> Dict[str, Any]:
        try:
            async with client_factory() as client:
                resp = await client.post("/api/admin/reset")
                resp.raise_for_status()
                return {"status": "reset", "server": resp.json()}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Mock server reset failed: {exc}") from exc

    @app.get("/api/system/status")
    async def system_status() -> Dict[str, Any]:
        return await asyncio.to_thread(proc_mgr.get_status)

    @app.post("/api/system/sim/start")
    async def system_sim_start(req: SimStartRequest) -> Dict[str, Any]:
        try:
            return await asyncio.to_thread(proc_mgr.start_sim, req.headless, req.rival_count)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/system/sim/stop")
    async def system_sim_stop() -> Dict[str, Any]:
        try:
            return await asyncio.to_thread(proc_mgr.stop_sim)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/system/mission/start")
    async def system_mission_start(req: MissionStartRequest) -> Dict[str, Any]:
        try:
            return await asyncio.to_thread(proc_mgr.start_mission, req.mode, req.rival_count, req.detector)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/system/mission/stop")
    async def system_mission_stop() -> Dict[str, Any]:
        try:
            return await asyncio.to_thread(proc_mgr.stop_mission)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/artifacts/video/{filename}")
    def get_artifact_video(filename: str) -> Response:
        if "/" in filename or "\\" in filename or ".." in filename or not filename.lower().endswith(".mp4"):
            raise HTTPException(status_code=400, detail="Invalid MP4 artifact filename")
        target = (art_dir / filename).resolve()
        if target.parent != art_dir.resolve() or not target.exists():
            raise HTTPException(status_code=404, detail="Video artifact not found")
        return FileResponse(target, media_type="video/mp4", filename=filename)

    return app


app = create_app()
