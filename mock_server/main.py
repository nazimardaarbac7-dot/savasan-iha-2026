"""FastAPI application implementing TEKNOFEST Savasan IHA Mock Judge Server."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional
import uuid

from fastapi import Cookie, FastAPI, Header, HTTPException, Response

from mock_server.models import (
    HssAdminUpdate,
    HssResponse,
    KamikazePayload,
    LockOnPayload,
    LoginRequest,
    QrCoordinateResponse,
    ServerTime,
    TelemetryIn,
    TelemetryResponse,
)
from mock_server.scorer import MatchScorer

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "arena_config.json"


def load_arena_config(config_path: Optional[Path] = None) -> dict:
    """Load shared competition arena geometry, coordinates, and team credentials."""
    path = config_path or Path(os.environ.get("ARENA_CONFIG_PATH", DEFAULT_CONFIG_PATH))
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def create_app(config_path: Optional[Path] = None, clock_fn=None) -> FastAPI:
    """Create FastAPI mock judge server instance."""
    arena_config = load_arena_config(config_path)
    scorer = MatchScorer(arena_config, clock_fn=clock_fn) if clock_fn else MatchScorer(arena_config)
    credentials: Dict[str, tuple[str, int]] = {
        t["kadi"]: (t["sifre"], int(t["takim_numarasi"]))
        for t in arena_config.get("teams", [])
    }
    sessions: Dict[str, int] = {}

    app = FastAPI(title="TEKNOFEST Savasan IHA Mock Judge Server", version="2026.1.0")
    app.state.scorer = scorer

    def resolve_team_id(
        session_id: Optional[str] = None,
        x_team_number: Optional[int] = None,
        fallback_team_id: Optional[int] = None,
    ) -> int:
        if session_id and session_id in sessions:
            return sessions[session_id]
        if x_team_number is not None:
            return int(x_team_number)
        if fallback_team_id is not None:
            return int(fallback_team_id)
        raise HTTPException(status_code=401, detail="Authentication required: call POST /api/giris first")

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "arena": arena_config.get("arena_name")}

    @app.post("/api/giris")
    def login(body: LoginRequest, response: Response) -> int:
        cred = credentials.get(body.kadi)
        if cred is None or cred[0] != body.sifre:
            raise HTTPException(status_code=400, detail="Gecersiz kullanici adi veya sifre")
        team_id = cred[1]
        token = uuid.uuid4().hex
        sessions[token] = team_id
        response.set_cookie(key="session_id", value=token, httponly=True)
        return team_id

    @app.post("/api/cikis")
    def logout(
        response: Response,
        session_id: Optional[str] = Cookie(default=None),
    ) -> dict:
        if session_id and session_id in sessions:
            sessions.pop(session_id, None)
        response.delete_cookie("session_id")
        return {"status": "logged_out"}

    @app.get("/api/sunucusaati", response_model=ServerTime)
    def get_server_time() -> ServerTime:
        return scorer.server_time()

    @app.post("/api/telemetri_gonder", response_model=TelemetryResponse)
    def post_telemetry(
        body: TelemetryIn,
        session_id: Optional[str] = Cookie(default=None),
        x_team_number: Optional[int] = Header(default=None),
    ) -> TelemetryResponse:
        # Allow authenticated cookie, header, or matching team number for local SITL bridge
        if session_id and session_id in sessions and sessions[session_id] != body.takim_numarasi:
            raise HTTPException(status_code=403, detail="Takim numarasi oturum ile uyusmuyor")
        if x_team_number is not None and x_team_number != body.takim_numarasi:
            raise HTTPException(status_code=403, detail="Takim numarasi baslik ile uyusmuyor")
        server_time, competitors = scorer.process_telemetry(body)
        return TelemetryResponse(sunucusaati=server_time, konumBilgileri=competitors)

    @app.post("/api/kilitlenme_bilgisi")
    def post_lockon(
        body: LockOnPayload,
        session_id: Optional[str] = Cookie(default=None),
        x_team_number: Optional[int] = Header(default=None),
    ) -> dict:
        team_id = resolve_team_id(session_id=session_id, x_team_number=x_team_number)
        return scorer.process_lockon(team_id, body)

    @app.post("/api/kamikaze_bilgisi")
    def post_kamikaze(
        body: KamikazePayload,
        session_id: Optional[str] = Cookie(default=None),
        x_team_number: Optional[int] = Header(default=None),
    ) -> dict:
        team_id = resolve_team_id(session_id=session_id, x_team_number=x_team_number)
        return scorer.process_kamikaze(team_id, body)

    @app.get("/api/qr_koordinati", response_model=QrCoordinateResponse)
    def get_qr_coordinate() -> QrCoordinateResponse:
        qr = arena_config["qr_target"]
        return QrCoordinateResponse(qrEnlem=qr["qrEnlem"], qrBoylam=qr["qrBoylam"])

    @app.get("/api/hss_koordinatlari", response_model=HssResponse)
    def get_hss_coordinates() -> HssResponse:
        active_zones = [z for z in scorer.hss_zones if z.active]
        return HssResponse(sunucusaati=scorer.server_time(), hss_koordinat_bilgileri=active_zones)

    @app.get("/api/arena_config")
    def get_arena_config() -> dict:
        return arena_config

    @app.get("/api/scoreboard")
    def get_scoreboard() -> dict:
        return scorer.scoreboard()

    @app.post("/api/admin/hss")
    def admin_update_hss(body: HssAdminUpdate) -> dict:
        scorer.update_hss(body.hss_zones)
        return {"active_count": sum(1 for z in scorer.hss_zones if z.active)}

    @app.post("/api/admin/reset")
    def admin_reset() -> dict:
        scorer.reset()
        return {"status": "reset"}

    return app


app = create_app()
