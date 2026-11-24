"""MAVLink-to-TEKNOFEST Mock Judge Server 1 Hz telemetry bridge for multi-SITL."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
import time
from typing import Dict, Optional

import httpx
from pymavlink import mavutil

AUTONOMOUS_PLANE_MODES = {10, 11, 12, 13, 14, 15}  # AUTO, RTL, LOITER, TAKEOFF, AVOID_ADSB, GUIDED


class PlaneTelemetryReader(threading.Thread):
    """Maintains a live pymavlink connection to one ArduPlane SITL instance."""

    def __init__(self, team_id: int, endpoint: str) -> None:
        super().__init__(daemon=True, name=f"mav-team-{team_id}")
        self.team_id = team_id
        self.endpoint = endpoint
        self.lock = threading.Lock()
        self.connected = False
        self.state: Dict[str, float] = {
            "lat": 0.0,
            "lon": 0.0,
            "alt_agl": 0.0,
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
            "heading_deg": 0.0,
            "speed_mps": 0.0,
            "battery_pct": 100,
            "autonomous": 0,
        }

    def run(self) -> None:
        while True:
            conn = None
            try:
                conn = mavutil.mavlink_connection(self.endpoint, autoreconnect=True)
                conn.wait_heartbeat(timeout=10)
                self.connected = True
                # Request streams at 5 Hz
                conn.mav.request_data_stream_send(
                    conn.target_system,
                    conn.target_component,
                    mavutil.mavlink.MAV_DATA_STREAM_ALL,
                    5,
                    1,
                )
                while True:
                    msg = conn.recv_match(
                        type=["HEARTBEAT", "GLOBAL_POSITION_INT", "ATTITUDE", "VFR_HUD", "SYS_STATUS"],
                        blocking=True,
                        timeout=3.0,
                    )
                    if msg is None:
                        continue
                    mtype = msg.get_type()
                    with self.lock:
                        if mtype == "HEARTBEAT" and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                            self.state["autonomous"] = 1 if int(msg.custom_mode) in AUTONOMOUS_PLANE_MODES else 0
                        elif mtype == "GLOBAL_POSITION_INT":
                            self.state["lat"] = msg.lat / 1e7
                            self.state["lon"] = msg.lon / 1e7
                            self.state["alt_agl"] = round(msg.relative_alt / 1000.0, 2)
                            if msg.hdg != 65535:
                                self.state["heading_deg"] = round(msg.hdg / 100.0, 2)
                        elif mtype == "ATTITUDE":
                            self.state["pitch_deg"] = round(math.degrees(msg.pitch), 2)
                            self.state["roll_deg"] = round(math.degrees(msg.roll), 2)
                        elif mtype == "VFR_HUD":
                            self.state["speed_mps"] = round(float(msg.groundspeed or msg.airspeed), 2)
                        elif mtype == "SYS_STATUS":
                            bat = int(msg.battery_remaining)
                            self.state["battery_pct"] = bat if 0 <= bat <= 100 else 100
            except Exception as exc:
                self.connected = False
                print(f"[bridge] team={self.team_id} ({self.endpoint}) reconnecting after: {exc}", flush=True)
                time.sleep(2.0)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def snapshot(self) -> Optional[Dict[str, float]]:
        with self.lock:
            if self.state["lat"] == 0.0 and self.state["lon"] == 0.0:
                return None
            return dict(self.state)


def utc_server_time_dict() -> dict:
    dt = datetime.now(timezone.utc)
    return {
        "gun": dt.day,
        "saat": dt.hour,
        "dakika": dt.minute,
        "saniye": dt.second,
        "milisaniye": dt.microsecond // 1000,
    }


def _mission_runner_owns_ownship_telemetry(state_path: Path, fresh_s: float = 2.5) -> bool:
    """Return True while mission_runner is actively publishing Team #1 telemetry with live lock-on state."""
    try:
        if not state_path.exists():
            return False
        age_s = time.time() - state_path.stat().st_mtime
        if age_s > fresh_s:
            return False
        data = json.loads(state_path.read_text(encoding="utf-8"))
        phase = str(data.get("mission_phase", "")).upper()
        return phase not in ("", "IDLE", "TAKEOFF", "COMPLETED")
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream multi-plane SITL telemetry to mock judge server.")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Mock server base URL")
    parser.add_argument("--config", default="/workspace/mock_server/arena_config.json", help="Arena config JSON")
    parser.add_argument("--base-port", type=int, default=5762, help="MAVLink TCP base port for instance 0")
    parser.add_argument("--port-step", type=int, default=10, help="Port offset per SITL instance")
    parser.add_argument("--rate-hz", type=float, default=1.0, help="Telemetry publish rate in Hz (1..2)")
    parser.add_argument("--max-teams", type=int, default=0, help="Max teams from config to bridge (0=all)")
    parser.add_argument(
        "--live-state-file",
        default="/workspace/sim/artifacts/live_mission_state.json",
        help="Path to mission_runner live state file for ownship telemetry handoff",
    )
    parser.add_argument("--ownship-team-id", type=int, default=1, help="Ownship team ID handed off to mission_runner")
    args = parser.parse_args()
    live_state_path = Path(args.live_state_file)

    with Path(args.config).open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    active_teams = cfg["teams"][: args.max_teams] if args.max_teams > 0 else cfg["teams"]
    readers: Dict[int, PlaneTelemetryReader] = {}
    clients: Dict[int, httpx.Client] = {}

    for team in active_teams:
        tid = int(team["takim_numarasi"])
        inst = int(team["sitl_instance"])
        port = args.base_port + inst * args.port_step
        reader = PlaneTelemetryReader(tid, f"tcp:127.0.0.1:{port}")
        reader.start()
        readers[tid] = reader
        clients[tid] = httpx.Client(base_url=args.server, timeout=2.0)

    logged_in: Dict[int, bool] = {tid: False for tid in readers}
    period = 1.0 / max(0.5, min(2.0, args.rate_hz))

    while True:
        loop_start = time.monotonic()
        runner_active = _mission_runner_owns_ownship_telemetry(live_state_path)
        for team in active_teams:
            tid = int(team["takim_numarasi"])
            if tid == args.ownship_team_id and runner_active:
                continue
            client = clients[tid]
            if not logged_in[tid]:
                try:
                    r = client.post("/api/giris", json={"kadi": team["kadi"], "sifre": team["sifre"]})
                    if r.status_code == 200:
                        logged_in[tid] = True
                        print(f"[bridge] logged in team={tid}", flush=True)
                except Exception:
                    continue

            snap = readers[tid].snapshot()
            if snap is None:
                continue

            payload = {
                "takim_numarasi": tid,
                "iha_enlem": snap["lat"],
                "iha_boylam": snap["lon"],
                "iha_irtifa": snap["alt_agl"],
                "iha_dikilme": snap["pitch_deg"],
                "iha_yonelme": snap["heading_deg"],
                "iha_yatis": snap["roll_deg"],
                "iha_hiz": snap["speed_mps"],
                "iha_batarya": int(snap["battery_pct"]),
                "iha_otonom": int(snap["autonomous"]),
                "iha_kilitlenme": 0,
                "hedef_merkez_X": 0,
                "hedef_merkez_Y": 0,
                "hedef_genislik": 0,
                "hedef_yukseklik": 0,
                "gps_saati": utc_server_time_dict(),
            }
            try:
                resp = client.post("/api/telemetri_gonder", json=payload)
                if resp.status_code >= 400:
                    logged_in[tid] = False
            except Exception:
                pass

        elapsed = time.monotonic() - loop_start
        if elapsed < period:
            time.sleep(period - elapsed)


if __name__ == "__main__":
    main()
