"""HTTP client for TEKNOFEST Savasan IHA competition / mock judge server."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import httpx


def datetime_to_server_dict(dt: datetime) -> Dict[str, int]:
    """Format a datetime into TEKNOFEST ServerTime dictionary."""
    return {
        "gun": dt.day,
        "saat": dt.hour,
        "dakika": dt.minute,
        "saniye": dt.second,
        "milisaniye": dt.microsecond // 1000,
    }


class CompetitionServerClient:
    """Thread-safe wrapper around TEKNOFEST Savasan IHA REST API endpoints."""

    def __init__(
        self,
        base_url: str = "http://mock-server:8000",
        kadi: str = "takim1",
        sifre: str = "sifre1",
        team_id: int = 1,
        timeout_s: float = 3.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.kadi = kadi
        self.sifre = sifre
        self.team_id = team_id
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s)
        self._logged_in = False
        self._clock_offset = timedelta(0)

    def close(self) -> None:
        self._client.close()

    def login(self) -> int:
        resp = self._client.post("/api/giris", json={"kadi": self.kadi, "sifre": self.sifre})
        resp.raise_for_status()
        self.team_id = int(resp.json())
        self._logged_in = True
        return self.team_id

    def ensure_login(self) -> int:
        if not self._logged_in:
            return self.login()
        return self.team_id

    def logout(self) -> None:
        self._client.post("/api/cikis")
        self._logged_in = False

    def get_server_time(self) -> Dict[str, int]:
        resp = self._client.get("/api/sunucusaati")
        resp.raise_for_status()
        st = resp.json()
        self._update_clock_offset(st)
        return st

    def _update_clock_offset(self, st: Dict[str, int]) -> None:
        local_now = datetime.now(timezone.utc)
        try:
            day = int(st["gun"])
            hour = int(st["saat"])
            minute = int(st["dakika"])
            second = int(st["saniye"])
            micro = int(st["milisaniye"]) * 1000
        except Exception:
            return

        # Resolve day-of-month across previous, current, and next calendar months
        # so UTC month rollovers (e.g. 31st 23:59:59 -> 1st 00:00:00) never jump by ~30 days.
        candidates = []
        for delta_m in (-1, 0, 1):
            y = local_now.year
            m = local_now.month + delta_m
            if m < 1:
                y -= 1
                m = 12
            elif m > 12:
                y += 1
                m = 1
            try:
                candidates.append(datetime(y, m, day, hour, minute, second, micro, tzinfo=timezone.utc))
            except ValueError:
                continue

        if not candidates:
            return
        best = min(candidates, key=lambda dt: abs((dt - local_now).total_seconds()))
        offset = best - local_now
        if abs(offset.total_seconds()) <= 86400.0:
            self._clock_offset = offset

    def estimated_server_datetime(self) -> datetime:
        return datetime.now(timezone.utc) + self._clock_offset

    def estimated_server_time_dict(self) -> Dict[str, int]:
        return datetime_to_server_dict(self.estimated_server_datetime())

    def send_telemetry(
        self,
        lat: float,
        lon: float,
        alt_agl: float,
        pitch_deg: float,
        heading_deg: float,
        roll_deg: float,
        speed_mps: float,
        battery_pct: int = 100,
        autonomous: int = 1,
        lockon_active: int = 0,
        target_cx: int = 0,
        target_cy: int = 0,
        target_w: int = 0,
        target_h: int = 0,
    ) -> Dict[str, Any]:
        self.ensure_login()
        payload = {
            "takim_numarasi": self.team_id,
            "iha_enlem": float(lat),
            "iha_boylam": float(lon),
            "iha_irtifa": float(alt_agl),
            "iha_dikilme": float(pitch_deg),
            "iha_yonelme": float(heading_deg),
            "iha_yatis": float(roll_deg),
            "iha_hiz": float(speed_mps),
            "iha_batarya": int(max(0, min(100, battery_pct))),
            "iha_otonom": int(autonomous),
            "iha_kilitlenme": int(lockon_active),
            "hedef_merkez_X": int(target_cx),
            "hedef_merkez_Y": int(target_cy),
            "hedef_genislik": int(target_w),
            "hedef_yukseklik": int(target_h),
            "gps_saati": self.estimated_server_time_dict(),
        }
        resp = self._client.post("/api/telemetri_gonder", json=payload)
        resp.raise_for_status()
        data = resp.json()
        if "sunucusaati" in data:
            self._update_clock_offset(data["sunucusaati"])
        return data

    def send_lockon(
        self,
        start_time: Dict[str, int],
        end_time: Dict[str, int],
        autonomous: int = 1,
        target_team_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        self.ensure_login()
        body: Dict[str, Any] = {
            "kilitlenmeBaslangicZamani": start_time,
            "kilitlenmeBitisZamani": end_time,
            "otonom_kilitlenme": int(autonomous),
        }
        if target_team_id is not None:
            body["kilitlenilen_takim_numarasi"] = int(target_team_id)
        resp = self._client.post("/api/kilitlenme_bilgisi", json=body)
        resp.raise_for_status()
        return resp.json()

    def send_kamikaze(
        self,
        start_time: Dict[str, int],
        end_time: Dict[str, int],
        qr_text: str,
    ) -> Dict[str, Any]:
        self.ensure_login()
        resp = self._client.post(
            "/api/kamikaze_bilgisi",
            json={
                "kamikazeBaslangicZamani": start_time,
                "kamikazeBitisZamani": end_time,
                "qrMetni": qr_text,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def get_qr_coordinate(self) -> Dict[str, float]:
        resp = self._client.get("/api/qr_koordinati")
        resp.raise_for_status()
        return resp.json()

    def get_hss_zones(self) -> List[Dict[str, Any]]:
        resp = self._client.get("/api/hss_koordinatlari")
        resp.raise_for_status()
        return resp.json().get("hss_koordinat_bilgileri", [])

    def get_arena_config(self) -> Dict[str, Any]:
        resp = self._client.get("/api/arena_config")
        resp.raise_for_status()
        return resp.json()

    def get_scoreboard(self) -> Dict[str, Any]:
        resp = self._client.get("/api/scoreboard")
        resp.raise_for_status()
        return resp.json()

    def admin_reset(self) -> Dict[str, Any]:
        resp = self._client.post("/api/admin/reset")
        resp.raise_for_status()
        return resp.json()

    def admin_update_hss(self, hss_zones: List[Dict[str, Any]]) -> Dict[str, Any]:
        resp = self._client.post("/api/admin/hss", json={"hss_zones": hss_zones})
        resp.raise_for_status()
        return resp.json()
