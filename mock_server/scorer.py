"""TEKNOFEST 2026 Savasan IHA scoring, geofence, HSS, and match-state engine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Callable, Deque, Dict, List, Optional, Tuple

from mock_server.models import (
    CompetitorTelemetry,
    HssZone,
    KamikazePayload,
    LockOnPayload,
    ServerTime,
    TelemetryIn,
)


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


def datetime_to_server_time(dt: datetime) -> ServerTime:
    """Convert a datetime to TEKNOFEST ServerTime with millisecond precision."""
    return ServerTime(
        gun=dt.day,
        saat=dt.hour,
        dakika=dt.minute,
        saniye=dt.second,
        milisaniye=dt.microsecond // 1000,
    )


def server_time_to_ms(st: ServerTime) -> int:
    """Convert ServerTime into milliseconds within the month (day-aware)."""
    return (
        ((st.gun * 24 + st.saat) * 60 + st.dakika) * 60 + st.saniye
    ) * 1000 + st.milisaniye


def resolve_server_time_dt(st: ServerTime, ref_dt: datetime) -> datetime:
    """Resolve a day-of-month ServerTime to the nearest UTC datetime around ref_dt (month-rollover safe)."""
    candidates: List[datetime] = []
    for delta_m in (-1, 0, 1):
        y = ref_dt.year
        m = ref_dt.month + delta_m
        if m < 1:
            y -= 1
            m = 12
        elif m > 12:
            y += 1
            m = 1
        try:
            candidates.append(
                datetime(y, m, st.gun, st.saat, st.dakika, st.saniye, st.milisaniye * 1000, tzinfo=timezone.utc)
            )
        except ValueError:
            continue
    if not candidates:
        return ref_dt
    return min(candidates, key=lambda dt: abs((dt - ref_dt).total_seconds()))


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle horizontal distance in meters between two WGS84 points."""
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def point_in_polygon(lat: float, lon: float, polygon: List[Dict[str, float]]) -> bool:
    """Ray-casting check whether (lat, lon) lies inside the competition geofence polygon."""
    inside = False
    n = len(polygon)
    if n < 3:
        return True
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i]["lat"], polygon[i]["lon"]
        yj, xj = polygon[j]["lat"], polygon[j]["lon"]
        intersect = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


@dataclass
class TeamState:
    """Mutable per-team telemetry, scoring, and violation state."""

    takim_numarasi: int
    name: str
    role: str
    last_telemetry: Optional[TelemetryIn] = None
    last_rx_dt: Optional[datetime] = None
    last_rx_ms: Optional[int] = None
    telemetry_count: int = 0
    autonomous_packets: int = 0
    last_otonom: Optional[int] = None
    manual_switches: int = 0
    seen_on_ground: bool = False
    low_speed_ground_s: float = 0.0
    has_reached_min_alt: bool = False
    alt_history: Deque[Tuple[datetime, float]] = field(default_factory=lambda: deque(maxlen=600))

    # Scoring counters
    autonomous_lockons: int = 0
    manual_lockons: int = 0
    kamikaze_done: bool = False
    takeoff_scored: bool = False
    landing_scored: bool = False
    last_locked_target_id: Optional[int] = None

    # Penalties & violations
    hss_seconds: float = 0.0
    hss_penalty_pts: float = 0.0
    outside_fence_active: bool = False
    outside_fence_current_s: float = 0.0
    outside_fence_breaches: int = 0
    geofence_penalized: bool = False
    geofence_penalty_pts: float = 0.0
    invalid_claim_penalties: float = 0.0
    manual_limit_penalties: float = 0.0
    land_ordered: bool = False
    events: List[Dict[str, object]] = field(default_factory=list)

    @property
    def positive_points(self) -> float:
        return (
            self.autonomous_lockons * 500.0
            + self.manual_lockons * 50.0
            + (300.0 if self.kamikaze_done else 0.0)
            + (50.0 if self.takeoff_scored else 0.0)
            + (100.0 if self.landing_scored else 0.0)
        )

    @property
    def raw_penalty_points(self) -> float:
        return (
            self.hss_penalty_pts
            + self.geofence_penalty_pts
            + self.invalid_claim_penalties
            + self.manual_limit_penalties
        )

    @property
    def capped_match_penalty(self) -> float:
        """Per-match penalty is capped at -150 points per TEKNOFEST Section 7.2.2."""
        return min(150.0, self.raw_penalty_points)

    @property
    def total_score(self) -> float:
        return self.positive_points - self.capped_match_penalty


class MatchScorer:
    """Stateful TEKNOFEST 2026 match evaluator and state store."""

    def __init__(self, arena_config: dict, clock_fn: Callable[[], datetime] = utc_now) -> None:
        self.config = arena_config
        self.clock_fn = clock_fn
        self.reset()

    def reset(self) -> None:
        """Reset all teams and restore default HSS zones from arena_config."""
        self.teams: Dict[int, TeamState] = {}
        for t in self.config.get("teams", []):
            tid = int(t["takim_numarasi"])
            self.teams[tid] = TeamState(
                takim_numarasi=tid,
                name=t.get("name", f"Team_{tid}"),
                role=t.get("role", "rival"),
            )
        self.hss_zones: List[HssZone] = [
            HssZone(**z) for z in self.config.get("hss_zones", [])
        ]
        self.match_started_at = self.clock_fn()

    def server_time(self) -> ServerTime:
        return datetime_to_server_time(self.clock_fn())

    def update_hss(self, zones: List[HssZone]) -> None:
        self.hss_zones = list(zones)

    def _ensure_team(self, team_id: int) -> TeamState:
        if team_id not in self.teams:
            self.teams[team_id] = TeamState(
                takim_numarasi=team_id,
                name=f"Team_{team_id}",
                role="rival",
            )
        return self.teams[team_id]

    def process_telemetry(self, tel: TelemetryIn) -> Tuple[ServerTime, List[CompetitorTelemetry]]:
        """Ingest one telemetry packet, update penalties/history, and return competitors."""
        now_dt = self.clock_fn()
        now_st = datetime_to_server_time(now_dt)
        now_ms = server_time_to_ms(now_st)
        team = self._ensure_team(tel.takim_numarasi)

        dt_s = 0.0
        if team.last_rx_dt is not None:
            dt_s = max(0.0, min(3.0, (now_dt - team.last_rx_dt).total_seconds()))

        team.last_rx_dt = now_dt
        team.last_rx_ms = now_ms
        team.last_telemetry = tel
        team.telemetry_count += 1
        if tel.iha_otonom == 1:
            team.autonomous_packets += 1

        # Track manual mode transition limit (>3 transitions per match -> -10 each)
        if team.last_otonom == 1 and tel.iha_otonom == 0:
            team.manual_switches += 1
            if team.manual_switches > 3:
                team.manual_limit_penalties += 10.0
                team.events.append({"type": "manual_limit_penalty", "pts": -10, "count": team.manual_switches})
        team.last_otonom = tel.iha_otonom

        # Record altitude history for kamikaze >=100m dive start verification
        team.alt_history.append((now_dt, tel.iha_irtifa))

        geofence = self.config.get("geofence", {})
        min_alt = float(geofence.get("min_alt_m", 30.0))
        max_alt = float(geofence.get("max_alt_m", 250.0))
        polygon = geofence.get("polygon", [])
        origin_cfg = self.config.get("origin", {})
        dist_to_origin = (
            haversine_m(tel.iha_enlem, tel.iha_boylam, float(origin_cfg["lat"]), float(origin_cfg["lon"]))
            if "lat" in origin_cfg and "lon" in origin_cfg
            else float("inf")
        )

        if not team.has_reached_min_alt and tel.iha_irtifa <= 5.0:
            team.seen_on_ground = True

        if tel.iha_irtifa >= min_alt:
            if not team.has_reached_min_alt and team.seen_on_ground and tel.iha_otonom == 1 and not team.takeoff_scored:
                team.takeoff_scored = True
                team.events.append({"type": "autonomous_takeoff", "pts": 50})
            team.has_reached_min_alt = True

        # Score autonomous runway landing (+100) after an airborne sortie
        if (
            team.has_reached_min_alt
            and not team.landing_scored
            and tel.iha_otonom == 1
            and dist_to_origin <= 250.0
            and tel.iha_irtifa <= 3.5
            and tel.iha_hiz <= 6.0
        ):
            team.low_speed_ground_s += dt_s
            if team.low_speed_ground_s >= 1.5:
                team.landing_scored = True
                team.events.append({"type": "autonomous_landing", "pts": 100})
        else:
            team.low_speed_ground_s = 0.0

        # Check active HSS cylinders (-5 pts per full second inside; >30s -> land order)
        in_hss = False
        for z in self.hss_zones:
            if not z.active:
                continue
            if haversine_m(tel.iha_enlem, tel.iha_boylam, z.hssEnlem, z.hssBoylam) <= z.hssYaricap:
                in_hss = True
                break
        if in_hss and dt_s > 0.0:
            prev_full = int(math.floor(team.hss_seconds))
            team.hss_seconds += dt_s
            new_full = int(math.floor(team.hss_seconds))
            if new_full > prev_full:
                delta_pts = (new_full - prev_full) * 5.0
                team.hss_penalty_pts += delta_pts
                team.events.append({"type": "hss_violation", "pts": -delta_pts, "total_hss_s": round(team.hss_seconds, 2)})
            if team.hss_seconds > 30.0:
                team.land_ordered = True

        # Check 3D geofence (horizontal polygon always; min_alt exempts declared Kamikaze dive & landing corridor)
        horiz_ok = point_in_polygon(tel.iha_enlem, tel.iha_boylam, polygon)
        qr_cfg = self.config.get("qr_target", {})
        dist_to_qr = (
            haversine_m(tel.iha_enlem, tel.iha_boylam, float(qr_cfg["qrEnlem"]), float(qr_cfg["qrBoylam"]))
            if "qrEnlem" in qr_cfg and "qrBoylam" in qr_cfg
            else float("inf")
        )
        recent_high_dive = any(
            (0.0 <= (now_dt - ts_dt).total_seconds() <= 30.0)
            and alt >= float(qr_cfg.get("min_dive_start_alt_agl_m", 100.0))
            for ts_dt, alt in team.alt_history
        )
        in_kamikaze_dive = dist_to_qr <= 220.0 and recent_high_dive
        in_landing_corridor = dist_to_origin <= 500.0 and (
            team.kamikaze_done or team.autonomous_lockons >= 1 or tel.iha_hiz <= 16.0
        )
        vert_ok = tel.iha_irtifa <= max_alt and (
            not team.has_reached_min_alt
            or tel.iha_irtifa >= min_alt
            or in_kamikaze_dive
            or in_landing_corridor
        )
        if not (horiz_ok and vert_ok):
            if not team.outside_fence_active:
                team.outside_fence_active = True
                team.outside_fence_current_s = 0.0
                team.outside_fence_breaches += 1
            else:
                team.outside_fence_current_s += dt_s
            if not team.geofence_penalized and (
                team.outside_fence_current_s > 10.0 or team.outside_fence_breaches >= 4
            ):
                team.geofence_penalized = True
                team.geofence_penalty_pts += 200.0
                team.land_ordered = True
                team.events.append({"type": "geofence_violation", "pts": -200})
        else:
            team.outside_fence_active = False
            team.outside_fence_current_s = 0.0

        # Build competitor broadcast list
        competitors: List[CompetitorTelemetry] = []
        for other_id, other in sorted(self.teams.items()):
            if other_id == tel.takim_numarasi or other.last_telemetry is None or other.last_rx_dt is None:
                continue
            ot = other.last_telemetry
            lag_ms = max(0, int(round((now_dt - other.last_rx_dt).total_seconds() * 1000.0)))
            competitors.append(
                CompetitorTelemetry(
                    takim_numarasi=other_id,
                    iha_enlem=ot.iha_enlem,
                    iha_boylam=ot.iha_boylam,
                    iha_irtifa=ot.iha_irtifa,
                    iha_dikilme=ot.iha_dikilme,
                    iha_yonelme=ot.iha_yonelme,
                    iha_yatis=ot.iha_yatis,
                    iha_hizi=ot.iha_hiz,
                    zaman_farki=lag_ms,
                )
            )
        return now_st, competitors

    def process_lockon(self, team_id: int, payload: LockOnPayload) -> Dict[str, object]:
        """Validate lock-on packet against TEKNOFEST 4s duration, 2s deadline, and repeat lock."""
        team = self._ensure_team(team_id)
        now_dt = self.clock_fn()
        end_dt = resolve_server_time_dt(payload.kilitlenmeBitisZamani, now_dt)
        start_dt = resolve_server_time_dt(payload.kilitlenmeBaslangicZamani, end_dt)
        duration_ms = int(round((end_dt - start_dt).total_seconds() * 1000.0))
        delay_ms = int(round((now_dt - end_dt).total_seconds() * 1000.0))

        target_id = payload.kilitlenilen_takim_numarasi
        reasons: List[str] = []
        if duration_ms < 3900:
            reasons.append(f"lockon_too_short:{duration_ms}ms")
        if delay_ms > 2500:
            reasons.append(f"packet_late:{delay_ms}ms")
        if target_id is not None and target_id == team.last_locked_target_id:
            reasons.append(f"consecutive_same_target:{target_id}")
        if target_id is not None and target_id == team_id:
            reasons.append("self_lockon")

        if reasons:
            team.invalid_claim_penalties += 30.0
            team.events.append({"type": "invalid_lockon", "pts": -30, "reasons": reasons})
            return {"accepted": False, "penalty": -30, "reasons": reasons}

        if target_id is not None:
            team.last_locked_target_id = target_id
        if payload.otonom_kilitlenme == 1:
            team.autonomous_lockons += 1
            pts = 500
        else:
            team.manual_lockons += 1
            pts = 50
        team.events.append({"type": "valid_lockon", "pts": pts, "target_id": target_id, "duration_ms": duration_ms})
        return {"accepted": True, "points": pts, "duration_ms": duration_ms}

    def process_kamikaze(self, team_id: int, payload: KamikazePayload) -> Dict[str, object]:
        """Validate kamikaze dive >=100m start altitude, QR text match, and 2s packet window."""
        team = self._ensure_team(team_id)
        qr_cfg = self.config.get("qr_target", {})
        expected_secret = qr_cfg.get("secret_text", "")
        min_dive_alt = float(qr_cfg.get("min_dive_start_alt_agl_m", 100.0))

        now_dt = self.clock_fn()
        end_dt = resolve_server_time_dt(payload.kamikazeBitisZamani, now_dt)
        start_dt = resolve_server_time_dt(payload.kamikazeBaslangicZamani, end_dt)
        delay_ms = int(round((now_dt - end_dt).total_seconds() * 1000.0))

        reasons: List[str] = []
        if team.kamikaze_done:
            reasons.append("duplicate_kamikaze")
        if payload.qrMetni.strip() != expected_secret:
            reasons.append("qr_secret_mismatch")
        if delay_ms > 2500:
            reasons.append(f"packet_late:{delay_ms}ms")

        # Verify UAV started dive from >= 100m AGL (check telemetry near/before start_dt)
        window_alts = [
            alt for ts_dt, alt in team.alt_history
            if abs((ts_dt - start_dt).total_seconds()) <= 10.0 or ts_dt <= start_dt
        ]
        max_dive_alt = max(window_alts) if window_alts else (team.last_telemetry.iha_irtifa if team.last_telemetry else 0.0)
        if max_dive_alt < min_dive_alt:
            reasons.append(f"dive_start_alt_below_100m:{max_dive_alt:.1f}")

        if reasons:
            team.invalid_claim_penalties += 30.0
            team.events.append({"type": "invalid_kamikaze", "pts": -30, "reasons": reasons})
            return {"accepted": False, "penalty": -30, "reasons": reasons}

        team.kamikaze_done = True
        team.events.append({"type": "valid_kamikaze", "pts": 300, "max_dive_alt": max_dive_alt})
        return {"accepted": True, "points": 300, "max_dive_alt": max_dive_alt}

    def scoreboard(self) -> Dict[str, object]:
        """Return full match status, team scores, active HSS zones, and QR target."""
        teams_summary = []
        for tid, t in sorted(self.teams.items()):
            auto_ratio = (t.autonomous_packets / t.telemetry_count) if t.telemetry_count > 0 else 0.0
            teams_summary.append({
                "takim_numarasi": tid,
                "name": t.name,
                "role": t.role,
                "telemetry_count": t.telemetry_count,
                "autonomous_ratio": round(auto_ratio, 3),
                "autonomous_lockons": t.autonomous_lockons,
                "manual_lockons": t.manual_lockons,
                "kamikaze_done": t.kamikaze_done,
                "takeoff_scored": t.takeoff_scored,
                "landing_scored": t.landing_scored,
                "hss_seconds": round(t.hss_seconds, 2),
                "manual_switches": t.manual_switches,
                "geofence_penalized": t.geofence_penalized,
                "land_ordered": t.land_ordered,
                "positive_points": t.positive_points,
                "raw_penalty_points": t.raw_penalty_points,
                "capped_match_penalty": t.capped_match_penalty,
                "total_score": t.total_score,
                "last_telemetry": t.last_telemetry.model_dump() if t.last_telemetry else None,
                "recent_events": t.events[-10:],
            })
        return {
            "sunucusaati": self.server_time().model_dump(),
            "arena_name": self.config.get("arena_name"),
            "hss_zones": [z.model_dump() for z in self.hss_zones],
            "qr_target": {
                "qrEnlem": self.config["qr_target"]["qrEnlem"],
                "qrBoylam": self.config["qr_target"]["qrBoylam"],
            },
            "teams": teams_summary,
        }
