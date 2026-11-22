"""Dynamic rival track parsing and TEKNOFEST-compliant target scoring."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.common.geo import Origin, segment_intersects_circle_2d, wgs84_to_enu
from src.flight_core.dubins_avoidance import HssCircle


@dataclass(frozen=True)
class RivalTrack:
    """Dead-reckoned ENU kinematic state of one rival UAV."""

    team_id: int
    lat: float
    lon: float
    alt_agl: float
    east_m: float
    north_m: float
    heading_deg: float
    speed_mps: float
    vx_e: float
    vy_n: float
    vz_u: float
    time_lag_s: float
    timestamp: float


@dataclass(frozen=True)
class TargetScore:
    """Scored interception candidate with aspect geometry and HSS hazard flag."""

    track: RivalTrack
    score: float
    distance_m: float
    rear_aspect_deg: float
    bearing_error_deg: float
    in_hss_hazard: bool


def parse_rival_tracks(
    konum_bilgileri: Sequence[Dict[str, Any]],
    own_team_id: int,
    origin: Origin,
    now: Optional[float] = None,
    min_alt_agl_m: float = 20.0,
    max_lag_s: float = 2.0,
) -> List[RivalTrack]:
    """Convert server 1 Hz konumBilgileri entries into dead-reckoned airborne ENU RivalTracks."""
    ts = time.monotonic() if now is None else float(now)
    tracks: List[RivalTrack] = []
    for item in konum_bilgileri:
        tid = int(item.get("takim_numarasi", -1))
        if tid <= 0 or tid == own_team_id:
            continue
        alt_agl = float(item.get("iha_irtifa", 0.0))
        if alt_agl < min_alt_agl_m:
            continue

        lat = float(item["iha_enlem"])
        lon = float(item["iha_boylam"])
        hdg = float(item.get("iha_yonelme", 0.0)) % 360.0
        spd = max(0.0, float(item.get("iha_hizi", item.get("iha_hiz", 0.0))))
        pitch_deg = float(item.get("iha_dikilme", 0.0))
        lag_ms = max(0.0, float(item.get("zaman_farki", 0.0)))
        lag_s = min(max_lag_s, lag_ms / 1000.0)

        hdg_rad = math.radians(hdg)
        pitch_rad = math.radians(max(-35.0, min(35.0, pitch_deg)))
        vx_e = spd * math.cos(pitch_rad) * math.sin(hdg_rad)
        vy_n = spd * math.cos(pitch_rad) * math.cos(hdg_rad)
        vz_u = spd * math.sin(pitch_rad)

        raw_e, raw_n, _ = wgs84_to_enu(lat, lon, alt_agl, origin)
        tracks.append(
            RivalTrack(
                team_id=tid,
                lat=lat,
                lon=lon,
                alt_agl=alt_agl,
                east_m=raw_e + vx_e * lag_s,
                north_m=raw_n + vy_n * lag_s,
                heading_deg=hdg,
                speed_mps=spd,
                vx_e=vx_e,
                vy_n=vy_n,
                vz_u=vz_u,
                time_lag_s=lag_s,
                timestamp=ts,
            )
        )
    return tracks


def propagate_tracks(tracks: Sequence[RivalTrack], now: Optional[float] = None, max_dt_s: float = 2.0) -> List[RivalTrack]:
    """Propagate cached 1 Hz RivalTracks linearly along velocity vector for 5-10 Hz guidance loops."""
    t_now = time.monotonic() if now is None else float(now)
    out: List[RivalTrack] = []
    for tr in tracks:
        dt = max(0.0, min(max_dt_s, t_now - tr.timestamp))
        if dt <= 1e-4:
            out.append(tr)
            continue
        out.append(
            RivalTrack(
                team_id=tr.team_id,
                lat=tr.lat,
                lon=tr.lon,
                alt_agl=max(10.0, tr.alt_agl + tr.vz_u * dt),
                east_m=tr.east_m + tr.vx_e * dt,
                north_m=tr.north_m + tr.vy_n * dt,
                heading_deg=tr.heading_deg,
                speed_mps=tr.speed_mps,
                vx_e=tr.vx_e,
                vy_n=tr.vy_n,
                vz_u=tr.vz_u,
                time_lag_s=tr.time_lag_s + dt,
                timestamp=t_now,
            )
        )
    return out


class TargetSelector:
    """Scores airborne rival UAVs for tail pursuit while enforcing TEKNOFEST lock-on rules."""

    def __init__(self, hss_buffer_m: float = 40.0, hysteresis_bonus: float = 0.55) -> None:
        self.hss_buffer_m = hss_buffer_m
        self.hysteresis_bonus = hysteresis_bonus

    def select(
        self,
        own_enu: Tuple[float, float, float],
        own_heading_deg: float,
        tracks: Sequence[RivalTrack],
        hss_circles: Sequence[HssCircle],
        last_locked_team_id: Optional[int] = None,
        active_target_id: Optional[int] = None,
    ) -> Optional[TargetScore]:
        """Select highest-value pursuable rival; excludes consecutive repeat locks."""
        eligible = [tr for tr in tracks if tr.team_id != last_locked_team_id]
        if not eligible:
            return None

        ox, oy, oz = own_enu
        own_fx = math.sin(math.radians(own_heading_deg))
        own_fy = math.cos(math.radians(own_heading_deg))

        best: Optional[TargetScore] = None
        for tr in eligible:
            dx = tr.east_m - ox
            dy = tr.north_m - oy
            dz = tr.alt_agl - oz
            dist_h = math.hypot(dx, dy)
            dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)

            # Ownship bearing alignment toward rival
            if dist_h > 1e-3:
                los_ux, los_uy = dx / dist_h, dy / dist_h
                own_cos = max(-1.0, min(1.0, own_fx * los_ux + own_fy * los_uy))
                bearing_err_deg = math.degrees(math.acos(own_cos))
            else:
                bearing_err_deg = 0.0
            bearing_score = 0.5 * (1.0 + math.cos(math.radians(bearing_err_deg)))

            # Rear aspect: 0 deg means ownship is sitting directly at rival's 6-o'clock
            t_hdg_rad = math.radians(tr.heading_deg)
            tail_ux, tail_uy = -math.sin(t_hdg_rad), -math.cos(t_hdg_rad)
            if dist_h > 1e-3:
                to_own_ux, to_own_uy = -dx / dist_h, -dy / dist_h
                rear_cos = max(-1.0, min(1.0, tail_ux * to_own_ux + tail_uy * to_own_uy))
                rear_aspect_deg = math.degrees(math.acos(rear_cos))
            else:
                rear_aspect_deg = 0.0
            rear_aspect_score = 0.5 * (1.0 + math.cos(math.radians(rear_aspect_deg)))

            dist_score = math.exp(-dist_3d / 350.0)
            alt_score = max(0.0, 1.0 - abs(dz) / 120.0)

            in_hss = any(
                math.hypot(tr.east_m - h.cx, tr.north_m - h.cy) <= (h.radius_m + self.hss_buffer_m)
                for h in hss_circles
            )
            hss_penalty = -0.65 if in_hss else 0.0
            line_blocked = any(
                segment_intersects_circle_2d(ox, oy, tr.east_m, tr.north_m, h.cx, h.cy, h.radius_m + 25.0)
                for h in hss_circles
            )
            hss_occlusion_pen = -0.30 if line_blocked else 0.0
            hyst = self.hysteresis_bonus if tr.team_id == active_target_id else 0.0

            score = (
                0.40 * dist_score
                + 0.25 * rear_aspect_score
                + 0.20 * bearing_score
                + 0.15 * alt_score
                + hss_penalty
                + hss_occlusion_pen
                + hyst
            )
            candidate = TargetScore(
                track=tr,
                score=score,
                distance_m=dist_3d,
                rear_aspect_deg=rear_aspect_deg,
                bearing_error_deg=bearing_err_deg,
                in_hss_hazard=in_hss,
            )
            if best is None or candidate.score > best.score:
                best = candidate

        return best
