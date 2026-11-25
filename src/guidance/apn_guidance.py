"""3D Augmented Proportional Navigation (APN) pursuit and HSS/geofence safety filter."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

from src.common.geo import (
    Origin,
    enu_to_wgs84,
    point_in_polygon_xy,
    segment_intersects_circle_2d,
    wrap_heading_deg,
)
from src.flight_core.dubins_avoidance import GeofenceGuardian, HssCircle
from src.flight_core.mavlink_client import PlaneState
from src.guidance.target_selector import RivalTrack


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _wrap_deg_signed(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _own_velocity_enu(own_state: PlaneState) -> Tuple[float, float, float]:
    """Extract ownship velocity in ENU (east, north, up) m/s from PlaneState."""
    # MAVLink GLOBAL_POSITION_INT velocities are NED (vx=North, vy=East, vz=Down)
    if own_state.vx * own_state.vx + own_state.vy * own_state.vy > 1.0:
        return (float(own_state.vy), float(own_state.vx), -float(own_state.vz))
    spd = max(float(own_state.groundspeed), float(own_state.airspeed), 15.0)
    hr = math.radians(own_state.heading_deg)
    return (spd * math.sin(hr), spd * math.cos(hr), float(own_state.climb_rate))


@dataclass(frozen=True)
class GuidanceCommand:
    """Normalized high-level + inner-loop guidance output for ArduPlane execution."""

    mode: str
    desired_heading_deg: float
    desired_alt_agl: float
    desired_airspeed_mps: float
    carrot_lat: float
    carrot_lon: float
    carrot_alt_agl: float
    roll_rad: float
    pitch_rad: float
    throttle: float
    lateral_accel_mps2: float
    safety_filtered: bool
    reason: str


class HssAndFenceSafetyFilter:
    """Constrains every desired heading/altitude away from active HSS cylinders and geofence walls."""

    _DEFLECTION_SEQUENCE_DEG: Tuple[float, ...] = (
        0.0,
        15.0,
        -15.0,
        30.0,
        -30.0,
        45.0,
        -45.0,
        60.0,
        -60.0,
        75.0,
        -75.0,
        90.0,
        -90.0,
        120.0,
        -120.0,
        150.0,
        -150.0,
        180.0,
    )

    def __init__(
        self,
        origin: Origin,
        polygon_xy: Sequence[Tuple[float, float]],
        min_alt_m: float = 30.0,
        max_alt_m: float = 250.0,
        hss_margin_m: float = 40.0,
        carrot_dist_m: float = 220.0,
        lookahead_check_m: float = 160.0,
    ) -> None:
        self.origin = origin
        self.polygon_xy = list(polygon_xy)
        self.min_alt_m = min_alt_m
        self.max_alt_m = max_alt_m
        self.hss_margin_m = hss_margin_m
        # Strictly > WP_LOITER_RAD (80m) so ArduPlane GUIDED does not orbit the carrot
        self.carrot_dist_m = max(140.0, float(carrot_dist_m))
        self.lookahead_check_m = max(80.0, float(lookahead_check_m))
        self._bypass_side: Dict[int, int] = {}
        self.guardian = GeofenceGuardian(
            self.polygon_xy,
            min_alt_m=min_alt_m,
            max_alt_m=max_alt_m,
            horiz_margin_m=75.0,
            alt_margin_m=18.0,
        )

    def reset_memory(self) -> None:
        """Clear remembered per-HSS bypass side commitments."""
        self._bypass_side.clear()

    def is_horizontally_inside_safe_fence(self, x: float, y: float, margin_m: float = 75.0) -> bool:
        if len(self.polygon_xy) < 3:
            return True
        return point_in_polygon_xy(x, y, self.polygon_xy) and self.guardian.min_distance_to_boundary_m(x, y) >= margin_m

    def is_inside_hss_buffer(self, x: float, y: float, hss_circles: Sequence[HssCircle], margin_m: Optional[float] = None) -> bool:
        m = self.hss_margin_m if margin_m is None else margin_m
        return any(math.hypot(x - h.cx, y - h.cy) < (h.radius_m + m) for h in hss_circles)

    def min_hss_clearance_m(self, x: float, y: float, hss_circles: Sequence[HssCircle]) -> float:
        if not hss_circles:
            return float("inf")
        return min(math.hypot(x - h.cx, y - h.cy) - h.radius_m for h in hss_circles)

    def _blocking_hss(
        self,
        ox: float,
        oy: float,
        cand_hdg_deg: float,
        hss_circles: Sequence[HssCircle],
    ) -> Optional[HssCircle]:
        hr = math.radians(cand_hdg_deg)
        dir_x, dir_y = math.sin(hr), math.cos(hr)
        ex = ox + self.lookahead_check_m * dir_x
        ey = oy + self.lookahead_check_m * dir_y
        for h in hss_circles:
            d_now = math.hypot(ox - h.cx, oy - h.cy)
            if (h.radius_m + 5.0) < d_now < (h.radius_m + self.hss_margin_m):
                outward_dot = (ox - h.cx) * dir_x + (oy - h.cy) * dir_y
                if outward_dot > 0.25 * d_now:
                    continue
            if segment_intersects_circle_2d(ox, oy, ex, ey, h.cx, h.cy, h.radius_m + self.hss_margin_m):
                return h
        return None

    def _segment_is_safe(
        self,
        ox: float,
        oy: float,
        cand_hdg_deg: float,
        hss_circles: Sequence[HssCircle],
        require_fence_margin: bool,
    ) -> bool:
        if self._blocking_hss(ox, oy, cand_hdg_deg, hss_circles) is not None:
            return False
        if require_fence_margin:
            hr = math.radians(cand_hdg_deg)
            ex = ox + self.lookahead_check_m * math.sin(hr)
            ey = oy + self.lookahead_check_m * math.cos(hr)
            if not self.is_horizontally_inside_safe_fence(ex, ey, margin_m=45.0):
                return False
        return True

    def apply(
        self,
        own_enu: Tuple[float, float, float],
        own_heading_deg: float,
        desired_heading_deg: float,
        desired_alt_agl: float,
        desired_airspeed_mps: float,
        hss_circles: Sequence[HssCircle],
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
        throttle: float = 0.65,
        lateral_accel_mps2: float = 0.0,
        reason: str = "",
    ) -> GuidanceCommand:
        ox, oy, _ = own_enu
        safe_min_alt = self.min_alt_m + 18.0
        safe_max_alt = self.max_alt_m - 20.0
        safe_alt = _clamp(float(desired_alt_agl), safe_min_alt, safe_max_alt)
        filtered = abs(safe_alt - desired_alt_agl) > 0.5
        reasons: List[str] = [reason] if reason else []

        base_hdg = wrap_heading_deg(desired_heading_deg)
        currently_in_fence = self.is_horizontally_inside_safe_fence(ox, oy, margin_m=75.0)
        if not currently_in_fence:
            cx, cy = self.guardian.centroid_xy
            base_hdg = wrap_heading_deg(math.degrees(math.atan2(cx - ox, cy - oy)))
            filtered = True
            reasons.append("fence_recover")

        primary_blk = self._blocking_hss(ox, oy, base_hdg, hss_circles)
        if primary_blk is None:
            self._bypass_side.clear()
            offsets: Tuple[float, ...] = self._DEFLECTION_SEQUENCE_DEG
        else:
            zid = primary_blk.zone_id
            if zid in self._bypass_side:
                side = self._bypass_side[zid]
            else:
                # Choose side closest to current aircraft nose heading to avoid sharp reversals
                side_turn = _wrap_deg_signed(base_hdg - own_heading_deg)
                side = 1 if side_turn >= 0.0 else -1
                self._bypass_side[zid] = side
            mags = (15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 120.0, 150.0)
            offsets = (
                (0.0,)
                + tuple(side * m for m in mags)
                + tuple(-side * m for m in mags)
                + (180.0,)
            )

        safe_hdg: Optional[float] = None
        chosen_offset = 0.0
        for offset in offsets:
            cand = wrap_heading_deg(base_hdg + offset)
            if self._segment_is_safe(ox, oy, cand, hss_circles, require_fence_margin=currently_in_fence):
                safe_hdg = cand
                chosen_offset = offset
                if abs(offset) > 1e-3:
                    filtered = True
                    reasons.append(f"hss_fence_deflect({offset:+.0f}deg)")
                break

        if primary_blk is not None and abs(chosen_offset) > 1e-3:
            self._bypass_side[primary_blk.zone_id] = 1 if chosen_offset > 0 else -1

        if safe_hdg is None:
            # Radial escape fallback if already inside inflated HSS margin or corner
            best_score = -float("inf")
            cx, cy = self.guardian.centroid_xy
            for deg_step in range(0, 360, 15):
                cand = float(deg_step)
                hr = math.radians(cand)
                ex = ox + self.lookahead_check_m * math.sin(hr)
                ey = oy + self.lookahead_check_m * math.cos(hr)
                hss_clr = self.min_hss_clearance_m(ex, ey, hss_circles)
                inside = point_in_polygon_xy(ex, ey, self.polygon_xy) if len(self.polygon_xy) >= 3 else True
                fence_pen = 0.0 if inside else -500.0
                cent_bias = -0.05 * math.hypot(ex - cx, ey - cy)
                score = min(hss_clr, 120.0) + fence_pen + cent_bias
                if score > best_score:
                    best_score = score
                    safe_hdg = cand
            filtered = True
            reasons.append("hss_radial_escape")

        assert safe_hdg is not None
        out_roll = float(roll_rad)
        if filtered:
            hdg_diff = _wrap_deg_signed(safe_hdg - own_heading_deg)
            out_roll = _clamp(math.radians(hdg_diff * 1.4), math.radians(-48.0), math.radians(48.0))

        carrot_rad = math.radians(safe_hdg)
        carrot_x = ox + self.carrot_dist_m * math.sin(carrot_rad)
        carrot_y = oy + self.carrot_dist_m * math.cos(carrot_rad)
        clat, clon, _ = enu_to_wgs84(carrot_x, carrot_y, safe_alt, self.origin)

        return GuidanceCommand(
            mode="GUIDED",
            desired_heading_deg=safe_hdg,
            desired_alt_agl=safe_alt,
            desired_airspeed_mps=_clamp(float(desired_airspeed_mps), 13.0, 28.0),
            carrot_lat=clat,
            carrot_lon=clon,
            carrot_alt_agl=safe_alt,
            roll_rad=out_roll,
            pitch_rad=_clamp(float(pitch_rad), math.radians(-25.0), math.radians(25.0)),
            throttle=_clamp(float(throttle), 0.15, 1.0),
            lateral_accel_mps2=float(lateral_accel_mps2),
            safety_filtered=filtered,
            reason="|".join(reasons) if reasons else "clean",
        )


def _cross_3d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot_3d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class APNGuidance:
    """3D Augmented Proportional Navigation + 6-o'clock tail conversion for fixed-wing pursuit."""

    def __init__(
        self,
        nav_gain: float = 3.5,
        trail_distance_m: float = 35.0,
        max_bank_deg: float = 48.0,
        cruise_speed_mps: float = 21.0,
        pursuit_max_speed_mps: float = 24.5,
        pursuit_min_speed_mps: float = 12.5,
    ) -> None:
        self.nav_gain = nav_gain
        self.trail_distance_m = trail_distance_m
        self.max_bank_deg = max_bank_deg
        self.cruise_speed_mps = cruise_speed_mps
        self.pursuit_max_speed_mps = pursuit_max_speed_mps
        self.pursuit_min_speed_mps = pursuit_min_speed_mps
        self._prev_vel: Dict[int, Tuple[float, Tuple[float, float, float]]] = {}
        self._last_accel: Dict[int, Tuple[float, float, float]] = {}

    def _estimate_target_accel(
        self, target: RivalTrack, now_s: float
    ) -> Tuple[float, float, float]:
        cur_v = (target.vx_e, target.vy_n, target.vz_u)
        prev = self._prev_vel.get(target.team_id)
        if prev is None:
            self._prev_vel[target.team_id] = (now_s, cur_v)
            self._last_accel[target.team_id] = (0.0, 0.0, 0.0)
            return (0.0, 0.0, 0.0)
        prev_t, prev_v = prev
        dt = now_s - prev_t
        if dt < 0.12:
            # Hold latest smoothed acceleration across high-rate (20 Hz) ticks without overwriting baseline
            return self._last_accel.get(target.team_id, (0.0, 0.0, 0.0))
        self._prev_vel[target.team_id] = (now_s, cur_v)
        if dt > 2.5:
            self._last_accel[target.team_id] = (0.0, 0.0, 0.0)
            return (0.0, 0.0, 0.0)
        ax = (cur_v[0] - prev_v[0]) / dt
        ay = (cur_v[1] - prev_v[1]) / dt
        az = (cur_v[2] - prev_v[2]) / dt
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if mag > 8.0:
            scale = 8.0 / mag
            ax, ay, az = ax * scale, ay * scale, az * scale
        old = self._last_accel.get(target.team_id, (0.0, 0.0, 0.0))
        smoothed = (
            0.65 * ax + 0.35 * old[0],
            0.65 * ay + 0.35 * old[1],
            0.65 * az + 0.35 * old[2],
        )
        self._last_accel[target.team_id] = smoothed
        return smoothed

    def compute_pursuit(
        self,
        own_state: PlaneState,
        own_enu: Tuple[float, float, float],
        target: RivalTrack,
        hss_circles: Sequence[HssCircle],
        safety_filter: HssAndFenceSafetyFilter,
        now_s: float = 0.0,
    ) -> GuidanceCommand:
        """Compute 3D APN + stern-conversion pursuit command and filter against HSS/fence."""
        ox, oy, oz = own_enu
        vo = _own_velocity_enu(own_state)
        vo_horiz = max(12.0, math.hypot(vo[0], vo[1]))

        dx_raw = target.east_m - ox
        dy_raw = target.north_m - oy
        dz_raw = target.alt_agl - oz
        dist_horiz = math.hypot(dx_raw, dy_raw)
        dist_3d = math.sqrt(dx_raw * dx_raw + dy_raw * dy_raw + dz_raw * dz_raw)

        # Blend from lead intercept at long range to rival's 6-o'clock stern slot at <150m
        stern_blend = _clamp((220.0 - dist_horiz) / 120.0, 0.0, 1.0)
        t_hdg_rad = math.radians(target.heading_deg)
        tail_offset = stern_blend * self.trail_distance_m
        lead_s = _clamp(dist_horiz / 55.0, 0.15, 1.5) * (1.0 - 0.55 * stern_blend)

        aim_e = target.east_m + target.vx_e * lead_s - tail_offset * math.sin(t_hdg_rad)
        aim_n = target.north_m + target.vy_n * lead_s - tail_offset * math.cos(t_hdg_rad)
        aim_u = target.alt_agl + _clamp(target.vz_u * lead_s, -12.0, 12.0)

        r = (aim_e - ox, aim_n - oy, aim_u - oz)
        r_mag = math.sqrt(_dot_3d(r, r))
        r_safe = max(1.0, r_mag)
        r_hat = (r[0] / r_safe, r[1] / r_safe, r[2] / r_safe)

        v_rel = (target.vx_e - vo[0], target.vy_n - vo[1], target.vz_u - vo[2])
        closing_v = max(6.0, -_dot_3d(r_hat, v_rel))
        r_cross_v = _cross_3d(r, v_rel)
        denom = max(100.0, r_mag * r_mag)
        omega_los = (r_cross_v[0] / denom, r_cross_v[1] / denom, r_cross_v[2] / denom)
        pn_term = _cross_3d(omega_los, r_hat)

        at = self._estimate_target_accel(target, now_s) if now_s > 0.0 else (0.0, 0.0, 0.0)
        at_dot_r = _dot_3d(at, r_hat)
        at_perp = (at[0] - at_dot_r * r_hat[0], at[1] - at_dot_r * r_hat[1], at[2] - at_dot_r * r_hat[2])

        a_cmd = (
            self.nav_gain * closing_v * pn_term[0] + 0.5 * self.nav_gain * at_perp[0],
            self.nav_gain * closing_v * pn_term[1] + 0.5 * self.nav_gain * at_perp[1],
            self.nav_gain * closing_v * pn_term[2] + 0.5 * self.nav_gain * at_perp[2],
        )

        # Horizontal right-hand unit vector relative to ownship heading
        own_hr = math.radians(own_state.heading_deg)
        right_e, right_n = math.cos(own_hr), -math.sin(own_hr)
        a_lat_apn = a_cmd[0] * right_e + a_cmd[1] * right_n

        aim_heading_deg = wrap_heading_deg(math.degrees(math.atan2(r[0], r[1])))
        los_err_deg = _wrap_deg_signed(aim_heading_deg - own_state.heading_deg)
        apn_turn_rate_dps = math.degrees(a_lat_apn / vo_horiz)

        if abs(los_err_deg) > 35.0:
            desired_heading_deg = aim_heading_deg
        else:
            desired_heading_deg = wrap_heading_deg(
                aim_heading_deg + _clamp(apn_turn_rate_dps * 1.4, -22.0, 22.0)
            )

        # Combine APN lateral acceleration with gross LOS capture term for bank estimate
        a_lat_total = a_lat_apn + vo_horiz * math.radians(los_err_deg) * 0.55
        max_bank_rad = math.radians(self.max_bank_deg)
        roll_rad = _clamp(math.atan2(a_lat_total, 9.81), -max_bank_rad, max_bank_rad)
        pitch_rad = _clamp(math.atan2(aim_u - oz, max(25.0, math.hypot(r[0], r[1]))), -0.35, 0.35)

        # Energy, corner-speed & anti-overshoot airspeed scheduling:
        # Close fast at long range (>160m); inside 160m slow toward corner speed during
        # high off-boresight turns so turn radius R = V^2/(g*tan(phi)) shrinks inside the rival!
        if dist_3d > 160.0:
            target_aspd = self.pursuit_max_speed_mps
        elif dist_3d >= 20.0:
            base_close_spd = _clamp(
                target.speed_mps + 0.14 * (dist_3d - 20.0),
                self.pursuit_min_speed_mps,
                self.pursuit_max_speed_mps,
            )
            turn_excess = _clamp((abs(los_err_deg) - 25.0) / 55.0, 0.0, 1.0)
            corner_spd = max(self.pursuit_min_speed_mps + 1.5, min(14.5, target.speed_mps + 2.5))
            target_aspd = base_close_spd * (1.0 - 0.85 * turn_excess) + corner_spd * (0.85 * turn_excess)
        else:
            target_aspd = _clamp(target.speed_mps - 1.5, self.pursuit_min_speed_mps, 20.0)

        cmd_alt_agl = aim_u + _clamp(0.8 * (aim_u - oz), -15.0, 15.0)
        throttle = _clamp(0.45 + (target_aspd - 15.0) * 0.04, 0.35, 0.95)
        return safety_filter.apply(
            own_enu=own_enu,
            own_heading_deg=own_state.heading_deg,
            desired_heading_deg=desired_heading_deg,
            desired_alt_agl=cmd_alt_agl,
            desired_airspeed_mps=target_aspd,
            hss_circles=hss_circles,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            throttle=throttle,
            lateral_accel_mps2=a_lat_total,
            reason=f"apn_pursuit_team_{target.team_id}(d={dist_3d:.0f}m)",
        )
