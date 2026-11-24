"""Rear-hemisphere tail-threat detection and HSS-safe break-turn evasion planner."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional, Sequence, Tuple

from src.common.geo import point_in_polygon_xy, wrap_heading_deg
from src.flight_core.dubins_avoidance import HssCircle
from src.guidance.apn_guidance import GuidanceCommand, HssAndFenceSafetyFilter
from src.guidance.target_selector import RivalTrack


@dataclass(frozen=True)
class ThreatAssessment:
    """Snapshot of any active rear-cone tail pursuit threat against ownship."""

    is_threat: bool
    attacker_team_id: Optional[int]
    distance_m: float
    attacker_nose_angle_deg: float
    own_tail_angle_deg: float
    attacker_side: int  # +1 right-rear, -1 left-rear


def _angle_between_2d_deg(ux: float, uy: float, vx: float, vy: float) -> float:
    dot = max(-1.0, min(1.0, ux * vx + uy * vy))
    return math.degrees(math.acos(dot))


class TailThreatDetector:
    """Hysteretic 6-o'clock threat detector avoiding false triggers and thrashing."""

    def __init__(
        self,
        enter_range_m: float = 130.0,
        exit_range_m: float = 175.0,
        enter_nose_deg: float = 40.0,
        exit_nose_deg: float = 60.0,
        enter_tail_deg: float = 55.0,
        exit_tail_deg: float = 85.0,
        max_alt_diff_m: float = 40.0,
        max_duration_s: float = 7.0,
        cooldown_s: float = 4.0,
    ) -> None:
        self.enter_range_m = enter_range_m
        self.exit_range_m = exit_range_m
        self.enter_nose_deg = enter_nose_deg
        self.exit_nose_deg = exit_nose_deg
        self.enter_tail_deg = enter_tail_deg
        self.exit_tail_deg = exit_tail_deg
        self.max_alt_diff_m = max_alt_diff_m
        self.max_duration_s = max_duration_s
        self.cooldown_s = cooldown_s
        self._active_attacker_id: Optional[int] = None
        self._started_at: float = 0.0
        self._cooldown_until: float = 0.0

    def reset(self) -> None:
        self._active_attacker_id = None
        self._started_at = 0.0
        self._cooldown_until = 0.0

    def _measure_threat(
        self,
        ox: float,
        oy: float,
        oz: float,
        own_heading_deg: float,
        tr: RivalTrack,
    ) -> ThreatAssessment:
        dx_to_own = ox - tr.east_m
        dy_to_own = oy - tr.north_m
        dist_h = math.hypot(dx_to_own, dy_to_own)
        if dist_h < 1e-3:
            return ThreatAssessment(True, tr.team_id, 0.0, 0.0, 0.0, 1)

        to_own_ux, to_own_uy = dx_to_own / dist_h, dy_to_own / dist_h
        t_hr = math.radians(tr.heading_deg)
        att_fx, att_fy = math.sin(t_hr), math.cos(t_hr)
        attacker_nose_deg = _angle_between_2d_deg(att_fx, att_fy, to_own_ux, to_own_uy)

        own_hr = math.radians(own_heading_deg)
        tail_ux, tail_uy = -math.sin(own_hr), -math.cos(own_hr)
        to_att_ux, to_att_uy = -to_own_ux, -to_own_uy
        own_tail_deg = _angle_between_2d_deg(tail_ux, tail_uy, to_att_ux, to_att_uy)

        right_x, right_y = math.cos(own_hr), -math.sin(own_hr)
        side = 1 if (tr.east_m - ox) * right_x + (tr.north_m - oy) * right_y >= 0.0 else -1
        dist_3d = math.sqrt(dist_h * dist_h + (tr.alt_agl - oz) ** 2)
        return ThreatAssessment(False, tr.team_id, dist_3d, attacker_nose_deg, own_tail_deg, side)

    def assess(
        self,
        own_enu: Tuple[float, float, float],
        own_heading_deg: float,
        tracks: Sequence[RivalTrack],
        now: Optional[float] = None,
    ) -> ThreatAssessment:
        t_now = time.monotonic() if now is None else float(now)
        ox, oy, oz = own_enu

        if self._active_attacker_id is not None:
            if t_now - self._started_at >= self.max_duration_s:
                self._active_attacker_id = None
                self._cooldown_until = t_now + self.cooldown_s
            else:
                match = next((tr for tr in tracks if tr.team_id == self._active_attacker_id), None)
                if match is not None:
                    m = self._measure_threat(ox, oy, oz, own_heading_deg, match)
                    dist_h = math.hypot(match.east_m - ox, match.north_m - oy)
                    if (
                        dist_h <= self.exit_range_m
                        and abs(match.alt_agl - oz) <= self.max_alt_diff_m + 15.0
                        and m.attacker_nose_angle_deg <= self.exit_nose_deg
                        and m.own_tail_angle_deg <= self.exit_tail_deg
                    ):
                        return ThreatAssessment(
                            True,
                            match.team_id,
                            m.distance_m,
                            m.attacker_nose_angle_deg,
                            m.own_tail_angle_deg,
                            m.attacker_side,
                        )
                self._active_attacker_id = None
                self._cooldown_until = t_now + self.cooldown_s

        if t_now < self._cooldown_until:
            return ThreatAssessment(False, None, float("inf"), 180.0, 180.0, 1)

        worst: Optional[ThreatAssessment] = None
        for tr in tracks:
            dist_h = math.hypot(tr.east_m - ox, tr.north_m - oy)
            if dist_h > self.enter_range_m or abs(tr.alt_agl - oz) > self.max_alt_diff_m:
                continue
            m = self._measure_threat(ox, oy, oz, own_heading_deg, tr)
            if m.attacker_nose_angle_deg <= self.enter_nose_deg and m.own_tail_angle_deg <= self.enter_tail_deg:
                if worst is None or m.distance_m < worst.distance_m:
                    worst = ThreatAssessment(
                        True,
                        tr.team_id,
                        m.distance_m,
                        m.attacker_nose_angle_deg,
                        m.own_tail_angle_deg,
                        m.attacker_side,
                    )

        if worst is not None:
            self._active_attacker_id = worst.attacker_team_id
            self._started_at = t_now
            return worst

        return ThreatAssessment(False, None, float("inf"), 180.0, 180.0, 1)


class EvasionPlanner:
    """Computes high-rate beam break-turn + vertical jink commands free of HSS/geofence."""

    def __init__(self, break_turn_deg: float = 95.0, alt_jink_m: float = 22.0, evade_speed_mps: float = 25.0) -> None:
        self.break_turn_deg = break_turn_deg
        self.alt_jink_m = alt_jink_m
        self.evade_speed_mps = evade_speed_mps

    def compute_evasion(
        self,
        own_enu: Tuple[float, float, float],
        own_heading_deg: float,
        threat: ThreatAssessment,
        hss_circles: Sequence[HssCircle],
        safety_filter: HssAndFenceSafetyFilter,
    ) -> GuidanceCommand:
        ox, oy, oz = own_enu
        # Prefer breaking away from the attacker's lateral side unless HSS/fence favors opposite
        preferred_sign = -1 if threat.attacker_side >= 0 else 1

        best_sign = preferred_sign
        best_score = -float("inf")
        for sign in (preferred_sign, -preferred_sign):
            cand_hdg = wrap_heading_deg(own_heading_deg + sign * self.break_turn_deg)
            hr = math.radians(cand_hdg)
            probe_x = ox + 180.0 * math.sin(hr)
            probe_y = oy + 180.0 * math.cos(hr)
            hss_clr = safety_filter.min_hss_clearance_m(probe_x, probe_y, hss_circles)
            fence_ok = (
                point_in_polygon_xy(probe_x, probe_y, safety_filter.polygon_xy)
                and safety_filter.guardian.min_distance_to_boundary_m(probe_x, probe_y) >= 60.0
            )
            score = min(hss_clr, 150.0) + (200.0 if fence_ok else -300.0) + (15.0 if sign == preferred_sign else 0.0)
            if score > best_score:
                best_score = score
                best_sign = sign

        desired_hdg = wrap_heading_deg(own_heading_deg + best_sign * self.break_turn_deg)
        desired_alt = oz + (self.alt_jink_m if oz < 155.0 else -self.alt_jink_m)
        bank_rad = math.radians(48.0 * best_sign)
        pitch_rad = math.radians(10.0 if desired_alt > oz else -10.0)

        return safety_filter.apply(
            own_enu=own_enu,
            own_heading_deg=own_heading_deg,
            desired_heading_deg=desired_hdg,
            desired_alt_agl=desired_alt,
            desired_airspeed_mps=self.evade_speed_mps,
            hss_circles=hss_circles,
            roll_rad=bank_rad,
            pitch_rad=pitch_rad,
            throttle=0.95,
            lateral_accel_mps2=best_sign * 9.81 * math.tan(math.radians(48.0)),
            reason=f"tail_evasion_attacker_{threat.attacker_team_id}({'R' if best_sign > 0 else 'L'})",
        )
