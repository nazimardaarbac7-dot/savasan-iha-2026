"""Image-Based Visual Servoing (IBVS) controller for fixed-wing air-to-air lock-on."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

from src.common.geo import wrap_heading_deg
from src.flight_core.dubins_avoidance import HssCircle
from src.flight_core.mavlink_client import PlaneState
from src.guidance.apn_guidance import GuidanceCommand, HssAndFenceSafetyFilter
from src.vision.tracker import TrackedTarget


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


class IBVSController:
    """Translates image-plane centroid & scale errors into HSS-safe fixed-wing commands."""

    def __init__(
        self,
        target_size_ratio: float = 0.075,
        kp_yaw_deg: float = 28.0,
        kd_yaw_deg: float = 6.0,
        kp_alt_m: float = 16.0,
        base_speed_mps: float = 13.5,
        max_speed_mps: float = 22.0,
        min_speed_mps: float = 10.5,
    ) -> None:
        self.target_size_ratio = target_size_ratio
        self.kp_yaw_deg = kp_yaw_deg
        self.kd_yaw_deg = kd_yaw_deg
        self.kp_alt_m = kp_alt_m
        self.base_speed_mps = base_speed_mps
        self.max_speed_mps = max_speed_mps
        self.min_speed_mps = min_speed_mps
        self._prev_ex: Optional[float] = None
        self._prev_track_id: Optional[int] = None

    def reset(self) -> None:
        self._prev_ex = None
        self._prev_track_id = None

    def compute_command(
        self,
        target: TrackedTarget,
        frame_shape: Tuple[int, int],
        own_state: PlaneState,
        own_enu: Tuple[float, float, float],
        hss_circles: Sequence[HssCircle],
        safety_filter: HssAndFenceSafetyFilter,
        rival_speed_mps: Optional[float] = None,
        dt_s: float = 0.1,
    ) -> GuidanceCommand:
        """Compute IBVS heading, altitude, and speed matching command keeping target >=6% inside A_V."""
        height, width = frame_shape[:2]
        half_w = max(1.0, 0.5 * width)
        half_h = max(1.0, 0.5 * height)

        ex = _clamp((target.cx - half_w) / half_w, -1.0, 1.0)
        ey = _clamp((target.cy - half_h) / half_h, -1.0, 1.0)
        size_ratio = max(target.w / max(1, width), target.h / max(1, height))

        if self._prev_track_id != target.track_id:
            self._prev_ex = None
            self._prev_track_id = target.track_id

        dex = 0.0 if self._prev_ex is None else (ex - self._prev_ex) / max(0.03, dt_s)
        self._prev_ex = ex

        yaw_delta_deg = _clamp(self.kp_yaw_deg * ex + self.kd_yaw_deg * dex, -32.0, 32.0)
        alt_delta_m = _clamp(-self.kp_alt_m * ey, -14.0, 14.0)

        desired_heading_deg = wrap_heading_deg(own_state.heading_deg + yaw_delta_deg)
        desired_alt_agl = own_enu[2] + alt_delta_m

        ref_spd = float(rival_speed_mps) if (rival_speed_mps and rival_speed_mps > 6.0) else self.base_speed_mps
        if size_ratio < 0.052:
            desired_speed = min(self.max_speed_mps, ref_spd + 9.0)
        elif size_ratio < 0.065:
            desired_speed = min(self.max_speed_mps, ref_spd + 4.0)
        elif size_ratio <= 0.115:
            desired_speed = _clamp(ref_spd, self.min_speed_mps, self.max_speed_mps)
        else:
            desired_speed = max(self.min_speed_mps, ref_spd - 2.5)

        roll_rad = _clamp(math.radians(yaw_delta_deg * 1.3), math.radians(-42.0), math.radians(42.0))
        pitch_rad = _clamp(math.radians(-ey * 14.0), math.radians(-22.0), math.radians(22.0))
        throttle = _clamp(0.45 + (desired_speed - 12.0) * 0.04, 0.25, 0.95)

        return safety_filter.apply(
            own_enu=own_enu,
            own_heading_deg=own_state.heading_deg,
            desired_heading_deg=desired_heading_deg,
            desired_alt_agl=desired_alt_agl,
            desired_airspeed_mps=desired_speed,
            hss_circles=hss_circles,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            throttle=throttle,
            lateral_accel_mps2=9.81 * math.tan(roll_rad),
            reason=f"ibvs_trk_{target.track_id}(ex={ex:+.2f},ey={ey:+.2f},sz={size_ratio:.3f})",
        )
