"""3D-to-2D Camera Projection & Telemetry-Visual Sensor Fusion Gate.

Projects 20 Hz Physical Particle Filter 3D rival estimates (E, N, U) through
ownship's live 3D attitude (roll, pitch, heading) and nose-camera pinhole model
onto the 640x480 image plane to:
  1. Associate visual detections (YOLO or pixel) to exact 3D rival team IDs
     purely via 3D geometry (color-independent).
  2. Reject false-positive detections (ground objects, HSS cylinders, people,
     birds, clouds) when no rival UAV lies near the detected camera ray or
     when the bounding box scale contradicts the 3D range.
  3. Continuously audit an active lock-on across multi-second 1 Hz telemetry
     updates and abort the lock if the tracked visual box diverges beyond the
     allowed angular tolerance from the locked rival's 3D position.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

from src.flight_core.mavlink_client import PlaneState
from src.guidance.target_selector import RivalTrack
from src.vision.tracker import TrackedTarget


@dataclass(frozen=True)
class ProjectedRival:
    """3D rival projected into ownship nose-camera coordinates."""

    team_id: int
    rival: RivalTrack
    u_px: float
    v_px: float
    depth_m: float
    range_3d_m: float
    expected_w_px: float
    ray_cam_xyz: Tuple[float, float, float]  # unit ray in (Forward, Right, Down)


@dataclass(frozen=True)
class FusionMatch:
    """Result of verifying a 2D visual detection against 3D telemetry."""

    verified: bool
    rival: Optional[RivalTrack]
    team_id: Optional[int]
    angular_error_deg: float
    pixel_error_px: float
    reason: str


def camera_focal_px(frame_width: int, hfov_rad: float = 0.88) -> float:
    """Compute pinhole focal length in pixels from horizontal FOV."""
    return (0.5 * max(1.0, float(frame_width))) / max(1e-4, math.tan(0.5 * hfov_rad))


def pixel_to_camera_ray(
    u_px: float,
    v_px: float,
    frame_shape: Tuple[int, int],
    hfov_rad: float = 0.88,
) -> Tuple[float, float, float]:
    """Convert image pixel (u, v) to a unit 3D ray in camera (Forward, Right, Down) frame."""
    h, w = frame_shape[:2]
    fx = camera_focal_px(w, hfov_rad)
    cx0 = 0.5 * float(w)
    cy0 = 0.5 * float(h)
    rx = 1.0
    ry = (float(u_px) - cx0) / fx
    rz = (float(v_px) - cy0) / fx
    norm = math.sqrt(rx * rx + ry * ry + rz * rz) or 1.0
    return (rx / norm, ry / norm, rz / norm)


def project_rival_to_camera(
    rival: RivalTrack,
    own_enu: Tuple[float, float, float],
    own_state: PlaneState,
    frame_shape: Tuple[int, int],
    hfov_rad: float = 0.88,
    assumed_wingspan_m: float = 1.5,
) -> Optional[ProjectedRival]:
    """Project a 3D ENU RivalTrack into ownship's roll/pitch/yaw-compensated nose camera."""
    ox, oy, oz = own_enu
    de = rival.east_m - ox
    dn = rival.north_m - oy
    du = rival.alt_agl - oz
    range_3d = math.sqrt(de * de + dn * dn + du * du)
    if range_3d < 1.5:
        return None

    # World ENU -> NED (North, East, Down)
    vn = dn
    ve = de
    vd = -du

    # 1. Yaw (compass heading CW from North)
    psi = math.radians(own_state.heading_deg % 360.0)
    c_psi, s_psi = math.cos(psi), math.sin(psi)
    x1 = c_psi * vn + s_psi * ve
    y1 = -s_psi * vn + c_psi * ve
    z1 = vd

    # 2. Pitch (ArduPlane positive nose-up)
    theta = float(own_state.pitch_rad) if abs(own_state.pitch_rad) > 1e-6 else math.radians(own_state.pitch_deg)
    c_th, s_th = math.cos(theta), math.sin(theta)
    x2 = c_th * x1 - s_th * z1
    y2 = y1
    z2 = s_th * x1 + c_th * z1

    # 3. Roll (ArduPlane positive right-wing-down)
    phi = float(own_state.roll_rad) if abs(own_state.roll_rad) > 1e-6 else math.radians(own_state.roll_deg)
    c_ph, s_ph = math.cos(phi), math.sin(phi)
    xb = x2  # Forward depth
    yb = c_ph * y2 + s_ph * z2  # Right
    zb = -s_ph * y2 + c_ph * z2  # Down

    if xb <= 1.5:
        return None  # Behind or co-planar with nose camera

    h, w = frame_shape[:2]
    fx = camera_focal_px(w, hfov_rad)
    u_px = 0.5 * float(w) + fx * (yb / xb)
    v_px = 0.5 * float(h) + fx * (zb / xb)
    expected_w = fx * assumed_wingspan_m / xb

    inv_r = 1.0 / range_3d
    return ProjectedRival(
        team_id=int(rival.team_id),
        rival=rival,
        u_px=u_px,
        v_px=v_px,
        depth_m=xb,
        range_3d_m=range_3d,
        expected_w_px=expected_w,
        ray_cam_xyz=(xb * inv_r, yb * inv_r, zb * inv_r),
    )


def ray_angle_deg(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    """Return 3D angle in degrees between two unit vectors."""
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    return math.degrees(math.acos(dot))


class TelemetryVisualFusionGate:
    """Verifies 2D camera detections against 20 Hz 3D Particle Filter projections."""

    def __init__(
        self,
        hfov_rad: float = 0.88,
        max_acquire_angle_deg: float = 16.0,
        max_hold_angle_deg: float = 19.0,
        max_mismatch_s: float = 0.75,
        max_range_m: float = 650.0,
        allow_passthrough_without_telemetry: bool = True,
    ) -> None:
        self.hfov_rad = float(hfov_rad)
        self.max_acquire_angle_deg = float(max_acquire_angle_deg)
        self.max_hold_angle_deg = float(max_hold_angle_deg)
        self.max_mismatch_s = float(max_mismatch_s)
        self.max_range_m = float(max_range_m)
        self.allow_passthrough_without_telemetry = bool(allow_passthrough_without_telemetry)

        self._held_team_id: Optional[int] = None
        self._mismatch_since: Optional[float] = None
        self.rejected_false_positives: int = 0
        self.aborted_drift_locks: int = 0

    def reset_hold(self) -> None:
        self._held_team_id = None
        self._mismatch_since = None

    def match_and_verify(
        self,
        vis: TrackedTarget,
        rivals: Sequence[RivalTrack],
        own_enu: Tuple[float, float, float],
        own_state: PlaneState,
        frame_shape: Tuple[int, int],
    ) -> FusionMatch:
        """Associate and validate a 2D visual track against 3D projected rival positions."""
        if not rivals:
            if self.allow_passthrough_without_telemetry:
                return FusionMatch(True, None, None, 0.0, 0.0, "no_telemetry_passthrough")
            return FusionMatch(False, None, None, 180.0, 9999.0, "no_telemetry")

        vis_ray = pixel_to_camera_ray(vis.cx, vis.cy, frame_shape, self.hfov_rad)
        low_label = (vis.label or "").lower()

        best_proj: Optional[ProjectedRival] = None
        best_ang = float("inf")
        best_px = float("inf")
        best_cost = float("inf")

        for r in rivals:
            proj = project_rival_to_camera(r, own_enu, own_state, frame_shape, self.hfov_rad)
            if proj is None or proj.range_3d_m > self.max_range_m:
                continue
            ang_err = ray_angle_deg(vis_ray, proj.ray_cam_xyz)
            px_err = math.hypot(vis.cx - proj.u_px, vis.cy - proj.v_px)

            # Pure 3D ray angle dominates; tiny color tie-breaker (-2.5 deg) helps only when
            # two Gazebo rivals visually overlap in the exact same cone.
            color_tie = 0.0
            if (
                ("crimson" in low_label and r.team_id in (2, 9))
                or ("amber" in low_label and r.team_id in (3, 8))
                or ("magenta" in low_label and r.team_id in (4, 7))
                or ("orange" in low_label and r.team_id == 5)
                or ("violet" in low_label and r.team_id == 6)
            ):
                color_tie = -2.5

            cost = ang_err + 0.012 * proj.range_3d_m + color_tie
            if cost < best_cost:
                best_cost = cost
                best_proj = proj
                best_ang = ang_err
                best_px = px_err

        if best_proj is None or best_ang > self.max_acquire_angle_deg:
            self.rejected_false_positives += 1
            return FusionMatch(
                verified=False,
                rival=None,
                team_id=None,
                angular_error_deg=best_ang if math.isfinite(best_ang) else 180.0,
                pixel_error_px=best_px if math.isfinite(best_px) else 9999.0,
                reason=f"ray_mismatch({best_ang:.1f}deg>{self.max_acquire_angle_deg:.0f}deg)",
            )

        # Apparent scale sanity gate: reject huge foreground false positives (e.g. close red HSS wall)
        # when the matched rival is far away (> 90m).
        if best_proj.depth_m > 90.0:
            max_plausible_w = max(115.0, 6.0 * best_proj.expected_w_px)
            if vis.w > max_plausible_w:
                self.rejected_false_positives += 1
                return FusionMatch(
                    verified=False,
                    rival=None,
                    team_id=None,
                    angular_error_deg=best_ang,
                    pixel_error_px=best_px,
                    reason=f"scale_mismatch(w={vis.w:.0f}px>max={max_plausible_w:.0f}px@d={best_proj.depth_m:.0f}m)",
                )

        return FusionMatch(
            verified=True,
            rival=best_proj.rival,
            team_id=best_proj.team_id,
            angular_error_deg=best_ang,
            pixel_error_px=best_px,
            reason="verified_3d_projection",
        )

    def audit_active_lock(
        self,
        locked_team_id: int,
        vis: TrackedTarget,
        rivals: Sequence[RivalTrack],
        own_enu: Tuple[float, float, float],
        own_state: PlaneState,
        frame_shape: Tuple[int, int],
        now_mono: float,
    ) -> Tuple[bool, float]:
        """Audit an ongoing lock-on over time; return False if box drifts from 3D rival for >= max_mismatch_s."""
        if not rivals:
            return True, 0.0

        if self._held_team_id != locked_team_id:
            self._held_team_id = locked_team_id
            self._mismatch_since = None

        rival = next((r for r in rivals if int(r.team_id) == int(locked_team_id)), None)
        if rival is None:
            # Rival vanished from telemetry while we were locking onto it
            if self._mismatch_since is None:
                self._mismatch_since = now_mono
            if (now_mono - self._mismatch_since) >= self.max_mismatch_s:
                self.aborted_drift_locks += 1
                self.reset_hold()
                return False, 180.0
            return True, 180.0

        proj = project_rival_to_camera(rival, own_enu, own_state, frame_shape, self.hfov_rad)
        if proj is None:
            ang_err = 180.0
        else:
            vis_ray = pixel_to_camera_ray(vis.cx, vis.cy, frame_shape, self.hfov_rad)
            ang_err = ray_angle_deg(vis_ray, proj.ray_cam_xyz)

        if ang_err <= self.max_hold_angle_deg:
            self._mismatch_since = None
            return True, ang_err

        if self._mismatch_since is None:
            self._mismatch_since = now_mono
        if (now_mono - self._mismatch_since) >= self.max_mismatch_s:
            self.aborted_drift_locks += 1
            self.reset_hold()
            return False, ang_err
        return True, ang_err
