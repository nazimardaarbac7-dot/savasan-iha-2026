"""Fixed-wing 2D/3D Dubins path generator, HSS avoidance, and 3D geofence guardian."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

from src.common.geo import (
    distance_point_to_segment_2d,
    point_in_polygon_xy,
    polygon_centroid_xy,
    segment_intersects_circle_2d,
    wrap_angle_rad,
)


@dataclass(frozen=True)
class HssCircle:
    """Active circular Air Defense System (HSS) exclusion cylinder in local ENU meters."""

    zone_id: int
    cx: float
    cy: float
    radius_m: float


@dataclass(frozen=True)
class DubinsPath:
    """Curvature-constrained fixed-wing Dubins path in ENU meters."""

    mode: str
    length_m: float
    waypoints_xy: List[Tuple[float, float]]


def _mod2pi(theta: float) -> float:
    return theta % (2.0 * math.pi)


def _csc_lsl(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    tmp = d + math.sin(alpha) - math.sin(beta)
    p2 = 2.0 + d * d - 2.0 * math.cos(alpha - beta) + 2.0 * d * (math.sin(alpha) - math.sin(beta))
    if p2 < 0.0:
        return None
    p = math.sqrt(p2)
    t = _mod2pi(-alpha + math.atan2(math.cos(beta) - math.cos(alpha), tmp))
    q = _mod2pi(beta - math.atan2(math.cos(beta) - math.cos(alpha), tmp))
    return t, p, q


def _csc_rsr(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    tmp = d - math.sin(alpha) + math.sin(beta)
    p2 = 2.0 + d * d - 2.0 * math.cos(alpha - beta) + 2.0 * d * (math.sin(beta) - math.sin(alpha))
    if p2 < 0.0:
        return None
    p = math.sqrt(p2)
    t = _mod2pi(alpha - math.atan2(math.cos(alpha) - math.cos(beta), tmp))
    q = _mod2pi(-beta + math.atan2(math.cos(alpha) - math.cos(beta), tmp))
    return t, p, q


def _csc_lsr(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    p2 = -2.0 + d * d + 2.0 * math.cos(alpha - beta) + 2.0 * d * (math.sin(alpha) + math.sin(beta))
    if p2 < 0.0:
        return None
    p = math.sqrt(p2)
    t_ang = math.atan2(-math.cos(alpha) - math.cos(beta), d + math.sin(alpha) + math.sin(beta)) - math.atan2(-2.0, p)
    t = _mod2pi(-alpha + t_ang)
    q = _mod2pi(-_mod2pi(beta) + t_ang)
    return t, p, q


def _csc_rsl(alpha: float, beta: float, d: float) -> Optional[Tuple[float, float, float]]:
    p2 = d * d - 2.0 + 2.0 * math.cos(alpha - beta) - 2.0 * d * (math.sin(alpha) + math.sin(beta))
    if p2 < 0.0:
        return None
    p = math.sqrt(p2)
    t_ang = math.atan2(math.cos(alpha) + math.cos(beta), d - math.sin(alpha) - math.sin(beta)) - math.atan2(2.0, p)
    t = _mod2pi(alpha - t_ang)
    q = _mod2pi(beta - t_ang)
    return t, p, q


_DUBINS_BUILDERS = {
    "LSL": _csc_lsl,
    "RSR": _csc_rsr,
    "LSR": _csc_lsr,
    "RSL": _csc_rsl,
}


def _step_segment(x: float, y: float, yaw: float, length: float, seg_type: str, r: float) -> Tuple[float, float, float]:
    if seg_type == "S":
        return x + length * math.cos(yaw), y + length * math.sin(yaw), yaw
    if seg_type == "L":
        new_yaw = yaw + length / r
        return x + r * (math.sin(new_yaw) - math.sin(yaw)), y - r * (math.cos(new_yaw) - math.cos(yaw)), new_yaw
    # R
    new_yaw = yaw - length / r
    return x - r * (math.sin(new_yaw) - math.sin(yaw)), y + r * (math.cos(new_yaw) - math.cos(yaw)), new_yaw


def compute_dubins_path(
    start_xyh: Tuple[float, float, float],
    goal_xyh: Tuple[float, float, float],
    turn_radius_m: float = 55.0,
    step_m: float = 20.0,
) -> DubinsPath:
    """Compute shortest CSC Dubins curve (yaw in ENU radians: 0=East, +pi/2=North)."""
    sx, sy, syaw = start_xyh
    gx, gy, gyaw = goal_xyh
    dx, dy = gx - sx, gy - sy
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return DubinsPath(mode="S", length_m=0.0, waypoints_xy=[(gx, gy)])

    theta = math.atan2(dy, dx)
    d = dist / turn_radius_m
    alpha = _mod2pi(syaw - theta)
    beta = _mod2pi(gyaw - theta)

    best_mode = None
    best_tpq = None
    best_cost = float("inf")
    for mode, fn in _DUBINS_BUILDERS.items():
        res = fn(alpha, beta, d)
        if res is None:
            continue
        cost = sum(res)
        if cost < best_cost:
            best_cost = cost
            best_mode = mode
            best_tpq = res

    if best_mode is None or best_tpq is None:
        return DubinsPath(mode="STRAIGHT", length_m=dist, waypoints_xy=[(sx, sy), (gx, gy)])

    seg_lengths = [best_tpq[0] * turn_radius_m, best_tpq[1] * turn_radius_m, best_tpq[2] * turn_radius_m]
    total_len = sum(seg_lengths)
    points: List[Tuple[float, float]] = [(sx, sy)]
    cx, cy, cyaw = sx, sy, syaw
    for seg_type, seg_len in zip(best_mode, seg_lengths):
        if seg_len <= 1e-3:
            continue
        n_steps = max(1, int(math.ceil(seg_len / step_m)))
        ds = seg_len / n_steps
        for _ in range(n_steps):
            cx, cy, cyaw = _step_segment(cx, cy, cyaw, ds, seg_type, turn_radius_m)
            points.append((cx, cy))
    if math.hypot(points[-1][0] - gx, points[-1][1] - gy) > 1.0:
        points.append((gx, gy))
    return DubinsPath(mode=best_mode, length_m=total_len, waypoints_xy=points)


def _path_clears_obstacles(
    points: Sequence[Tuple[float, float]],
    hss_circles: Sequence[HssCircle],
    safety_margin_m: float,
    polygon_xy: Optional[Sequence[Tuple[float, float]]] = None,
) -> bool:
    for i in range(len(points)):
        px, py = points[i]
        if polygon_xy and not point_in_polygon_xy(px, py, polygon_xy):
            return False
        if i == 0:
            continue
        ax, ay = points[i - 1]
        for hss in hss_circles:
            if segment_intersects_circle_2d(ax, ay, px, py, hss.cx, hss.cy, hss.radius_m + safety_margin_m):
                return False
    return True


def _circle_bypass_shoulders(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    hss: HssCircle,
    clearance_r: float,
    side: int,
) -> List[Tuple[float, float]]:
    """Build 3 shoulder waypoints around an HSS circle on left (+1) or right (-1) side."""
    vx, vy = bx - ax, by - ay
    norm = math.hypot(vx, vy) or 1.0
    ux, uy = vx / norm, vy / norm
    # Perpendicular unit vector (left for side=+1, right for side=-1)
    nx, ny = -uy * side, ux * side
    mid_ang = math.atan2(ny, nx)
    # Order shoulders from start-side to goal-side around the circle (+55 -> 0 -> -55 * side)
    shoulders = []
    for delta_deg in (55.0 * side, 0.0, -55.0 * side):
        ang = mid_ang + math.radians(delta_deg)
        shoulders.append((hss.cx + clearance_r * math.cos(ang), hss.cy + clearance_r * math.sin(ang)))
    return shoulders


def _recursive_detour(
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    hss_circles: Sequence[HssCircle],
    safety_margin_m: float,
    polygon_xy: Optional[Sequence[Tuple[float, float]]],
    depth: int = 0,
) -> Optional[List[Tuple[float, float]]]:
    ax, ay = start_xy
    bx, by = goal_xy

    # Find first blocking HSS along segment A->B
    blocking: Optional[HssCircle] = None
    best_proj = float("inf")
    vx, vy = bx - ax, by - ay
    seg_len = math.hypot(vx, vy) or 1.0
    for hss in hss_circles:
        if segment_intersects_circle_2d(ax, ay, bx, by, hss.cx, hss.cy, hss.radius_m + safety_margin_m):
            proj = ((hss.cx - ax) * vx + (hss.cy - ay) * vy) / seg_len
            if proj < best_proj:
                best_proj = proj
                blocking = hss

    if blocking is None:
        if polygon_xy and (
            not point_in_polygon_xy(ax, ay, polygon_xy) or not point_in_polygon_xy(bx, by, polygon_xy)
        ):
            return None
        return [start_xy, goal_xy]

    if depth >= 3:
        return None

    clearance_r = blocking.radius_m + safety_margin_m + 22.0
    candidates: List[List[Tuple[float, float]]] = []
    for side in (1, -1):
        shoulders = _circle_bypass_shoulders(ax, ay, bx, by, blocking, clearance_r, side)
        if polygon_xy and any(not point_in_polygon_xy(px, py, polygon_xy) for px, py in shoulders):
            continue
        chain = [start_xy] + shoulders + [goal_xy]
        full_pts: List[Tuple[float, float]] = [start_xy]
        valid = True
        for i in range(len(chain) - 1):
            sub = _recursive_detour(
                chain[i], chain[i + 1], hss_circles, safety_margin_m, polygon_xy, depth + 1
            )
            if sub is None:
                valid = False
                break
            full_pts.extend(sub[1:])
        if valid and _path_clears_obstacles(full_pts, hss_circles, safety_margin_m, polygon_xy):
            candidates.append(full_pts)

    if not candidates:
        return None

    def path_len(pts: Sequence[Tuple[float, float]]) -> float:
        return sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts)))

    return min(candidates, key=path_len)


def _prune_collinear_close(pts: Sequence[Tuple[float, float]], min_spacing_m: float = 20.0) -> List[Tuple[float, float]]:
    if len(pts) <= 2:
        return list(pts)
    out = [pts[0]]
    for pt in pts[1:-1]:
        if math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) >= min_spacing_m:
            out.append(pt)
    out.append(pts[-1])
    return out


def _push_outside_hss(
    pt: Tuple[float, float],
    hss_circles: Sequence[HssCircle],
    min_clearance_m: float,
) -> Tuple[float, float]:
    px, py = pt
    for hss in hss_circles:
        dx, dy = px - hss.cx, py - hss.cy
        d = math.hypot(dx, dy)
        req = hss.radius_m + min_clearance_m
        if d < req:
            ux, uy = (dx / d, dy / d) if d > 1e-6 else (1.0, 0.0)
            px = hss.cx + ux * (req + 5.0)
            py = hss.cy + uy * (req + 5.0)
    return (px, py)


def plan_hss_free_path(
    start_xy: Tuple[float, float],
    start_yaw_enu_rad: float,
    goal_xy: Tuple[float, float],
    hss_circles: Sequence[HssCircle],
    turn_radius_m: float = 55.0,
    safety_margin_m: float = 30.0,
    polygon_xy: Optional[Sequence[Tuple[float, float]]] = None,
    step_m: float = 20.0,
) -> DubinsPath:
    """Plan a curvature-feasible fixed-wing Dubins path avoiding all active HSS cylinders."""
    goal_xy = _push_outside_hss(goal_xy, hss_circles, safety_margin_m)
    goal_yaw = math.atan2(goal_xy[1] - start_xy[1], goal_xy[0] - start_xy[0])
    direct = compute_dubins_path(
        (start_xy[0], start_xy[1], start_yaw_enu_rad),
        (goal_xy[0], goal_xy[1], goal_yaw),
        turn_radius_m=turn_radius_m,
        step_m=step_m,
    )
    if _path_clears_obstacles(direct.waypoints_xy, hss_circles, safety_margin_m, polygon_xy):
        return direct

    detour_nodes = _recursive_detour(start_xy, goal_xy, hss_circles, safety_margin_m, polygon_xy)
    if detour_nodes is None:
        # Relax geofence boundary slightly only as last resort; still bypass HSS
        detour_nodes = _recursive_detour(start_xy, goal_xy, hss_circles, safety_margin_m * 0.7, None)
    if detour_nodes is None:
        return direct

    detour_nodes = _prune_collinear_close(detour_nodes, min_spacing_m=25.0)
    smoothed: List[Tuple[float, float]] = [detour_nodes[0]]
    total_len = 0.0
    cur_yaw = start_yaw_enu_rad
    for i in range(1, len(detour_nodes)):
        ax, ay = detour_nodes[i - 1]
        bx, by = detour_nodes[i]
        if i < len(detour_nodes) - 1:
            nx, ny = detour_nodes[i + 1]
            out_yaw = math.atan2(ny - by, nx - bx)
        else:
            out_yaw = math.atan2(by - ay, bx - ax)
        seg_dubins = compute_dubins_path(
            (ax, ay, cur_yaw),
            (bx, by, out_yaw),
            turn_radius_m=turn_radius_m,
            step_m=step_m,
        )
        if _path_clears_obstacles(seg_dubins.waypoints_xy, hss_circles, safety_margin_m * 0.85, polygon_xy):
            smoothed.extend(seg_dubins.waypoints_xy[1:])
            total_len += seg_dubins.length_m
        else:
            smoothed.append((bx, by))
            total_len += math.hypot(bx - ax, by - ay)
        cur_yaw = out_yaw

    return DubinsPath(mode="DUBINS_HSS_DETOUR", length_m=total_len, waypoints_xy=_prune_collinear_close(smoothed, 15.0))


class GeofenceGuardian:
    """Keeps the fixed-wing UAV safely inside 3D horizontal and vertical competition bounds."""

    def __init__(
        self,
        polygon_xy: Sequence[Tuple[float, float]],
        min_alt_m: float = 30.0,
        max_alt_m: float = 250.0,
        horiz_margin_m: float = 65.0,
        alt_margin_m: float = 15.0,
    ) -> None:
        self.polygon_xy = list(polygon_xy)
        self.min_alt_m = min_alt_m
        self.max_alt_m = max_alt_m
        self.horiz_margin_m = horiz_margin_m
        self.alt_margin_m = alt_margin_m
        self.centroid_xy = polygon_centroid_xy(self.polygon_xy)

    def min_distance_to_boundary_m(self, x: float, y: float) -> float:
        n = len(self.polygon_xy)
        if n < 3:
            return float("inf")
        best = float("inf")
        for i in range(n):
            ax, ay = self.polygon_xy[i]
            bx, by = self.polygon_xy[(i + 1) % n]
            best = min(best, distance_point_to_segment_2d(x, y, ax, ay, bx, by))
        return best

    def check_and_recover(
        self,
        x: float,
        y: float,
        alt_agl: float,
        check_min_alt: bool = True,
    ) -> Tuple[bool, Optional[Tuple[float, float, float]]]:
        """Return (is_safe, recovery_enu_xyz_or_none)."""
        inside = point_in_polygon_xy(x, y, self.polygon_xy)
        edge_dist = self.min_distance_to_boundary_m(x, y)
        horiz_safe = inside and (edge_dist >= self.horiz_margin_m)

        safe_min_alt = self.min_alt_m + self.alt_margin_m
        safe_max_alt = self.max_alt_m - self.alt_margin_m
        vert_safe = (alt_agl <= safe_max_alt) and (not check_min_alt or alt_agl >= safe_min_alt)

        if horiz_safe and vert_safe:
            return True, None

        cx, cy = self.centroid_xy
        dx, dy = cx - x, cy - y
        norm = math.hypot(dx, dy) or 1.0
        step = min(norm, 220.0) if not horiz_safe else 0.0
        target_x = x + (dx / norm) * step
        target_y = y + (dy / norm) * step
        target_alt = max(safe_min_alt + 10.0, min(safe_max_alt - 10.0, alt_agl))
        return False, (target_x, target_y, target_alt)
