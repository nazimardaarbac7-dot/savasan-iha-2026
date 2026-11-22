"""Local ENU / WGS84 coordinate transforms and 2D/3D competition geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence, Tuple

EARTH_RADIUS_M = 6371000.0
METERS_PER_DEG_LAT = 111111.0


@dataclass(frozen=True)
class Origin:
    """Reference WGS84 origin for local ENU (East, North, Up) conversions."""

    lat: float
    lon: float
    alt: float = 0.0

    @property
    def cos_lat(self) -> float:
        return max(1e-6, math.cos(math.radians(self.lat)))


def wgs84_to_enu(lat: float, lon: float, alt: float, origin: Origin) -> Tuple[float, float, float]:
    """Convert WGS84 (deg, deg, m) to local ENU (east_m, north_m, up_m)."""
    north = (lat - origin.lat) * METERS_PER_DEG_LAT
    east = (lon - origin.lon) * METERS_PER_DEG_LAT * origin.cos_lat
    up = alt - origin.alt
    return east, north, up


def enu_to_wgs84(east: float, north: float, up: float, origin: Origin) -> Tuple[float, float, float]:
    """Convert local ENU (east_m, north_m, up_m) to WGS84 (lat, lon, alt)."""
    lat = origin.lat + north / METERS_PER_DEG_LAT
    lon = origin.lon + east / (METERS_PER_DEG_LAT * origin.cos_lat)
    alt = origin.alt + up
    return lat, lon, alt


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle horizontal distance in meters between two WGS84 points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing in degrees [0, 360) from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return wrap_heading_deg(math.degrees(math.atan2(y, x)))


def wrap_angle_rad(rad: float) -> float:
    """Wrap an angle in radians into [-pi, pi]."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def wrap_heading_deg(deg: float) -> float:
    """Wrap a compass heading in degrees into [0, 360)."""
    return deg % 360.0


def heading_deg_to_enu_yaw_rad(heading_deg: float) -> float:
    """Convert compass heading (0=North, 90=East CW) to math ENU yaw (0=East, pi/2=North CCW)."""
    return wrap_angle_rad(math.radians(90.0 - heading_deg))


def enu_yaw_rad_to_heading_deg(yaw_rad: float) -> float:
    """Convert math ENU yaw (0=East CCW) to compass heading (0=North CW)."""
    return wrap_heading_deg(90.0 - math.degrees(yaw_rad))


def point_in_polygon_xy(x: float, y: float, polygon_xy: Sequence[Tuple[float, float]]) -> bool:
    """Ray-casting check for whether 2D point (x, y) lies inside polygon_xy."""
    n = len(polygon_xy)
    if n < 3:
        return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon_xy[i]
        xj, yj = polygon_xy[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def distance_point_to_segment_2d(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    """Minimum Euclidean distance from point (px, py) to segment (ax, ay)-(bx, by)."""
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def segment_intersects_circle_2d(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float, radius: float
) -> bool:
    """Return True if segment A->B enters or touches circle centered at (cx, cy)."""
    return distance_point_to_segment_2d(cx, cy, ax, ay, bx, by) <= radius


def polygon_centroid_xy(polygon_xy: Iterable[Tuple[float, float]]) -> Tuple[float, float]:
    """Compute arithmetic mean center of polygon vertices."""
    pts = list(polygon_xy)
    if not pts:
        return (0.0, 0.0)
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
