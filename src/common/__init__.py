"""Shared geometry and TEKNOFEST server communication utilities."""

from src.common.geo import (
    Origin,
    bearing_deg,
    distance_point_to_segment_2d,
    enu_to_wgs84,
    haversine_m,
    point_in_polygon_xy,
    segment_intersects_circle_2d,
    wgs84_to_enu,
    wrap_angle_rad,
    wrap_heading_deg,
)
from src.common.server_client import CompetitionServerClient

__all__ = [
    "Origin",
    "wgs84_to_enu",
    "enu_to_wgs84",
    "haversine_m",
    "bearing_deg",
    "wrap_angle_rad",
    "wrap_heading_deg",
    "point_in_polygon_xy",
    "distance_point_to_segment_2d",
    "segment_intersects_circle_2d",
    "CompetitionServerClient",
]
