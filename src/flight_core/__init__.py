"""Fixed-wing flight control, Dubins HSS/geofence avoidance, and autonomous takeoff/landing."""

from src.flight_core.dubins_avoidance import (
    DubinsPath,
    GeofenceGuardian,
    HssCircle,
    compute_dubins_path,
    plan_hss_free_path,
)
from src.flight_core.mavlink_client import ArduPlaneClient, MissionWaypoint, PlaneState
from src.flight_core.takeoff_landing import (
    build_landing_mission,
    build_patrol_mission,
    build_takeoff_mission,
    execute_autonomous_landing,
    execute_autonomous_takeoff,
)

__all__ = [
    "ArduPlaneClient",
    "MissionWaypoint",
    "PlaneState",
    "DubinsPath",
    "HssCircle",
    "GeofenceGuardian",
    "compute_dubins_path",
    "plan_hss_free_path",
    "build_takeoff_mission",
    "build_patrol_mission",
    "build_landing_mission",
    "execute_autonomous_takeoff",
    "execute_autonomous_landing",
]
