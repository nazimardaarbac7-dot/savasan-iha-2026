"""Multi-SITL rival fleet autopilot for TEKNOFEST Savasan IHA 3D simulation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.common.geo import Origin, wgs84_to_enu
from src.flight_core.dubins_avoidance import HssCircle
from src.flight_core.mavlink_client import ArduPlaneClient, PlaneState
from src.flight_core.takeoff_landing import build_patrol_mission, build_takeoff_mission


@dataclass(frozen=True)
class RivalPlaneSpec:
    """Launch and patrol profile for one autonomous rival UAV."""

    team_id: int
    endpoint: str
    cruise_alt_m: float
    cruise_airspeed_mps: float
    runway_heading_deg: float
    patrol_waypoints_enu: List[Tuple[float, float]]
    trim_throttle: float = 45.0


def load_arena_geometry(
    config_path: Optional[Path] = None,
) -> Tuple[Origin, List[Tuple[float, float]], List[HssCircle]]:
    """Load ENU origin, geofence polygon (XY meters), and active HSS circles from arena_config.json."""
    cfg_file = config_path or (_REPO_ROOT / "mock_server" / "arena_config.json")
    with cfg_file.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    orig_cfg = cfg["origin"]
    origin = Origin(lat=float(orig_cfg["lat"]), lon=float(orig_cfg["lon"]), alt=float(orig_cfg["alt"]))

    poly_xy: List[Tuple[float, float]] = []
    for pt in cfg["geofence"]["polygon"]:
        e, n, _ = wgs84_to_enu(float(pt["lat"]), float(pt["lon"]), 0.0, origin)
        poly_xy.append((e, n))

    hss_circles = [
        HssCircle(
            zone_id=int(z["id"]),
            cx=float(z["local_enu_xy"][0]),
            cy=float(z["local_enu_xy"][1]),
            radius_m=float(z["hssYaricap"]),
        )
        for z in cfg.get("hss_zones", [])
        if z.get("active", True)
    ]
    return origin, poly_xy, hss_circles


def default_rival_specs() -> List[RivalPlaneSpec]:
    """Return non-overlapping HSS-free patrol specs for rival_zephyr_1 and rival_zephyr_2."""
    return [
        RivalPlaneSpec(
            team_id=2,
            endpoint="tcp:127.0.0.1:5773",
            cruise_alt_m=85.0,
            cruise_airspeed_mps=13.5,
            runway_heading_deg=352.0,
            patrol_waypoints_enu=[
                (60.0, 220.0),
                (260.0, 260.0),
                (310.0, 60.0),
                (90.0, 50.0),
            ],
        ),
        RivalPlaneSpec(
            team_id=3,
            endpoint="tcp:127.0.0.1:5783",
            cruise_alt_m=100.0,
            cruise_airspeed_mps=13.5,
            runway_heading_deg=8.0,
            patrol_waypoints_enu=[
                (-80.0, -70.0),
                (-310.0, -50.0),
                (-310.0, -270.0),
                (-70.0, -250.0),
            ],
        ),
    ]


class RivalFleetController:
    """Connects, launches, and puts rival SITL aircraft onto continuous HSS-free patrols."""

    def __init__(
        self,
        specs: Optional[Sequence[RivalPlaneSpec]] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        self.specs = list(specs) if specs is not None else default_rival_specs()
        self.origin, self.polygon_xy, self.hss_circles = load_arena_geometry(config_path)
        self.clients: Dict[int, ArduPlaneClient] = {}

    def connect_all(self, timeout_s: float = 25.0) -> None:
        for spec in self.specs:
            if spec.team_id in self.clients:
                continue
            client = ArduPlaneClient(spec.endpoint)
            client.connect(timeout_s=timeout_s)
            self.clients[spec.team_id] = client

    def launch_all(self, timeout_s: float = 110.0, stagger_s: float = 3.5) -> Dict[int, PlaneState]:
        """Launch all rivals with runway stagger, then assign HSS-free looping patrols."""
        self.connect_all(timeout_s=25.0)

        for spec in self.specs:
            client = self.clients[spec.team_id]
            client.set_param("AIRSPEED_CRUISE", spec.cruise_airspeed_mps)
            client.set_param("TRIM_THROTTLE", spec.trim_throttle)
            client.set_param("WP_RADIUS", 35.0)
            mission = build_takeoff_mission(
                self.origin,
                runway_heading_deg=spec.runway_heading_deg,
                target_alt_m=spec.cruise_alt_m,
            )
            client.upload_mission(mission)
            client.set_current_mission_seq(1)
            if not client.set_mode("AUTO"):
                raise RuntimeError(f"Rival team {spec.team_id} failed to enter AUTO")

        # Staggered arming avoids runway collision between parallel spawn slots
        for idx, spec in enumerate(self.specs):
            client = self.clients[spec.team_id]
            if not client.arm(force=True):
                raise RuntimeError(f"Rival team {spec.team_id} failed to arm")
            if idx < len(self.specs) - 1:
                time.sleep(stagger_s)

        # Wait until every rival climbs safely into the air
        deadline = time.monotonic() + timeout_s
        airborne_states: Dict[int, PlaneState] = {}
        while time.monotonic() < deadline:
            ready = True
            for spec in self.specs:
                st = self.clients[spec.team_id].get_state()
                airborne_states[spec.team_id] = st
                if st.alt_agl < spec.cruise_alt_m * 0.72 or st.airspeed < 11.0:
                    ready = False
            if ready:
                break
            time.sleep(0.5)
        else:
            status_dump = {
                tid: (round(s.alt_agl, 1), round(s.airspeed, 1), s.mode) for tid, s in airborne_states.items()
            }
            raise TimeoutError(f"Rivals failed to climb within {timeout_s}s: {status_dump}")

        # Switch every airborne rival onto its HSS-free continuous patrol mission
        for spec in self.specs:
            client = self.clients[spec.team_id]
            st = client.get_state()
            east, north, _ = wgs84_to_enu(st.lat, st.lon, st.alt_agl, self.origin)
            patrol = build_patrol_mission(
                origin=self.origin,
                start_enu=(east, north),
                start_heading_deg=st.heading_deg,
                patrol_waypoints_enu=spec.patrol_waypoints_enu,
                hss_circles=self.hss_circles,
                polygon_xy=self.polygon_xy,
                cruise_alt_m=spec.cruise_alt_m,
            )
            client.upload_mission(patrol)
            client.set_current_mission_seq(1)
            client.set_mode("AUTO")
            airborne_states[spec.team_id] = client.get_state()

        return airborne_states

    def get_states(self) -> Dict[int, PlaneState]:
        return {tid: client.get_state() for tid, client in self.clients.items()}

    def close(self) -> None:
        for client in self.clients.values():
            client.close()
        self.clients.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch rival UAVs onto autonomous HSS-free patrols.")
    parser.add_argument("--config", default=None, help="Path to arena_config.json")
    parser.add_argument("--hold", action="store_true", help="Keep process alive reporting rival states")
    args = parser.parse_args()

    ctrl = RivalFleetController(config_path=Path(args.config) if args.config else None)
    try:
        states = ctrl.launch_all()
        for tid, st in sorted(states.items()):
            print(
                f"[rival_autopilot] team={tid} airborne alt={st.alt_agl:.1f}m "
                f"aspd={st.airspeed:.1f}m/s mode={st.mode}",
                flush=True,
            )
        if args.hold:
            while True:
                time.sleep(5.0)
    finally:
        ctrl.close()


if __name__ == "__main__":
    main()
