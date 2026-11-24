"""Deterministic priority Behavior Tree orchestrating all competition flight modes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Callable, List, Optional, Sequence as TypingSequence, Tuple

from src.common.geo import Origin
from src.flight_core.dubins_avoidance import HssCircle
from src.flight_core.mavlink_client import PlaneState
from src.guidance.apn_guidance import APNGuidance, GuidanceCommand, HssAndFenceSafetyFilter
from src.guidance.evasion import EvasionPlanner, TailThreatDetector, ThreatAssessment
from src.guidance.target_selector import RivalTrack, TargetScore, TargetSelector


class Status(str, Enum):
    """Behavior tree node execution status."""

    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RUNNING = "RUNNING"


class BTNode:
    """Base behavior tree node."""

    def __init__(self, name: str) -> None:
        self.name = name

    def tick(self, bb: "AutonomyBlackboard") -> Status:
        raise NotImplementedError


class Selector(BTNode):
    """Tries child branches in priority order until one returns SUCCESS or RUNNING."""

    def __init__(self, name: str, children: TypingSequence[BTNode]) -> None:
        super().__init__(name)
        self.children = list(children)

    def tick(self, bb: "AutonomyBlackboard") -> Status:
        for child in self.children:
            st = child.tick(bb)
            if st != Status.FAILURE:
                return st
        return Status.FAILURE


class Sequence(BTNode):
    """Runs child nodes left-to-right while each succeeds."""

    def __init__(self, name: str, children: TypingSequence[BTNode]) -> None:
        super().__init__(name)
        self.children = list(children)

    def tick(self, bb: "AutonomyBlackboard") -> Status:
        for child in self.children:
            st = child.tick(bb)
            if st != Status.SUCCESS:
                return st
        return Status.SUCCESS


class ConditionNode(BTNode):
    """Evaluates a boolean predicate on the blackboard."""

    def __init__(self, name: str, predicate: Callable[["AutonomyBlackboard"], bool]) -> None:
        super().__init__(name)
        self.predicate = predicate

    def tick(self, bb: "AutonomyBlackboard") -> Status:
        return Status.SUCCESS if self.predicate(bb) else Status.FAILURE


class ActionNode(BTNode):
    """Executes an action callback returning a Status."""

    def __init__(self, name: str, fn: Callable[["AutonomyBlackboard"], Status]) -> None:
        super().__init__(name)
        self.fn = fn

    def tick(self, bb: "AutonomyBlackboard") -> Status:
        return self.fn(bb)


DEFAULT_PATROL_WAYPOINTS: List[Tuple[float, float]] = [
    (0.0, 260.0),
    (250.0, 220.0),
    (250.0, -40.0),
    (-10.0, -240.0),
    (-280.0, -180.0),
    (-260.0, 30.0),
]


@dataclass
class AutonomyBlackboard:
    """Shared state read and updated by every Behavior Tree tick."""

    own_state: PlaneState
    own_enu: Tuple[float, float, float]
    rivals: List[RivalTrack] = field(default_factory=list)
    hss_circles: List[HssCircle] = field(default_factory=list)
    last_locked_team_id: Optional[int] = None
    active_target_id: Optional[int] = None
    pursuit_enabled: bool = True
    visual_lock_command: Optional[GuidanceCommand] = None
    kamikaze_command: Optional[GuidanceCommand] = None
    landing_requested: bool = False
    emergency_rtl: bool = False
    min_battery_pct: int = 18
    patrol_waypoints_enu: List[Tuple[float, float]] = field(default_factory=lambda: list(DEFAULT_PATROL_WAYPOINTS))
    patrol_index: int = 0
    now_s: Optional[float] = None
    # Outputs populated on each tick
    active_branch: str = "SafePatrol"
    command: Optional[GuidanceCommand] = None
    selected_target: Optional[TargetScore] = None
    threat: Optional[ThreatAssessment] = None


@dataclass(frozen=True)
class MissionTickResult:
    """Structured decision output of a single Behavior Tree evaluation."""

    active_branch: str
    command: GuidanceCommand
    selected_target: Optional[TargetScore]
    threat: Optional[ThreatAssessment]


class MissionAutonomyTree:
    """Priority Behavior Tree for TEKNOFEST Savasan IHA autonomous missions."""

    def __init__(
        self,
        origin: Origin,
        polygon_xy: TypingSequence[Tuple[float, float]],
        min_alt_m: float = 30.0,
        max_alt_m: float = 250.0,
        cruise_alt_m: float = 90.0,
        cruise_speed_mps: float = 21.0,
        target_selector: Optional[TargetSelector] = None,
        apn_guidance: Optional[APNGuidance] = None,
        threat_detector: Optional[TailThreatDetector] = None,
        evasion_planner: Optional[EvasionPlanner] = None,
        safety_filter: Optional[HssAndFenceSafetyFilter] = None,
    ) -> None:
        self.origin = origin
        self.cruise_alt_m = cruise_alt_m
        self.cruise_speed_mps = cruise_speed_mps
        self.safety_filter = safety_filter or HssAndFenceSafetyFilter(
            origin=origin,
            polygon_xy=polygon_xy,
            min_alt_m=min_alt_m,
            max_alt_m=max_alt_m,
        )
        self.target_selector = target_selector or TargetSelector()
        self.apn = apn_guidance or APNGuidance(cruise_speed_mps=cruise_speed_mps)
        self.threat_detector = threat_detector or TailThreatDetector()
        self.evasion = evasion_planner or EvasionPlanner()

        self.root = Selector(
            "MissionRoot",
            [
                ActionNode("EmergencyFailsafe", self._act_emergency_rtl),
                ActionNode("GeofenceAndHssRecovery", self._act_geofence_hss_recovery),
                ActionNode("TailEvasion", self._act_tail_evasion),
                ActionNode("VisualLockOnIBVS", self._act_visual_lock_ibvs),
                ActionNode("KamikazeDive", self._act_kamikaze_dive),
                ActionNode("AirToAirPursuit", self._act_air_to_air_pursuit),
                ActionNode("AutonomousLanding", self._act_autonomous_landing),
                ActionNode("SafePatrol", self._act_safe_patrol),
            ],
        )

    def _act_emergency_rtl(self, bb: AutonomyBlackboard) -> Status:
        if not bb.emergency_rtl and bb.own_state.battery_pct >= bb.min_battery_pct:
            return Status.FAILURE
        bb.active_branch = "EmergencyFailsafe"
        bb.command = GuidanceCommand(
            mode="RTL",
            desired_heading_deg=bb.own_state.heading_deg,
            desired_alt_agl=100.0,
            desired_airspeed_mps=19.0,
            carrot_lat=bb.own_state.lat,
            carrot_lon=bb.own_state.lon,
            carrot_alt_agl=100.0,
            roll_rad=0.0,
            pitch_rad=0.0,
            throttle=0.5,
            lateral_accel_mps2=0.0,
            safety_filtered=True,
            reason="emergency_rtl_or_low_battery",
        )
        return Status.RUNNING

    def _act_geofence_hss_recovery(self, bb: AutonomyBlackboard) -> Status:
        ox, oy, oz = bb.own_enu
        fence_ok = self.safety_filter.is_horizontally_inside_safe_fence(ox, oy, margin_m=75.0)
        alt_ok = (self.safety_filter.min_alt_m + 15.0) <= oz <= (self.safety_filter.max_alt_m - 18.0)
        in_hss_buf = self.safety_filter.is_inside_hss_buffer(ox, oy, bb.hss_circles, margin_m=28.0)
        if fence_ok and alt_ok and not in_hss_buf:
            return Status.FAILURE

        cx, cy = self.safety_filter.guardian.centroid_xy
        escape_hdg = math.degrees(math.atan2(cx - ox, cy - oy)) % 360.0
        target_alt = max(
            self.safety_filter.min_alt_m + 25.0,
            min(self.safety_filter.max_alt_m - 25.0, oz),
        )
        bb.active_branch = "GeofenceAndHssRecovery"
        bb.command = self.safety_filter.apply(
            own_enu=bb.own_enu,
            own_heading_deg=bb.own_state.heading_deg,
            desired_heading_deg=escape_hdg,
            desired_alt_agl=target_alt,
            desired_airspeed_mps=22.0,
            hss_circles=bb.hss_circles,
            reason="geofence_or_hss_recovery",
        )
        return Status.RUNNING

    def _act_tail_evasion(self, bb: AutonomyBlackboard) -> Status:
        threat = self.threat_detector.assess(
            bb.own_enu, bb.own_state.heading_deg, bb.rivals, now=bb.now_s
        )
        bb.threat = threat
        if not threat.is_threat:
            return Status.FAILURE
        bb.active_branch = "TailEvasion"
        bb.command = self.evasion.compute_evasion(
            own_enu=bb.own_enu,
            own_heading_deg=bb.own_state.heading_deg,
            threat=threat,
            hss_circles=bb.hss_circles,
            safety_filter=self.safety_filter,
        )
        return Status.RUNNING

    def _act_visual_lock_ibvs(self, bb: AutonomyBlackboard) -> Status:
        if bb.visual_lock_command is None:
            return Status.FAILURE
        bb.active_branch = "VisualLockOnIBVS"
        cmd = bb.visual_lock_command
        bb.command = self.safety_filter.apply(
            own_enu=bb.own_enu,
            own_heading_deg=bb.own_state.heading_deg,
            desired_heading_deg=cmd.desired_heading_deg,
            desired_alt_agl=cmd.desired_alt_agl,
            desired_airspeed_mps=cmd.desired_airspeed_mps,
            hss_circles=bb.hss_circles,
            roll_rad=cmd.roll_rad,
            pitch_rad=cmd.pitch_rad,
            throttle=cmd.throttle,
            lateral_accel_mps2=cmd.lateral_accel_mps2,
            reason=cmd.reason or "visual_lock_ibvs",
        )
        return Status.RUNNING

    def _act_kamikaze_dive(self, bb: AutonomyBlackboard) -> Status:
        if bb.kamikaze_command is None:
            return Status.FAILURE
        bb.active_branch = "KamikazeDive"
        cmd = bb.kamikaze_command
        # Do not force HSS/fence override on vertical recovery command only if safe altitude applies;
        # still guard lateral bounds against HSS and fence.
        bb.command = self.safety_filter.apply(
            own_enu=bb.own_enu,
            own_heading_deg=bb.own_state.heading_deg,
            desired_heading_deg=cmd.desired_heading_deg,
            desired_alt_agl=cmd.desired_alt_agl,
            desired_airspeed_mps=cmd.desired_airspeed_mps,
            hss_circles=bb.hss_circles,
            roll_rad=cmd.roll_rad,
            pitch_rad=cmd.pitch_rad,
            throttle=cmd.throttle,
            lateral_accel_mps2=cmd.lateral_accel_mps2,
            reason=cmd.reason or "kamikaze_dive",
        )
        return Status.RUNNING

    def _act_air_to_air_pursuit(self, bb: AutonomyBlackboard) -> Status:
        if not bb.pursuit_enabled:
            bb.active_target_id = None
            return Status.FAILURE
        selected = self.target_selector.select(
            own_enu=bb.own_enu,
            own_heading_deg=bb.own_state.heading_deg,
            tracks=bb.rivals,
            hss_circles=bb.hss_circles,
            last_locked_team_id=bb.last_locked_team_id,
            active_target_id=bb.active_target_id,
        )
        bb.selected_target = selected
        if selected is None:
            bb.active_target_id = None
            return Status.FAILURE

        bb.active_target_id = selected.track.team_id
        bb.active_branch = "AirToAirPursuit"
        bb.command = self.apn.compute_pursuit(
            own_state=bb.own_state,
            own_enu=bb.own_enu,
            target=selected.track,
            hss_circles=bb.hss_circles,
            safety_filter=self.safety_filter,
            now_s=bb.now_s or 0.0,
        )
        return Status.RUNNING

    def _act_autonomous_landing(self, bb: AutonomyBlackboard) -> Status:
        if not bb.landing_requested:
            return Status.FAILURE
        bb.active_branch = "AutonomousLanding"
        bb.command = GuidanceCommand(
            mode="AUTO",
            desired_heading_deg=0.0,
            desired_alt_agl=0.0,
            desired_airspeed_mps=13.5,
            carrot_lat=self.origin.lat,
            carrot_lon=self.origin.lon,
            carrot_alt_agl=0.0,
            roll_rad=0.0,
            pitch_rad=0.0,
            throttle=0.2,
            lateral_accel_mps2=0.0,
            safety_filtered=False,
            reason="autonomous_landing",
        )
        return Status.RUNNING

    def _act_safe_patrol(self, bb: AutonomyBlackboard) -> Status:
        wps = bb.patrol_waypoints_enu or DEFAULT_PATROL_WAYPOINTS
        idx = bb.patrol_index % len(wps)
        wx, wy = wps[idx]
        ox, oy, _ = bb.own_enu
        if math.hypot(wx - ox, wy - oy) < 95.0:
            idx = (idx + 1) % len(wps)
            bb.patrol_index = idx
            wx, wy = wps[idx]

        hdg = math.degrees(math.atan2(wx - ox, wy - oy)) % 360.0
        bb.active_branch = "SafePatrol"
        bb.command = self.safety_filter.apply(
            own_enu=bb.own_enu,
            own_heading_deg=bb.own_state.heading_deg,
            desired_heading_deg=hdg,
            desired_alt_agl=self.cruise_alt_m,
            desired_airspeed_mps=self.cruise_speed_mps,
            hss_circles=bb.hss_circles,
            reason=f"safe_patrol_wp_{idx}",
        )
        return Status.RUNNING

    def tick(self, bb: AutonomyBlackboard) -> MissionTickResult:
        """Evaluate the full priority tree and return the active MissionTickResult."""
        bb.selected_target = None
        bb.threat = None
        bb.command = None
        self.root.tick(bb)
        assert bb.command is not None
        return MissionTickResult(
            active_branch=bb.active_branch,
            command=bb.command,
            selected_target=bb.selected_target,
            threat=bb.threat,
        )
