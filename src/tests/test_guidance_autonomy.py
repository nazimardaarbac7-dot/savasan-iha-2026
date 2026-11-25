"""Unit tests for Phase 3 guidance, evasion, safety filtering, and Behavior Tree autonomy."""

from __future__ import annotations

import math

from src.autonomy.behavior_tree import AutonomyBlackboard, MissionAutonomyTree
from src.common.geo import Origin, enu_to_wgs84, segment_intersects_circle_2d, wgs84_to_enu
from src.flight_core.dubins_avoidance import HssCircle
from src.flight_core.mavlink_client import PlaneState
from src.guidance.apn_guidance import APNGuidance, GuidanceCommand, HssAndFenceSafetyFilter
from src.guidance.evasion import EvasionPlanner, TailThreatDetector
from src.guidance.target_selector import RivalTrack, TargetSelector, parse_rival_tracks


ARENA_ORIGIN = Origin(lat=37.9776, lon=41.8417, alt=610.0)
ARENA_POLYGON = [(-600.0, -600.0), (600.0, -600.0), (600.0, 600.0), (-600.0, 600.0)]
HSS_ZONES = [
    HssCircle(zone_id=1, cx=-160.0, cy=140.0, radius_m=60.0),
    HssCircle(zone_id=2, cx=220.0, cy=-160.0, radius_m=75.0),
]


def _make_track(
    team_id: int,
    east_m: float,
    north_m: float,
    alt_agl: float,
    heading_deg: float,
    speed_mps: float = 16.5,
) -> RivalTrack:
    lat, lon, _ = enu_to_wgs84(east_m, north_m, alt_agl, ARENA_ORIGIN)
    hr = math.radians(heading_deg)
    return RivalTrack(
        team_id=team_id,
        lat=lat,
        lon=lon,
        alt_agl=alt_agl,
        east_m=east_m,
        north_m=north_m,
        heading_deg=heading_deg,
        speed_mps=speed_mps,
        vx_e=speed_mps * math.sin(hr),
        vy_n=speed_mps * math.cos(hr),
        vz_u=0.0,
        time_lag_s=0.0,
        timestamp=10.0,
    )


def test_target_selector_blacklist_and_rear_aspect() -> None:
    selector = TargetSelector()
    own_enu = (0.0, 0.0, 90.0)
    # Team 2 is directly ahead heading North (ownship at its 6-o'clock); Team 3 is head-on / further away
    tr2 = _make_track(2, 0.0, 140.0, 90.0, heading_deg=0.0)
    tr3 = _make_track(3, 220.0, 220.0, 120.0, heading_deg=180.0)
    # Team 4 inside HSS 1 hazard should be penalized heavily
    tr4 = _make_track(4, -160.0, 140.0, 90.0, heading_deg=0.0)

    sel1 = selector.select(own_enu, own_heading_deg=0.0, tracks=[tr2, tr3, tr4], hss_circles=HSS_ZONES)
    assert sel1 is not None
    assert sel1.track.team_id == 2
    assert sel1.rear_aspect_deg < 5.0

    # Blacklist Team 2 (last_locked_team_id=2) -> must pick Team 3 instead (not Team 4 in HSS, not Team 2)
    sel2 = selector.select(
        own_enu,
        own_heading_deg=0.0,
        tracks=[tr2, tr3, tr4],
        hss_circles=HSS_ZONES,
        last_locked_team_id=2,
    )
    assert sel2 is not None
    assert sel2.track.team_id == 3

    # Only blacklisted rival present -> None (must not perform consecutive lock on same UAV)
    sel_none = selector.select(
        own_enu,
        own_heading_deg=0.0,
        tracks=[tr2],
        hss_circles=HSS_ZONES,
        last_locked_team_id=2,
    )
    assert sel_none is None

    # Verify parse_rival_tracks filters ownship and dead-reckons lag
    lat2, lon2, _ = enu_to_wgs84(10.0, 20.0, 85.0, ARENA_ORIGIN)
    parsed = parse_rival_tracks(
        [
            {"takim_numarasi": 1, "iha_enlem": lat2, "iha_boylam": lon2, "iha_irtifa": 85.0, "iha_hiz": 20.0, "iha_yonelme": 0.0},
            {
                "takim_numarasi": 2,
                "iha_enlem": lat2,
                "iha_boylam": lon2,
                "iha_irtifa": 85.0,
                "iha_hizi": 20.0,
                "iha_yonelme": 90.0,
                "zaman_farki": 500,
            },
        ],
        own_team_id=1,
        origin=ARENA_ORIGIN,
    )
    assert len(parsed) == 1
    assert parsed[0].team_id == 2
    assert abs(parsed[0].east_m - 20.0) < 0.5  # 10m + 20 m/s * 0.5s east


def test_apn_guidance_stern_conversion_and_speed_management() -> None:
    safety = HssAndFenceSafetyFilter(origin=ARENA_ORIGIN, polygon_xy=ARENA_POLYGON)
    apn = APNGuidance()
    own_state = PlaneState(heading_deg=0.0, airspeed=22.0, groundspeed=22.0, alt_agl=85.0)
    own_enu = (0.0, 0.0, 85.0)

    # Long-range crossing target -> fast intercept airspeed & turn right toward lead point
    far_target = _make_track(2, 180.0, 260.0, 95.0, heading_deg=90.0, speed_mps=16.5)
    cmd_far = apn.compute_pursuit(own_state, own_enu, far_target, [], safety, now_s=1.0)
    assert cmd_far.desired_airspeed_mps >= 24.0
    assert 10.0 < cmd_far.desired_heading_deg < 90.0
    ce, cn, _ = wgs84_to_enu(cmd_far.carrot_lat, cmd_far.carrot_lon, cmd_far.carrot_alt_agl, ARENA_ORIGIN)
    assert math.hypot(ce - own_enu[0], cn - own_enu[1]) > 180.0  # >> WP_LOITER_RAD=80m

    # Very close stern target (< 20m) -> matches/reduces speed to avoid overshoot
    close_target = _make_track(2, 0.0, 18.0, 85.0, heading_deg=0.0, speed_mps=16.5)
    cmd_close = apn.compute_pursuit(own_state, own_enu, close_target, [], safety, now_s=2.0)
    assert cmd_close.desired_airspeed_mps <= close_target.speed_mps

    # Mid-range high off-boresight target (~80m, 90 deg abeam) -> reduces toward corner speed for tight turn radius
    abeam_target = _make_track(2, 80.0, 0.0, 85.0, heading_deg=180.0, speed_mps=13.0)
    cmd_abeam = apn.compute_pursuit(own_state, own_enu, abeam_target, [], safety, now_s=3.0)
    assert cmd_abeam.desired_airspeed_mps < apn.pursuit_max_speed_mps - 4.0

    # At 20 Hz (0.05s step), APN target-acceleration estimator must remain non-zero for turning targets
    apn20 = APNGuidance()
    nonzero_cnt = 0
    for k in range(30):
        t = 10.0 + 0.05 * k
        tr = _make_track(2, 50.0, 100.0, 90.0, heading_deg=(30.0 * k * 0.05) % 360.0, speed_mps=16.0)
        acc = apn20._estimate_target_accel(tr, t)
        if math.sqrt(acc[0] ** 2 + acc[1] ** 2 + acc[2] ** 2) > 1.0:
            nonzero_cnt += 1
    assert nonzero_cnt >= 20, f"Expected non-zero 20 Hz APN target accel, got {nonzero_cnt}/30"


def test_safety_filter_hss_and_geofence_deflection() -> None:
    safety = HssAndFenceSafetyFilter(origin=ARENA_ORIGIN, polygon_xy=ARENA_POLYGON, hss_margin_m=40.0)

    # Ownship East of HSS1 (-160, 140, r=60) trying to fly straight West into HSS1 (270 deg)
    own_enu = (-30.0, 140.0, 90.0)
    cmd = safety.apply(
        own_enu=own_enu,
        own_heading_deg=270.0,
        desired_heading_deg=270.0,
        desired_alt_agl=90.0,
        desired_airspeed_mps=22.0,
        hss_circles=HSS_ZONES,
    )
    assert cmd.safety_filtered is True
    hr = math.radians(cmd.desired_heading_deg)
    ex = own_enu[0] + safety.lookahead_check_m * math.sin(hr)
    ey = own_enu[1] + safety.lookahead_check_m * math.cos(hr)
    assert not segment_intersects_circle_2d(own_enu[0], own_enu[1], ex, ey, -160.0, 140.0, 60.0 + 40.0)

    # Near northern geofence boundary heading straight North -> must turn back toward arena interior
    fence_enu = (0.0, 560.0, 90.0)
    cmd_fence = safety.apply(
        own_enu=fence_enu,
        own_heading_deg=0.0,
        desired_heading_deg=0.0,
        desired_alt_agl=90.0,
        desired_airspeed_mps=21.0,
        hss_circles=HSS_ZONES,
    )
    assert cmd_fence.safety_filtered is True
    assert 90.0 <= cmd_fence.desired_heading_deg <= 270.0


def test_safety_filter_no_hss_saddle_oscillation() -> None:
    safety = HssAndFenceSafetyFilter(origin=ARENA_ORIGIN, polygon_xy=ARENA_POLYGON, hss_margin_m=40.0)
    # Place ownship directly East of HSS1 (-160, 140, r=60) targeting West (-160, 140)
    own_enu = (-25.0, 140.0, 90.0)
    chosen_sides = []
    for base_hdg in (270.0, 268.0, 272.0, 267.0, 273.0):
        cmd = safety.apply(
            own_enu=own_enu,
            own_heading_deg=base_hdg,
            desired_heading_deg=base_hdg,
            desired_alt_agl=90.0,
            desired_airspeed_mps=20.0,
            hss_circles=HSS_ZONES,
        )
        assert cmd.safety_filtered is True
        delta = (cmd.desired_heading_deg - base_hdg + 180.0) % 360.0 - 180.0
        chosen_sides.append(1 if delta > 0.0 else -1)
    assert len(set(chosen_sides)) == 1, f"HSS bypass oscillated sides across centerline: {chosen_sides}"


def test_tail_threat_detector_and_evasion_planner() -> None:
    detector = TailThreatDetector()
    planner = EvasionPlanner()
    safety = HssAndFenceSafetyFilter(origin=ARENA_ORIGIN, polygon_xy=ARENA_POLYGON)
    own_enu = (0.0, 0.0, 95.0)

    # Rival IN FRONT of ownship must NOT trigger tail threat
    front_rival = _make_track(3, 0.0, 90.0, 95.0, heading_deg=180.0)
    no_threat = detector.assess(own_enu, own_heading_deg=0.0, tracks=[front_rival], now=10.0)
    assert no_threat.is_threat is False

    # Rival directly at 6-o'clock within 90m pointing at ownship MUST trigger evasion
    tail_attacker = _make_track(3, 10.0, -85.0, 95.0, heading_deg=355.0)
    threat = detector.assess(own_enu, own_heading_deg=0.0, tracks=[tail_attacker], now=11.0)
    assert threat.is_threat is True
    assert threat.attacker_team_id == 3

    cmd = planner.compute_evasion(own_enu, own_heading_deg=0.0, threat=threat, hss_circles=HSS_ZONES, safety_filter=safety)
    assert cmd.desired_airspeed_mps >= 24.5
    assert abs(cmd.desired_alt_agl - own_enu[2]) >= 15.0  # vertical jink

    # Hysteresis holds if attacker widens slightly to 145m before max_duration
    widening_attacker = _make_track(3, 15.0, -145.0, 95.0, heading_deg=355.0)
    held = detector.assess(own_enu, own_heading_deg=0.0, tracks=[widening_attacker], now=13.0)
    assert held.is_threat is True

    # Exceeding max_duration enters cooldown and releases
    released = detector.assess(own_enu, own_heading_deg=0.0, tracks=[widening_attacker], now=19.0)
    assert released.is_threat is False

    # Moving attacker outside ownship's rear cone (ahead/abeam) must exit evasion cleanly
    detector.reset()
    t_enter = detector.assess(own_enu, own_heading_deg=0.0, tracks=[tail_attacker], now=30.0)
    assert t_enter.is_threat is True
    ahead_attacker = _make_track(3, 60.0, 60.0, 95.0, heading_deg=225.0)
    t_exit = detector.assess(own_enu, own_heading_deg=0.0, tracks=[ahead_attacker], now=31.0)
    assert t_exit.is_threat is False


def test_behavior_tree_priority_ordering() -> None:
    tree = MissionAutonomyTree(origin=ARENA_ORIGIN, polygon_xy=ARENA_POLYGON)
    own_ok = PlaneState(lat=ARENA_ORIGIN.lat, lon=ARENA_ORIGIN.lon, alt_agl=95.0, heading_deg=0.0, airspeed=22.0, battery_pct=90)
    pursued_rival = _make_track(2, 120.0, 220.0, 95.0, heading_deg=45.0)
    rear_threat = _make_track(3, 0.0, -80.0, 95.0, heading_deg=0.0)
    dummy_cmd = GuidanceCommand(
        mode="GUIDED",
        desired_heading_deg=30.0,
        desired_alt_agl=95.0,
        desired_airspeed_mps=20.0,
        carrot_lat=ARENA_ORIGIN.lat,
        carrot_lon=ARENA_ORIGIN.lon,
        carrot_alt_agl=95.0,
        roll_rad=0.1,
        pitch_rad=0.0,
        throttle=0.7,
        lateral_accel_mps2=1.0,
        safety_filtered=False,
        reason="stub",
    )

    # 1. Patrol when nothing active
    res_patrol = tree.tick(AutonomyBlackboard(own_state=own_ok, own_enu=(0.0, 0.0, 95.0), hss_circles=HSS_ZONES))
    assert res_patrol.active_branch == "SafePatrol"

    # 2. Pursuit overrides Patrol
    res_pursuit = tree.tick(
        AutonomyBlackboard(own_state=own_ok, own_enu=(0.0, 0.0, 95.0), rivals=[pursued_rival], hss_circles=HSS_ZONES)
    )
    assert res_pursuit.active_branch == "AirToAirPursuit"

    # 3. Kamikaze overrides Pursuit; VisualIBVS overrides Kamikaze
    res_kami = tree.tick(
        AutonomyBlackboard(
            own_state=own_ok,
            own_enu=(0.0, 0.0, 95.0),
            rivals=[pursued_rival],
            hss_circles=HSS_ZONES,
            kamikaze_command=dummy_cmd,
        )
    )
    assert res_kami.active_branch == "KamikazeDive"

    res_ibvs = tree.tick(
        AutonomyBlackboard(
            own_state=own_ok,
            own_enu=(0.0, 0.0, 95.0),
            rivals=[pursued_rival],
            hss_circles=HSS_ZONES,
            kamikaze_command=dummy_cmd,
            visual_lock_command=dummy_cmd,
        )
    )
    assert res_ibvs.active_branch == "VisualLockOnIBVS"

    # 4. TailEvasion overrides VisualIBVS & Kamikaze
    tree.threat_detector.reset()
    res_evade = tree.tick(
        AutonomyBlackboard(
            own_state=own_ok,
            own_enu=(0.0, 0.0, 95.0),
            rivals=[pursued_rival, rear_threat],
            hss_circles=HSS_ZONES,
            visual_lock_command=dummy_cmd,
            now_s=100.0,
        )
    )
    assert res_evade.active_branch == "TailEvasion"

    # 5. Geofence/HSS recovery overrides TailEvasion
    res_fence = tree.tick(
        AutonomyBlackboard(
            own_state=own_ok,
            own_enu=(585.0, 0.0, 95.0),
            rivals=[rear_threat],
            hss_circles=HSS_ZONES,
            now_s=101.0,
        )
    )
    assert res_fence.active_branch == "GeofenceAndHssRecovery"

    # 6. Emergency failsafe overrides everything
    low_bat = PlaneState(lat=ARENA_ORIGIN.lat, lon=ARENA_ORIGIN.lon, alt_agl=95.0, heading_deg=0.0, airspeed=22.0, battery_pct=10)
    res_rtl = tree.tick(AutonomyBlackboard(own_state=low_bat, own_enu=(585.0, 0.0, 95.0), rivals=[rear_threat], hss_circles=HSS_ZONES))
    assert res_rtl.active_branch == "EmergencyFailsafe"
    assert res_rtl.command.mode == "RTL"

    # 7. PATROL mode (pursuit_enabled=False) skips AirToAirPursuit while keeping TailEvasion active!
    tree.threat_detector.reset()
    res_patrol_no_threat = tree.tick(
        AutonomyBlackboard(
            own_state=own_ok,
            own_enu=(0.0, 0.0, 95.0),
            rivals=[pursued_rival],
            hss_circles=HSS_ZONES,
            pursuit_enabled=False,
            now_s=200.0,
        )
    )
    assert res_patrol_no_threat.active_branch == "SafePatrol"

    res_patrol_evade = tree.tick(
        AutonomyBlackboard(
            own_state=own_ok,
            own_enu=(0.0, 0.0, 95.0),
            rivals=[pursued_rival, rear_threat],
            hss_circles=HSS_ZONES,
            pursuit_enabled=False,
            now_s=201.0,
        )
    )
    assert res_patrol_evade.active_branch == "TailEvasion"
