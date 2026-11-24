"""Unit tests and performance benchmarks for 1 Hz -> 20 Hz Fixed-Wing Physical Particle Filter."""

from __future__ import annotations

import math
import time
from typing import List, Tuple

import numpy as np

from src.common.geo import Origin, enu_to_wgs84
from src.guidance.particle_filter import GRAVITY_MPS2, FixedWingParticleFilter, MultiTargetParticleTracker
from src.guidance.target_selector import RivalTrack, propagate_tracks

ORIGIN = Origin(lat=37.9776, lon=41.8417, alt=610.0)


def _make_track(
    team_id: int,
    east_m: float,
    north_m: float,
    alt_agl: float,
    heading_deg: float,
    speed_mps: float,
    timestamp: float,
    vz_u: float = 0.0,
) -> RivalTrack:
    lat, lon, _ = enu_to_wgs84(east_m, north_m, alt_agl, ORIGIN)
    hr = math.radians(heading_deg % 360.0)
    return RivalTrack(
        team_id=team_id,
        lat=lat,
        lon=lon,
        alt_agl=alt_agl,
        east_m=east_m,
        north_m=north_m,
        heading_deg=heading_deg % 360.0,
        speed_mps=speed_mps,
        vx_e=speed_mps * math.sin(hr),
        vy_n=speed_mps * math.cos(hr),
        vz_u=vz_u,
        time_lag_s=0.0,
        timestamp=timestamp,
    )


def _simulate_fixed_wing_truth(
    duration_s: float,
    dt_s: float,
    speed_mps: float,
    bank_deg: float,
    start_heading_deg: float = 0.0,
    start_pos: Tuple[float, float, float] = (0.0, 0.0, 90.0),
) -> List[Tuple[float, float, float, float, float]]:
    """Generate exact ground-truth (t, east, north, alt, heading_deg) for a coordinated turn."""
    e, n, u = start_pos
    psi = math.radians(start_heading_deg % 360.0)
    phi = math.radians(bank_deg)
    psi_dot = (GRAVITY_MPS2 * math.tan(phi)) / speed_mps
    steps = int(round(duration_s / dt_s))
    out: List[Tuple[float, float, float, float, float]] = [(0.0, e, n, u, math.degrees(psi) % 360.0)]
    for k in range(1, steps + 1):
        psi_mid = psi + 0.5 * psi_dot * dt_s
        e += speed_mps * math.sin(psi_mid) * dt_s
        n += speed_mps * math.cos(psi_mid) * dt_s
        psi = (psi + psi_dot * dt_s) % (2.0 * math.pi)
        out.append((k * dt_s, e, n, u, math.degrees(psi) % 360.0))
    return out


def test_particle_filter_straight_flight_accuracy() -> None:
    truth = _simulate_fixed_wing_truth(duration_s=10.0, dt_s=0.05, speed_mps=17.0, bank_deg=0.0, start_heading_deg=42.0)
    t0, e0, n0, u0, h0 = truth[0]
    pf = FixedWingParticleFilter(
        _make_track(2, e0, n0, u0, h0, 17.0, t0),
        origin=ORIGIN,
        num_particles=400,
        seed=42,
    )

    errs: List[float] = []
    for k in range(1, len(truth)):
        t, e, n, u, h = truth[k]
        est = pf.predict_to(t)
        if t >= 2.0:
            errs.append(math.hypot(est.east_m - e, est.north_m - n))
        if k % 20 == 0:
            pf.update(_make_track(2, e, n, u, h, 17.0, t), now_s=t)

    rms_err = math.sqrt(float(np.mean(np.square(errs))))
    assert rms_err < 2.5, f"Straight flight 20 Hz RMS error too high: {rms_err:.2f}m"
    assert abs(pf.estimated_bank_deg) < 6.0


def test_particle_filter_outperforms_linear_on_coordinated_turn() -> None:
    """On a sharp 30-degree bank coordinated turn at 1 Hz telemetry, PF must strongly beat linear propagation."""
    truth = _simulate_fixed_wing_truth(
        duration_s=14.0,
        dt_s=0.05,
        speed_mps=18.0,
        bank_deg=30.0,
        start_heading_deg=20.0,
    )
    t0, e0, n0, u0, h0 = truth[0]
    init_tr = _make_track(2, e0, n0, u0, h0, 18.0, t0)

    tracker = MultiTargetParticleTracker(origin=ORIGIN, num_particles=400, seed=123)
    tracker.ingest_server_tracks([init_tr], now_s=t0)
    last_linear_meas = [init_tr]

    pf_pos_errs: List[float] = []
    lin_pos_errs: List[float] = []
    pf_hdg_errs: List[float] = []
    lin_hdg_errs: List[float] = []

    for k in range(1, len(truth)):
        t, e, n, u, h = truth[k]
        pf_est = tracker.predict_all(now_s=t)[0]
        lin_est = propagate_tracks(last_linear_meas, now=t)[0]

        if t >= 3.0:  # evaluate after initial turn lock-in
            pf_pos_errs.append(math.hypot(pf_est.east_m - e, pf_est.north_m - n))
            lin_pos_errs.append(math.hypot(lin_est.east_m - e, lin_est.north_m - n))
            pf_hdg_errs.append(abs((pf_est.heading_deg - h + 180.0) % 360.0 - 180.0))
            lin_hdg_errs.append(abs((lin_est.heading_deg - h + 180.0) % 360.0 - 180.0))

        if k % 20 == 0:
            meas = _make_track(2, e, n, u, h, 18.0, t)
            tracker.ingest_server_tracks([meas], now_s=t)
            last_linear_meas = [meas]

    pf_rms = math.sqrt(float(np.mean(np.square(pf_pos_errs))))
    lin_rms = math.sqrt(float(np.mean(np.square(lin_pos_errs))))
    pf_hdg_rms = math.sqrt(float(np.mean(np.square(pf_hdg_errs))))
    lin_hdg_rms = math.sqrt(float(np.mean(np.square(lin_hdg_errs))))

    assert pf_rms < lin_rms * 0.65, f"Expected PF RMS ({pf_rms:.2f}m) << linear RMS ({lin_rms:.2f}m)"
    assert pf_hdg_rms < lin_hdg_rms * 0.60, f"Expected PF hdg RMS ({pf_hdg_rms:.1f}°) << linear ({lin_hdg_rms:.1f}°)"

    flt = tracker.get_filter(2)
    assert flt is not None
    assert 18.0 <= flt.estimated_bank_deg <= 40.0, f"Inferred bank angle unexpected: {flt.estimated_bank_deg:.1f}°"


def test_particle_filter_north_wraparound_and_kidnap_recovery() -> None:
    """Crossing 355° -> 5° North boundary must never average to 180° South, and large jumps re-seed cleanly."""
    truth = _simulate_fixed_wing_truth(
        duration_s=6.0,
        dt_s=0.05,
        speed_mps=16.0,
        bank_deg=20.0,
        start_heading_deg=345.0,
    )
    t0, e0, n0, u0, h0 = truth[0]
    pf = FixedWingParticleFilter(_make_track(3, e0, n0, u0, h0, 16.0, t0), origin=ORIGIN, num_particles=300, seed=7)

    for k in range(1, len(truth)):
        t, e, n, u, h = truth[k]
        est = pf.predict_to(t)
        hdg_err = abs((est.heading_deg - h + 180.0) % 360.0 - 180.0)
        assert hdg_err < 20.0, f"Wraparound failure at t={t:.2f}s: est={est.heading_deg:.1f}° true={h:.1f}°"
        if k % 20 == 0:
            pf.update(_make_track(3, e, n, u, h, 16.0, t), now_s=t)

    # Kidnapped target / sim reset jump of +250m East must recover immediately
    jumped = _make_track(3, 250.0, 250.0, 100.0, 90.0, 15.0, 7.0)
    pf.update(jumped, now_s=7.0)
    est_after = pf.estimate(now_s=7.0)
    assert math.hypot(est_after.east_m - 250.0, est_after.north_m - 250.0) < 5.0


def test_multi_target_particle_tracker_performance_and_pruning() -> None:
    """10 simultaneous UAVs x 400 particles must predict at 20 Hz well under 20 ms per tick."""
    tracker = MultiTargetParticleTracker(origin=ORIGIN, num_particles=400, stale_timeout_s=5.0, seed=99)
    init_tracks = [
        _make_track(team_id=tid, east_m=tid * 40.0, north_m=-tid * 20.0, alt_agl=85.0 + tid, heading_deg=(tid * 37.0) % 360.0, speed_mps=16.0, timestamp=10.0)
        for tid in range(2, 12)
    ]
    tracker.ingest_server_tracks(init_tracks, now_s=10.0)
    assert len(tracker.active_team_ids) == 10

    # Warm-up 1 tick then measure 20 ticks (1 simulated second at 20 Hz)
    tracker.predict_all(now_s=10.05)
    t_start = time.perf_counter()
    for step in range(2, 22):
        res = tracker.predict_all(now_s=10.0 + step * 0.05)
        assert len(res) == 10
    avg_ms = ((time.perf_counter() - t_start) / 20.0) * 1000.0
    assert avg_ms < 20.0, f"10-UAV x 400-particle 20 Hz step too slow: {avg_ms:.2f} ms"

    # Stale targets pruned automatically after 3 missed 1 Hz ingests (no 8s ghost targets)
    tracker_ghost = MultiTargetParticleTracker(origin=ORIGIN, num_particles=200, seed=5)
    tracker_ghost.ingest_server_tracks([_make_track(3, 100.0, 100.0, 90.0, 0.0, 14.0, 0.0)], now_s=0.0)
    tracker_ghost.ingest_server_tracks([], now_s=1.0)
    tracker_ghost.ingest_server_tracks([], now_s=2.0)
    assert len(tracker_ghost.predict_all(now_s=2.5)) == 1  # tolerates brief 1-2s dropout
    tracker_ghost.ingest_server_tracks([], now_s=3.0)
    assert tracker_ghost.predict_all(now_s=3.1) == []
    assert tracker_ghost.active_team_ids == []

    # Stale targets also pruned by time even without ingests
    assert tracker.predict_all(now_s=20.0) == []
    assert tracker.active_team_ids == []
