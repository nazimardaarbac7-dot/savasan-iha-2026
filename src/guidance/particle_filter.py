"""Vectorized 1 Hz -> 20 Hz Fixed-Wing Physical Particle Filter for rival tracking.

Implements a pure-NumPy Sequential Monte Carlo (SMC) tracker using fixed-wing
coordinated-turn kinematics:
    psi_dot = g * tan(bank_rad) / max(V, V_min)
with Ornstein-Uhlenbeck bank dynamics, maneuvering exploration particles,
low-variance systematic resampling, and circular weighted heading estimation.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.common.geo import Origin, enu_to_wgs84
from src.guidance.target_selector import RivalTrack

GRAVITY_MPS2 = 9.80665


def _wrap_angle_rad(angle_rad: float) -> float:
    """Wrap scalar angle into [-pi, +pi)."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _wrap_angle_rad_vec(angles_rad: np.ndarray) -> np.ndarray:
    """Wrap NumPy array of angles into [-pi, +pi)."""
    return (angles_rad + np.pi) % (2.0 * np.pi) - np.pi


class FixedWingParticleFilter:
    """Vectorized physical particle filter for a single maneuvering fixed-wing UAV.

    State vector per particle:
        [east_m, north_m, alt_agl, heading_rad (compass CW from North),
         speed_mps, roll_rad (bank angle), vz_mps]
    """

    def __init__(
        self,
        initial_track: RivalTrack,
        origin: Optional[Origin] = None,
        num_particles: int = 400,
        max_bank_deg: float = 45.0,
        min_speed_mps: float = 8.5,
        max_speed_mps: float = 32.0,
        resample_ratio: float = 0.55,
        reinit_distance_m: float = 45.0,
        max_extrapolate_s: float = 2.5,
        seed: Optional[int] = None,
    ) -> None:
        self.team_id = int(initial_track.team_id)
        self.origin = origin
        self.num_particles = max(32, int(num_particles))
        self.max_bank_rad = math.radians(max_bank_deg)
        self.min_speed_mps = float(min_speed_mps)
        self.max_speed_mps = float(max_speed_mps)
        self.resample_ratio = float(resample_ratio)
        self.reinit_distance_m = float(reinit_distance_m)
        self.max_extrapolate_s = float(max_extrapolate_s)
        self._rng = np.random.default_rng(seed)

        # Process noise parameters (per sqrt(s))
        self.sigma_proc_pos_m = 0.55
        self.sigma_proc_alt_m = 0.35
        self.sigma_proc_speed_mps = 0.65
        self.sigma_proc_bank_rad = math.radians(10.0)
        self.sigma_proc_vz_mps = 0.65
        self.bank_tau_s = 6.5
        self.vz_tau_s = 3.5

        # Measurement likelihood sigmas (1 Hz TEKNOFEST server telemetry)
        self.sigma_meas_pos_m = 4.0
        self.sigma_meas_alt_m = 3.0
        self.sigma_meas_hdg_rad = math.radians(8.0)
        self.sigma_meas_speed_mps = 2.0
        self.sigma_meas_vz_mps = 2.5

        # Particle arrays
        self.east = np.empty(self.num_particles, dtype=np.float64)
        self.north = np.empty(self.num_particles, dtype=np.float64)
        self.alt = np.empty(self.num_particles, dtype=np.float64)
        self.heading = np.empty(self.num_particles, dtype=np.float64)
        self.speed = np.empty(self.num_particles, dtype=np.float64)
        self.roll = np.empty(self.num_particles, dtype=np.float64)
        self.vz = np.empty(self.num_particles, dtype=np.float64)
        self.weights = np.full(self.num_particles, 1.0 / self.num_particles, dtype=np.float64)

        self._last_time_s = float(initial_track.timestamp)
        self._last_meas_time_s = float(initial_track.timestamp)
        self._last_meas_heading_rad = math.radians(initial_track.heading_deg % 360.0)
        self._last_meas_lat = float(initial_track.lat)
        self._last_meas_lon = float(initial_track.lon)
        self._last_meas_lag_s = float(initial_track.time_lag_s)

        self._initialize_particles(initial_track, bank_hint_rad=None)

    def _initialize_particles(self, meas: RivalTrack, bank_hint_rad: Optional[float]) -> None:
        n = self.num_particles
        hdg_rad = math.radians(meas.heading_deg % 360.0)
        spd = float(np.clip(meas.speed_mps if meas.speed_mps > 1.0 else 14.0, self.min_speed_mps, self.max_speed_mps))

        self.east = meas.east_m + self._rng.normal(0.0, 2.0, size=n)
        self.north = meas.north_m + self._rng.normal(0.0, 2.0, size=n)
        self.alt = np.clip(meas.alt_agl + self._rng.normal(0.0, 1.5, size=n), 5.0, 350.0)
        self.heading = (hdg_rad + self._rng.normal(0.0, math.radians(4.5), size=n)) % (2.0 * np.pi)
        self.speed = np.clip(spd + self._rng.normal(0.0, 1.0, size=n), self.min_speed_mps, self.max_speed_mps)
        self.vz = np.clip(meas.vz_u + self._rng.normal(0.0, 0.8, size=n), -12.0, 12.0)

        # Cover both straight flight and sharp maneuvers from frame 0
        n_uni = int(0.40 * n)
        n_core = n - n_uni
        center_bank = 0.0 if bank_hint_rad is None else bank_hint_rad
        bank_core = self._rng.normal(center_bank, math.radians(10.0), size=n_core)
        bank_uni = self._rng.uniform(-0.95 * self.max_bank_rad, 0.95 * self.max_bank_rad, size=n_uni)
        self.roll = np.clip(np.concatenate([bank_core, bank_uni]), -self.max_bank_rad, self.max_bank_rad)
        self.weights.fill(1.0 / n)

    @property
    def last_measurement_time_s(self) -> float:
        return self._last_meas_time_s

    @property
    def estimated_bank_deg(self) -> float:
        """Weighted mean bank angle estimate in degrees."""
        return math.degrees(float(np.sum(self.weights * self.roll)))

    @property
    def effective_sample_size(self) -> float:
        return float(1.0 / max(1e-12, float(np.sum(self.weights * self.weights))))

    def predict(self, dt_s: float) -> None:
        """Advance all particles forward by dt_s using fixed-wing coordinated-turn kinematics."""
        dt_total = float(dt_s)
        if dt_total <= 1e-5:
            return
        dt_total = min(dt_total, self.max_extrapolate_s)

        n_sub = max(1, int(math.ceil(dt_total / 0.10)))
        sub_dt = dt_total / n_sub
        sqrt_dt = math.sqrt(sub_dt)
        n = self.num_particles

        bank_decay = math.exp(-sub_dt / self.bank_tau_s)
        vz_decay = math.exp(-sub_dt / self.vz_tau_s)
        n_explore = max(1, int(0.15 * n))

        for _ in range(n_sub):
            # Ornstein-Uhlenbeck bank angle evolution + maneuver exploration cohort
            bank_noise = self._rng.normal(0.0, self.sigma_proc_bank_rad * sqrt_dt, size=n)
            explore_idx = self._rng.integers(0, n, size=n_explore)
            bank_noise[explore_idx] *= 2.2
            self.roll = np.clip(self.roll * bank_decay + bank_noise, -self.max_bank_rad, self.max_bank_rad)

            # Speed & vertical rate diffusion
            self.speed = np.clip(
                self.speed + self._rng.normal(0.0, self.sigma_proc_speed_mps * sqrt_dt, size=n),
                self.min_speed_mps,
                self.max_speed_mps,
            )
            self.vz = np.clip(
                self.vz * vz_decay + self._rng.normal(0.0, self.sigma_proc_vz_mps * sqrt_dt, size=n),
                -12.0,
                12.0,
            )

            # Coordinated-turn rate psi_dot = g * tan(phi) / V (midpoint integration on arc)
            psi_dot = (GRAVITY_MPS2 * np.tan(self.roll)) / np.maximum(self.speed, self.min_speed_mps)
            psi_mid = self.heading + 0.5 * psi_dot * sub_dt

            self.east += self.speed * np.sin(psi_mid) * sub_dt + self._rng.normal(
                0.0, self.sigma_proc_pos_m * sqrt_dt, size=n
            )
            self.north += self.speed * np.cos(psi_mid) * sub_dt + self._rng.normal(
                0.0, self.sigma_proc_pos_m * sqrt_dt, size=n
            )
            self.heading = (self.heading + psi_dot * sub_dt) % (2.0 * np.pi)
            self.alt = np.clip(
                self.alt + self.vz * sub_dt + self._rng.normal(0.0, self.sigma_proc_alt_m * sqrt_dt, size=n),
                5.0,
                350.0,
            )

        self._last_time_s += dt_total

    def _systematic_resample(self, meas: RivalTrack, bank_hint_rad: Optional[float]) -> None:
        n = self.num_particles
        cdf = np.cumsum(self.weights)
        cdf[-1] = 1.0
        u0 = self._rng.random() / n
        positions = u0 + np.arange(n, dtype=np.float64) / n
        idx = np.searchsorted(cdf, positions)
        idx = np.clip(idx, 0, n - 1)

        self.east = self.east[idx] + self._rng.normal(0.0, 0.35, size=n)
        self.north = self.north[idx] + self._rng.normal(0.0, 0.35, size=n)
        self.alt = np.clip(self.alt[idx] + self._rng.normal(0.0, 0.25, size=n), 5.0, 350.0)
        self.heading = (self.heading[idx] + self._rng.normal(0.0, math.radians(0.8), size=n)) % (2.0 * np.pi)
        self.speed = np.clip(
            self.speed[idx] + self._rng.normal(0.0, 0.15, size=n),
            self.min_speed_mps,
            self.max_speed_mps,
        )
        self.roll = np.clip(
            self.roll[idx] + self._rng.normal(0.0, math.radians(2.5), size=n),
            -self.max_bank_rad,
            self.max_bank_rad,
        )
        self.vz = np.clip(self.vz[idx] + self._rng.normal(0.0, 0.15, size=n), -12.0, 12.0)

        # Inject a 12% kinematic proposal cohort around the latest measurement & observed turn rate
        # so abrupt break-turns / reversals lock on within 1 telemetry cycle.
        if bank_hint_rad is not None:
            k = max(4, int(0.12 * n))
            hdg_rad = math.radians(meas.heading_deg % 360.0)
            spd = float(np.clip(meas.speed_mps if meas.speed_mps > 1.0 else 14.0, self.min_speed_mps, self.max_speed_mps))
            self.east[:k] = meas.east_m + self._rng.normal(0.0, 1.5, size=k)
            self.north[:k] = meas.north_m + self._rng.normal(0.0, 1.5, size=k)
            self.alt[:k] = np.clip(meas.alt_agl + self._rng.normal(0.0, 1.0, size=k), 5.0, 350.0)
            self.heading[:k] = (hdg_rad + self._rng.normal(0.0, math.radians(3.0), size=k)) % (2.0 * np.pi)
            self.speed[:k] = np.clip(spd + self._rng.normal(0.0, 0.8, size=k), self.min_speed_mps, self.max_speed_mps)
            self.roll[:k] = np.clip(
                bank_hint_rad + self._rng.normal(0.0, math.radians(5.5), size=k),
                -self.max_bank_rad,
                self.max_bank_rad,
            )
            self.vz[:k] = np.clip(meas.vz_u + self._rng.normal(0.0, 0.5, size=k), -12.0, 12.0)

        self.weights.fill(1.0 / n)

    def update(self, meas: RivalTrack, now_s: Optional[float] = None) -> None:
        """Assimilate a 1 Hz server telemetry measurement into the particle cloud."""
        t_meas = float(meas.timestamp if now_s is None else now_s)
        if t_meas > self._last_time_s + 1e-4:
            self.predict(t_meas - self._last_time_s)

        meas_hdg_rad = math.radians(meas.heading_deg % 360.0)
        meas_spd = float(
            np.clip(meas.speed_mps if meas.speed_mps > 1.0 else 14.0, self.min_speed_mps, self.max_speed_mps)
        )

        # Estimate instantaneous bank hint from observed 1 Hz heading change rate
        bank_hint_rad: Optional[float] = None
        dt_meas = t_meas - self._last_meas_time_s
        if 0.20 <= dt_meas <= 3.0:
            dpsi_obs = _wrap_angle_rad(meas_hdg_rad - self._last_meas_heading_rad)
            psi_dot_obs = dpsi_obs / dt_meas
            bank_hint_rad = float(
                np.clip(math.atan((psi_dot_obs * meas_spd) / GRAVITY_MPS2), -self.max_bank_rad, self.max_bank_rad)
            )

        # Guard against telemetry teleport / reset (kidnapped target recovery)
        est_e = float(np.sum(self.weights * self.east))
        est_n = float(np.sum(self.weights * self.north))
        if math.hypot(est_e - meas.east_m, est_n - meas.north_m) > self.reinit_distance_m:
            self._initialize_particles(meas, bank_hint_rad=bank_hint_rad)
            self._last_time_s = t_meas
            self._last_meas_time_s = t_meas
            self._last_meas_heading_rad = meas_hdg_rad
            self._last_meas_lat = float(meas.lat)
            self._last_meas_lon = float(meas.lon)
            self._last_meas_lag_s = float(meas.time_lag_s)
            return

        de = self.east - meas.east_m
        dn = self.north - meas.north_m
        du = self.alt - meas.alt_agl
        dpsi = _wrap_angle_rad_vec(self.heading - meas_hdg_rad)
        dv = self.speed - meas_spd
        dvz = self.vz - meas.vz_u

        log_lik = -0.5 * (
            (de * de + dn * dn) / (self.sigma_meas_pos_m ** 2)
            + (du * du) / (self.sigma_meas_alt_m ** 2)
            + (dpsi * dpsi) / (self.sigma_meas_hdg_rad ** 2)
            + (dv * dv) / (self.sigma_meas_speed_mps ** 2)
            + (dvz * dvz) / (self.sigma_meas_vz_mps ** 2)
        )

        # Numerically stable log-sum-exp weight update
        log_w = np.log(np.maximum(self.weights, 1e-300)) + log_lik
        log_w -= float(np.max(log_w))
        w = np.exp(log_w)
        w_sum = float(np.sum(w))
        if not math.isfinite(w_sum) or w_sum <= 1e-300:
            self._initialize_particles(meas, bank_hint_rad=bank_hint_rad)
        else:
            self.weights = w / w_sum
            if self.effective_sample_size < self.resample_ratio * self.num_particles:
                self._systematic_resample(meas, bank_hint_rad=bank_hint_rad)

        self._last_time_s = max(self._last_time_s, t_meas)
        self._last_meas_time_s = t_meas
        self._last_meas_heading_rad = meas_hdg_rad
        self._last_meas_lat = float(meas.lat)
        self._last_meas_lon = float(meas.lon)
        self._last_meas_lag_s = float(meas.time_lag_s)

    def estimate(self, now_s: Optional[float] = None) -> RivalTrack:
        """Compute minimum-variance weighted state estimate (with circular heading mean)."""
        t_now = self._last_time_s if now_s is None else float(now_s)
        w = self.weights
        e = float(np.sum(w * self.east))
        n = float(np.sum(w * self.north))
        u = float(np.clip(np.sum(w * self.alt), 5.0, 350.0))

        # Circular mean for compass heading (immune to 355 deg / 5 deg wraparound)
        sin_h = float(np.sum(w * np.sin(self.heading)))
        cos_h = float(np.sum(w * np.cos(self.heading)))
        hdg_rad = math.atan2(sin_h, cos_h) % (2.0 * math.pi)
        hdg_deg = math.degrees(hdg_rad) % 360.0

        spd = float(np.sum(w * self.speed))
        vz = float(np.sum(w * self.vz))
        vx_e = spd * math.sin(hdg_rad)
        vy_n = spd * math.cos(hdg_rad)

        if self.origin is not None:
            lat, lon, _ = enu_to_wgs84(e, n, u, self.origin)
        else:
            lat, lon = self._last_meas_lat, self._last_meas_lon

        dt_since_meas = max(0.0, t_now - self._last_meas_time_s)
        return RivalTrack(
            team_id=self.team_id,
            lat=lat,
            lon=lon,
            alt_agl=u,
            east_m=e,
            north_m=n,
            heading_deg=hdg_deg,
            speed_mps=spd,
            vx_e=vx_e,
            vy_n=vy_n,
            vz_u=vz,
            time_lag_s=self._last_meas_lag_s + dt_since_meas,
            timestamp=t_now,
        )

    def predict_to(self, now_s: float) -> RivalTrack:
        """Propagate particles smoothly to now_s (capped by max_extrapolate_s) and return estimate."""
        t_target = min(float(now_s), self._last_meas_time_s + self.max_extrapolate_s)
        dt = t_target - self._last_time_s
        if dt > 1e-4:
            self.predict(dt)
        return self.estimate(now_s=now_s)


class MultiTargetParticleTracker:
    """Manages one FixedWingParticleFilter per rival team for 1 Hz -> 20 Hz upsampling."""

    def __init__(
        self,
        origin: Optional[Origin] = None,
        num_particles: int = 400,
        stale_timeout_s: float = 3.2,
        max_extrapolate_s: float = 2.5,
        max_missed_ingests: int = 3,
        seed: Optional[int] = None,
    ) -> None:
        self.origin = origin
        self.num_particles = int(num_particles)
        self.stale_timeout_s = float(stale_timeout_s)
        self.max_extrapolate_s = float(max_extrapolate_s)
        self.max_missed_ingests = max(1, int(max_missed_ingests))
        self._base_seed = seed
        self._filters: Dict[int, FixedWingParticleFilter] = {}
        self._missed_ingests: Dict[int, int] = {}

    @property
    def active_team_ids(self) -> List[int]:
        return sorted(self._filters.keys())

    def get_filter(self, team_id: int) -> Optional[FixedWingParticleFilter]:
        return self._filters.get(int(team_id))

    def reset(self) -> None:
        self._filters.clear()
        self._missed_ingests.clear()

    def ingest_server_tracks(self, tracks: Sequence[RivalTrack], now_s: Optional[float] = None) -> None:
        """Assimilate a fresh 1 Hz batch of parsed RivalTracks from the judge server."""
        t_now = time.monotonic() if now_s is None else float(now_s)
        seen_tids = set()
        for tr in tracks:
            tid = int(tr.team_id)
            seen_tids.add(tid)
            self._missed_ingests[tid] = 0
            flt = self._filters.get(tid)
            if flt is None:
                flt_seed = None if self._base_seed is None else (self._base_seed + tid * 997)
                self._filters[tid] = FixedWingParticleFilter(
                    initial_track=tr,
                    origin=self.origin,
                    num_particles=self.num_particles,
                    max_extrapolate_s=self.max_extrapolate_s,
                    seed=flt_seed,
                )
            else:
                meas_t = float(tr.timestamp if now_s is None else now_s)
                if meas_t > flt.last_measurement_time_s + 1e-4:
                    flt.update(tr, now_s=meas_t)

        # Prune rivals that landed/dropped off server telemetry (no lingering ghost targets)
        stale_ids: List[int] = []
        for tid, flt in self._filters.items():
            if tid not in seen_tids:
                self._missed_ingests[tid] = self._missed_ingests.get(tid, 0) + 1
            if (
                (t_now - flt.last_measurement_time_s) > self.stale_timeout_s
                or self._missed_ingests.get(tid, 0) >= self.max_missed_ingests
            ):
                stale_ids.append(tid)
        for tid in stale_ids:
            del self._filters[tid]
            self._missed_ingests.pop(tid, None)

    def predict_all(self, now_s: Optional[float] = None) -> List[RivalTrack]:
        """Return smooth 20 Hz kinematically predicted RivalTracks for all active rivals."""
        t_now = time.monotonic() if now_s is None else float(now_s)
        stale_ids = [
            tid for tid, flt in self._filters.items() if (t_now - flt.last_measurement_time_s) > self.stale_timeout_s
        ]
        for tid in stale_ids:
            del self._filters[tid]
            self._missed_ingests.pop(tid, None)
        return [self._filters[tid].predict_to(t_now) for tid in sorted(self._filters.keys())]
