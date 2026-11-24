"""Thread-safe pymavlink client tailored for ArduPlane fixed-wing SITL and hardware."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import queue
import threading
import time
from typing import Deque, Dict, List, Optional

from pymavlink import mavutil

ARDUPLANE_MODE_MAP = {
    "MANUAL": 0,
    "CIRCLE": 1,
    "STABILIZE": 2,
    "TRAINING": 3,
    "ACRO": 4,
    "FBWA": 5,
    "FBWB": 6,
    "CRUISE": 7,
    "AUTOTUNE": 8,
    "AUTO": 10,
    "RTL": 11,
    "LOITER": 12,
    "TAKEOFF": 13,
    "AVOID_ADSB": 14,
    "GUIDED": 15,
    "INITIALIZING": 16,
}
ARDUPLANE_MODE_NAMES = {v: k for k, v in ARDUPLANE_MODE_MAP.items()}
AUTONOMOUS_MODE_NAMES = {"AUTO", "GUIDED", "RTL", "LOITER", "TAKEOFF", "AVOID_ADSB"}


@dataclass
class MissionWaypoint:
    """MAVLink mission item definition."""

    seq: int
    command: int
    lat: float
    lon: float
    alt_m: float
    param1: float = 0.0
    param2: float = 0.0
    param3: float = 0.0
    param4: float = 0.0
    frame: int = mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT
    autocontinue: int = 1


@dataclass
class PlaneState:
    """Latest fused autopilot telemetry state."""

    lat: float = 0.0
    lon: float = 0.0
    alt_agl: float = 0.0
    alt_msl: float = 0.0
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    yaw_rad: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    heading_deg: float = 0.0
    airspeed: float = 0.0
    groundspeed: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    climb_rate: float = 0.0
    mode: str = "UNKNOWN"
    custom_mode: int = -1
    armed: bool = False
    battery_pct: int = 100
    mission_seq: int = 0
    timestamp: float = 0.0

    @property
    def is_autonomous(self) -> bool:
        return self.mode in AUTONOMOUS_MODE_NAMES


def _euler_to_quaternion(roll: float, pitch: float, yaw: float) -> List[float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return [w, x, y, z]


class ArduPlaneClient:
    """Single-reader-thread MAVLink client for ArduPlane."""

    def __init__(self, endpoint: str = "tcp:127.0.0.1:5763") -> None:
        self.endpoint = endpoint
        self._conn = None
        self._stop_event = threading.Event()
        self._rx_thread: Optional[threading.Thread] = None
        self._tx_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._state = PlaneState()
        self._mission_queue: queue.Queue = queue.Queue()
        self._ack_queue: queue.Queue = queue.Queue()
        self._params: Dict[str, float] = {}
        self._param_cond = threading.Condition()
        self._status_log: Deque[str] = deque(maxlen=100)

    def connect(self, timeout_s: float = 20.0) -> PlaneState:
        """Connect to MAVLink endpoint, wait for heartbeat, and start reader thread."""
        self._conn = mavutil.mavlink_connection(self.endpoint, autoreconnect=False)
        hb = self._conn.wait_heartbeat(timeout=timeout_s)
        if hb is None:
            raise TimeoutError(f"No MAVLink heartbeat on {self.endpoint} within {timeout_s}s")

        self._stop_event.clear()
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True, name="mav-rx")
        self._rx_thread.start()

        with self._tx_lock:
            self._conn.mav.request_data_stream_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_DATA_STREAM_ALL,
                10,
                1,
            )

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            st = self.get_state()
            if st.lat != 0.0 and st.timestamp > 0.0:
                return st
            time.sleep(0.1)
        return self.get_state()

    def close(self) -> None:
        self._stop_event.set()
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=2.0)
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _rx_loop(self) -> None:
        while not self._stop_event.is_set() and self._conn is not None:
            try:
                msg = self._conn.recv_match(blocking=True, timeout=0.2)
            except Exception:
                time.sleep(0.05)
                continue
            if msg is None:
                continue

            mtype = msg.get_type()
            now = time.monotonic()
            if mtype == "HEARTBEAT" and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                cm = int(msg.custom_mode)
                armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                with self._state_lock:
                    self._state.custom_mode = cm
                    self._state.mode = ARDUPLANE_MODE_NAMES.get(cm, f"MODE_{cm}")
                    self._state.armed = armed
                    self._state.timestamp = now
            elif mtype == "GLOBAL_POSITION_INT":
                with self._state_lock:
                    self._state.lat = msg.lat / 1e7
                    self._state.lon = msg.lon / 1e7
                    self._state.alt_msl = msg.alt / 1000.0
                    self._state.alt_agl = msg.relative_alt / 1000.0
                    self._state.vx = msg.vx / 100.0
                    self._state.vy = msg.vy / 100.0
                    self._state.vz = msg.vz / 100.0
                    if msg.hdg != 65535:
                        self._state.heading_deg = msg.hdg / 100.0
                    self._state.timestamp = now
            elif mtype == "ATTITUDE":
                with self._state_lock:
                    self._state.roll_rad = float(msg.roll)
                    self._state.pitch_rad = float(msg.pitch)
                    self._state.yaw_rad = float(msg.yaw)
                    self._state.roll_deg = math.degrees(msg.roll)
                    self._state.pitch_deg = math.degrees(msg.pitch)
                    self._state.timestamp = now
            elif mtype == "VFR_HUD":
                with self._state_lock:
                    self._state.airspeed = float(msg.airspeed)
                    self._state.groundspeed = float(msg.groundspeed)
                    self._state.climb_rate = float(msg.climb)
                    self._state.heading_deg = float(msg.heading)
                    self._state.timestamp = now
            elif mtype == "SYS_STATUS":
                bat = int(msg.battery_remaining)
                with self._state_lock:
                    self._state.battery_pct = bat if 0 <= bat <= 100 else 100
            elif mtype == "MISSION_CURRENT":
                with self._state_lock:
                    self._state.mission_seq = int(msg.seq)
            elif mtype in ("MISSION_REQUEST", "MISSION_REQUEST_INT", "MISSION_ACK"):
                self._mission_queue.put(msg)
            elif mtype == "COMMAND_ACK":
                self._ack_queue.put(msg)
            elif mtype == "PARAM_VALUE":
                pid = msg.param_id.rstrip("\x00") if isinstance(msg.param_id, str) else msg.param_id.decode("ascii", "ignore").rstrip("\x00")
                with self._param_cond:
                    self._params[pid] = float(msg.param_value)
                    self._param_cond.notify_all()
            elif mtype == "STATUSTEXT":
                txt = msg.text.rstrip("\x00") if isinstance(msg.text, str) else str(msg.text)
                self._status_log.append(txt)

    def get_state(self) -> PlaneState:
        with self._state_lock:
            return PlaneState(**self._state.__dict__)

    def recent_status_texts(self) -> List[str]:
        return list(self._status_log)

    def _drain_queue(self, q: queue.Queue) -> None:
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def set_mode(self, mode_name: str, timeout_s: float = 8.0) -> bool:
        """Switch ArduPlane flight mode and wait until confirmed."""
        upper = mode_name.upper()
        if upper not in ARDUPLANE_MODE_MAP:
            raise ValueError(f"Unknown ArduPlane mode: {mode_name}")
        mode_id = ARDUPLANE_MODE_MAP[upper]
        assert self._conn is not None
        with self._tx_lock:
            self._conn.mav.set_mode_send(
                self._conn.target_system,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                mode_id,
            )
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.get_state().mode == upper:
                return True
            time.sleep(0.1)
        return False

    def arm(self, force: bool = False, timeout_s: float = 10.0) -> bool:
        """Arm the aircraft."""
        assert self._conn is not None
        magic = 21196.0 if force else 0.0
        with self._tx_lock:
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                1.0,
                magic,
                0,
                0,
                0,
                0,
                0,
            )
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.get_state().armed:
                return True
            time.sleep(0.1)
        return False

    def disarm(self, force: bool = False, timeout_s: float = 8.0) -> bool:
        """Disarm the aircraft."""
        assert self._conn is not None
        magic = 21196.0 if force else 0.0
        with self._tx_lock:
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                0.0,
                magic,
                0,
                0,
                0,
                0,
                0,
            )
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.get_state().armed:
                return True
            time.sleep(0.1)
        return False

    def set_param(self, name: str, value: float, timeout_s: float = 5.0) -> float:
        """Set an ArduPlane parameter and return the confirmed value."""
        assert self._conn is not None
        pname = name.encode("ascii")
        with self._param_cond:
            self._params.pop(name, None)
        with self._tx_lock:
            self._conn.mav.param_set_send(
                self._conn.target_system,
                self._conn.target_component,
                pname,
                float(value),
                mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
            )
        deadline = time.monotonic() + timeout_s
        with self._param_cond:
            while name not in self._params:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Timeout confirming param {name}")
                self._param_cond.wait(timeout=rem)
            return self._params[name]

    def set_param_nowait(self, name: str, value: float) -> None:
        """Send an ArduPlane parameter update without blocking on PARAM_VALUE ACK."""
        assert self._conn is not None
        pname = name.encode("ascii")
        with self._tx_lock:
            self._conn.mav.param_set_send(
                self._conn.target_system,
                self._conn.target_component,
                pname,
                float(value),
                mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
            )

    def get_param(self, name: str, timeout_s: float = 5.0) -> float:
        """Fetch an ArduPlane parameter value."""
        assert self._conn is not None
        with self._param_cond:
            self._params.pop(name, None)
        with self._tx_lock:
            self._conn.mav.param_request_read_send(
                self._conn.target_system,
                self._conn.target_component,
                name.encode("ascii"),
                -1,
            )
        deadline = time.monotonic() + timeout_s
        with self._param_cond:
            while name not in self._params:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Timeout reading param {name}")
                self._param_cond.wait(timeout=rem)
            return self._params[name]

    def upload_mission(self, items: List[MissionWaypoint], timeout_s: float = 15.0) -> None:
        """Upload a complete mission list using MAVLink mission protocol."""
        assert self._conn is not None
        self._drain_queue(self._mission_queue)
        count = len(items)
        with self._tx_lock:
            self._conn.mav.mission_count_send(
                self._conn.target_system,
                self._conn.target_component,
                count,
                mavutil.mavlink.MAV_MISSION_TYPE_MISSION,
            )

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rem = max(0.1, deadline - time.monotonic())
            try:
                msg = self._mission_queue.get(timeout=min(1.0, rem))
            except queue.Empty:
                continue

            mtype = msg.get_type()
            if mtype in ("MISSION_REQUEST", "MISSION_REQUEST_INT"):
                seq = int(msg.seq)
                if seq >= count:
                    raise ValueError(f"Autopilot requested invalid seq={seq} >= {count}")
                wp = items[seq]
                with self._tx_lock:
                    self._conn.mav.mission_item_int_send(
                        self._conn.target_system,
                        self._conn.target_component,
                        seq,
                        wp.frame,
                        wp.command,
                        1 if seq == 0 else 0,
                        wp.autocontinue,
                        wp.param1,
                        wp.param2,
                        wp.param3,
                        wp.param4,
                        int(round(wp.lat * 1e7)),
                        int(round(wp.lon * 1e7)),
                        float(wp.alt_m),
                        mavutil.mavlink.MAV_MISSION_TYPE_MISSION,
                    )
            elif mtype == "MISSION_ACK":
                if msg.type != mavutil.mavlink.MAV_MISSION_ACCEPTED:
                    raise RuntimeError(f"Mission rejected with ACK type={msg.type}")
                return
        raise TimeoutError("Timed out uploading mission to ArduPlane")

    def set_current_mission_seq(self, seq: int) -> None:
        assert self._conn is not None
        with self._tx_lock:
            self._conn.mav.mission_set_current_send(
                self._conn.target_system,
                self._conn.target_component,
                int(seq),
            )

    def goto_guided(self, lat: float, lon: float, alt_agl: float) -> None:
        """Command ArduPlane in GUIDED mode to fly to global position via L1 + TECS."""
        assert self._conn is not None
        with self._tx_lock:
            self._conn.mav.mission_item_int_send(
                self._conn.target_system,
                self._conn.target_component,
                0,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
                2,
                1,
                0.0,
                0.0,
                0.0,
                0.0,
                int(round(lat * 1e7)),
                int(round(lon * 1e7)),
                float(alt_agl),
            )

    def send_attitude_target(
        self,
        roll_rad: float,
        pitch_rad: float,
        throttle: float,
        yaw_rad: Optional[float] = None,
    ) -> None:
        """Send bank/pitch/throttle setpoint in GUIDED mode (for IBVS / APN inner loop)."""
        assert self._conn is not None
        st = self.get_state()
        use_yaw = st.yaw_rad if yaw_rad is None else yaw_rad
        q = _euler_to_quaternion(roll_rad, pitch_rad, use_yaw)
        thrust = max(0.0, min(1.0, float(throttle)))
        type_mask = 0b00000111  # ignore body roll/pitch/yaw rates, use quaternion + thrust
        with self._tx_lock:
            self._conn.mav.set_attitude_target_send(
                0,
                self._conn.target_system,
                self._conn.target_component,
                type_mask,
                q,
                0.0,
                0.0,
                0.0,
                thrust,
            )

    def set_airspeed(self, airspeed_mps: float) -> None:
        """Command target airspeed setpoint via MAV_CMD_DO_CHANGE_SPEED."""
        assert self._conn is not None
        speed = max(10.0, min(28.0, float(airspeed_mps)))
        with self._tx_lock:
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED,
                0,
                0.0,
                speed,
                -1.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )

    def configure_failsafe(self) -> Dict[str, float]:
        """Enforce TEKNOFEST Section 9 RTL failsafe settings on ArduPlane."""
        settings = {
            "FS_SHORT_ACTN": 1.0,
            "FS_LONG_ACTN": 1.0,
            "RTL_AUTOLAND": 0.0,
            "RTL_ALTITUDE": 100.0,
            "THR_FAILSAFE": 1.0,
        }
        confirmed: Dict[str, float] = {}
        for k, v in settings.items():
            confirmed[k] = self.set_param(k, v)
        return confirmed
