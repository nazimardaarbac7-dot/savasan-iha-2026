"""End-to-end Phase 1 verification inside the savasan-sim container."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import httpx
import numpy as np
from pymavlink import mavutil
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


def check_glx() -> dict:
    res = subprocess.run(["glxinfo", "-B"], capture_output=True, text=True, timeout=15)
    lines = [
        ln.strip()
        for ln in res.stdout.splitlines()
        if any(k in ln for k in ("direct rendering", "Device:", "Accelerated:", "OpenGL renderer"))
    ]
    return {"rc": res.returncode, "info": lines}


def check_gz_and_ros_topics(timeout_s: float = 30.0) -> tuple[list[str], list[str]]:
    deadline = time.monotonic() + timeout_s
    gz_topics: list[str] = []
    ros_topics: list[str] = []
    while time.monotonic() < deadline:
        gz_out = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, timeout=15)
        gz_topics = [ln.strip() for ln in gz_out.stdout.splitlines() if ln.strip()]
        ros_out = subprocess.run(["ros2", "topic", "list"], capture_output=True, text=True, timeout=15)
        ros_topics = [ln.strip() for ln in ros_out.stdout.splitlines() if ln.strip()]
        if "/uav_0/camera/image_raw" in gz_topics and "/uav_0/camera/image_raw" in ros_topics and "/clock" in ros_topics:
            return gz_topics, ros_topics
        time.sleep(1.0)
    return gz_topics, ros_topics


def capture_nose_camera(topic: str, out_jpg: str, timeout_s: float = 20.0) -> dict:
    rclpy.init()
    captured = {}

    class SnapNode(Node):
        def __init__(self) -> None:
            super().__init__("phase1_cam_verifier")
            self.sub = self.create_subscription(Image, topic, self._cb, 1)

        def _cb(self, msg: Image) -> None:
            if captured:
                return
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))
            if msg.encoding.lower() in ("rgb8", "rgba8"):
                bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
            else:
                bgr = arr[:, :, :3]
            cv2.imwrite(out_jpg, bgr)
            captured["shape"] = list(bgr.shape)
            captured["encoding"] = msg.encoding
            captured["mean_brightness"] = round(float(bgr.mean()), 2)

    node = SnapNode()
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline and not captured:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    if not captured:
        raise RuntimeError(f"No camera frame received on {topic} within {timeout_s}s")
    if captured["mean_brightness"] <= 2.0:
        raise RuntimeError(f"Camera frame looks black (mean_brightness={captured['mean_brightness']})")
    return captured


def check_mavlink_sitl(ports: list[int]) -> list[dict]:
    results = []
    for idx, port in enumerate(ports):
        conn = mavutil.mavlink_connection(f"tcp:127.0.0.1:{port}", autoreconnect=False)
        hb = conn.wait_heartbeat(timeout=15)
        if hb is None:
            raise RuntimeError(f"No MAVLink heartbeat on tcp:127.0.0.1:{port}")
        conn.mav.request_data_stream_send(
            conn.target_system,
            conn.target_component,
            mavutil.mavlink.MAV_DATA_STREAM_ALL,
            4,
            1,
        )
        pos = conn.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=15)
        att = conn.recv_match(type="ATTITUDE", blocking=True, timeout=15)
        conn.close()
        if pos is None or att is None:
            raise RuntimeError(f"Missing GLOBAL_POSITION_INT or ATTITUDE on port {port}")
        lat = pos.lat / 1e7
        lon = pos.lon / 1e7
        expected_sysid = idx + 1
        if conn.target_system != expected_sysid:
            raise RuntimeError(f"Expected sysid={expected_sysid} on port {port}, got {conn.target_system}")
        if not (37.9 <= lat <= 38.1 and 41.7 <= lon <= 42.0):
            raise RuntimeError(f"Unexpected GPS coordinates on port {port}: {lat}, {lon}")
        results.append({
            "instance": idx,
            "port": port,
            "sysid": conn.target_system,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "rel_alt_m": round(pos.relative_alt / 1000.0, 2),
            "roll_deg": round(float(np.degrees(att.roll)), 2),
            "pitch_deg": round(float(np.degrees(att.pitch)), 2),
            "yaw_deg": round(float(np.degrees(att.yaw)), 2),
        })
    return results


def check_mock_server(base_url: str, timeout_s: float = 25.0) -> dict:
    client = httpx.Client(base_url=base_url, timeout=5.0)
    qr = client.get("/api/qr_koordinati").json()
    hss = client.get("/api/hss_koordinatlari").json()
    deadline = time.monotonic() + timeout_s
    board = {}
    while time.monotonic() < deadline:
        board = client.get("/api/scoreboard").json()
        counts = [t["telemetry_count"] for t in board.get("teams", [])]
        if len(counts) == 3 and all(c >= 1 for c in counts):
            break
        time.sleep(1.0)
    else:
        raise RuntimeError(f"Not all 3 teams reported telemetry to mock_server: {board.get('teams')}")
    return {
        "qr": qr,
        "active_hss_count": len(hss.get("hss_koordinat_bilgileri", [])),
        "team_telemetry_counts": {t["takim_numarasi"]: t["telemetry_count"] for t in board["teams"]},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mav-ports", default="5763,5773,5783")
    parser.add_argument("--camera-topic", default="/uav_0/camera/image_raw")
    parser.add_argument("--out-jpg", default="/workspace/sim/artifacts/phase1_nose_cam.jpg")
    parser.add_argument("--server", default=os.environ.get("MOCK_SERVER_URL", "http://mock-server:8000"))
    args = parser.parse_args()

    ports = [int(p.strip()) for p in args.mav_ports.split(",") if p.strip()]
    report = {}
    report["glx"] = check_glx()
    gz_topics, ros_topics = check_gz_and_ros_topics()
    if "/uav_0/camera/image_raw" not in gz_topics:
        raise RuntimeError(f"Missing /uav_0/camera/image_raw in gz topics: {gz_topics[:15]}")
    if "/uav_0/camera/image_raw" not in ros_topics or "/clock" not in ros_topics:
        raise RuntimeError(f"Missing bridged ROS 2 topics: {ros_topics}")
    report["gz_topic_count"] = len(gz_topics)
    report["ros_topics"] = ros_topics
    report["camera"] = capture_nose_camera(args.camera_topic, args.out_jpg)
    report["sitl"] = check_mavlink_sitl(ports)
    report["mock_server"] = check_mock_server(args.server)
    print(json.dumps(report, indent=2))
    print("PHASE1_VERIFICATION_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
