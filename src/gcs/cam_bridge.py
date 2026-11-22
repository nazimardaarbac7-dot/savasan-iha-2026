"""Lightweight ROS 2 nose-camera to HTTP MJPEG / JPEG snapshot bridge for Web GCS.

Runs inside the simulation container (`savasan-sim`) using only stdlib HTTP,
OpenCV, NumPy, and ROS 2 (`rclpy` + `sensor_msgs`). Exposes port 8081:
  - GET /health       -> JSON status and frame counters
  - GET /snapshot.jpg -> latest JPEG frame
  - GET /mjpeg        -> multipart MJPEG stream
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Optional

import cv2
import numpy as np


DEFAULT_ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "/workspace/sim/artifacts"))


class _FrameStore:
    """Thread-safe container for latest encoded JPEG frame from ROS 2 or HUD artifacts."""

    def __init__(self, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_ts: float = 0.0
        self._frame_count: int = 0
        self._started_ts: float = time.monotonic()

    def update_bgr(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        annotated = frame_bgr.copy()
        # Draw subtle yellow A_V reticle when streaming raw simulator camera
        x1, y1 = int(round(0.25 * w)), int(round(0.10 * h))
        x2, y2 = int(round(0.75 * w)), int(round(0.90 * h))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 210, 255), 1)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with self._lock:
                self._latest_jpeg = bytes(buf)
                self._latest_ts = time.monotonic()
                self._frame_count += 1

    def get_jpeg(self) -> Optional[bytes]:
        live_hud = self.artifacts_dir / "live_hud_frame.jpg"
        try:
            if live_hud.exists() and (time.time() - live_hud.stat().st_mtime) <= 2.5:
                data = live_hud.read_bytes()
                if len(data) > 512:
                    return data
        except OSError:
            pass
        with self._lock:
            return self._latest_jpeg

    def stats(self) -> dict:
        with self._lock:
            elapsed = max(0.1, time.monotonic() - self._started_ts)
            age = (time.monotonic() - self._latest_ts) if self._latest_ts > 0 else None
            return {
                "status": "ok",
                "frames": self._frame_count,
                "avg_fps": round(self._frame_count / elapsed, 2),
                "latest_frame_age_s": round(age, 3) if age is not None else None,
            }


def _start_ros_camera_thread(store: _FrameStore, topic: str, stop_evt: threading.Event) -> threading.Thread:
    def _worker() -> None:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Image

        rclpy.init()

        class BridgeNode(Node):
            def __init__(self) -> None:
                super().__init__("gcs_cam_bridge")
                self.sub = self.create_subscription(Image, topic, self._cb, 5)

            def _cb(self, msg: Image) -> None:
                arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))
                enc = (msg.encoding or "rgb8").lower()
                if "bgr" in enc:
                    bgr = arr[:, :, :3].copy()
                else:
                    bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
                store.update_bgr(bgr)

        node = BridgeNode()
        try:
            while not stop_evt.is_set() and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

    t = threading.Thread(target=_worker, daemon=True, name="ros2-cam-bridge")
    t.start()
    return t


def run_bridge(host: str = "0.0.0.0", port: int = 8081, topic: str = "/uav_0/camera/image_raw") -> None:
    """Start HTTP MJPEG/snapshot camera bridge server."""
    store = _FrameStore()
    stop_evt = threading.Event()
    _start_ros_camera_thread(store, topic, stop_evt)

    class CamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                body = json.dumps(store.stats()).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/snapshot.jpg":
                jpg = store.get_jpeg()
                if jpg is None:
                    self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/mjpeg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while not stop_evt.is_set():
                        jpg = store.get_jpeg()
                        if jpg is not None:
                            header = (
                                b"--frame\r\nContent-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header + jpg + b"\r\n")
                            self.wfile.flush()
                        time.sleep(0.066)
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self.send_response(HTTPStatus.NOT_FOUND)
            self.send_header("Content-Length", "0")
            self.end_headers()

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((host, port), CamHandler)
    print(f"[cam_bridge] Serving ROS 2 topic '{topic}' on http://{host}:{port}/mjpeg", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="TEKNOFEST ROS 2 Nose-Camera HTTP Bridge")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--topic", default="/uav_0/camera/image_raw")
    args = parser.parse_args()
    run_bridge(host=args.host, port=args.port, topic=args.topic)


if __name__ == "__main__":
    main()
