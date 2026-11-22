"""TEKNOFEST 2026 Section 11 compliant competition evaluation MP4 video recorder & HUD overlay."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import cv2
import numpy as np

from src.flight_core.mavlink_client import PlaneState
from src.vision.kamikaze import QrDetection
from src.vision.lockon_engine import LockOnEngine, LockOnStatus, av_rect
from src.vision.tracker import TrackedTarget


class EvaluationVideoRecorder:
    """Records constant-FPS >=640x480 MP4 video with top-right millisecond server time and A_V/A_H overlays."""

    def __init__(
        self,
        out_path: str | Path,
        width: int = 640,
        height: int = 480,
        fps: float = 20.0,
        fourcc_str: str = "mp4v",
    ) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = max(640, int(width))
        self.height = max(480, int(height))
        self.fps = max(15.0, float(fps))
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        self._writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (self.width, self.height))
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {self.out_path}")
        self.frames_written = 0

    @staticmethod
    def format_server_time(st: Optional[Dict[str, int]]) -> str:
        if not st:
            return "00 00:00:00.000"
        return (
            f"{int(st.get('gun', 0)):02d} "
            f"{int(st.get('saat', 0)):02d}:{int(st.get('dakika', 0)):02d}:"
            f"{int(st.get('saniye', 0)):02d}.{int(st.get('milisaniye', 0)):03d}"
        )

    def annotate_frame(
        self,
        frame_bgr: np.ndarray,
        server_time_dict: Optional[Dict[str, int]],
        own_state: Optional[PlaneState] = None,
        bt_branch: str = "",
        tracks: Sequence[TrackedTarget] = (),
        lock_status: Optional[LockOnStatus] = None,
        qr_det: Optional[QrDetection] = None,
    ) -> np.ndarray:
        """Render TEKNOFEST HUD overlays directly onto full-frame image without borders."""
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            canvas = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        else:
            canvas = frame_bgr.copy()

        # 1. Target Hit Area A_V ([25%..75%] width, [10%..90%] height)
        av_x1, av_y1, av_x2, av_y2 = av_rect(self.width, self.height)
        cv2.rectangle(canvas, (av_x1, av_y1), (av_x2, av_y2), (0, 220, 255), thickness=1)

        # 2. Non-locked candidate tracks + strict #FF0000 A_H rectangle on locked target
        locked_tid = lock_status.target_track_id if (lock_status and (lock_status.active or lock_status.completed_event)) else None
        for trk in tracks:
            bx1, by1, bx2, by2 = trk.as_xyxy()
            if trk.track_id == locked_tid:
                LockOnEngine.draw_lockon_box(canvas, (bx1, by1, bx2, by2))
            else:
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (255, 210, 0), thickness=1)
                cv2.putText(
                    canvas,
                    f"ID:{trk.track_id}",
                    (bx1, max(14, by1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 210, 0),
                    1,
                    cv2.LINE_AA,
                )

        if lock_status is not None and lock_status.bbox_xyxy is not None and (lock_status.active or lock_status.completed_event):
            LockOnEngine.draw_lockon_box(canvas, lock_status.bbox_xyxy)

        # 3. QR overlay when detected
        if qr_det is not None:
            pts = np.round(qr_det.points_xy).astype(np.int32).reshape((-1, 1, 2))
            if len(pts) >= 4:
                cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            qx1, qy1, _, _ = qr_det.bbox_xyxy
            cv2.putText(
                canvas,
                f"QR:{qr_det.text[:24]}",
                (max(8, qx1), max(18, qy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        # 4. Top-right server millisecond clock (TEKNOFEST Section 11)
        ts_str = self.format_server_time(server_time_dict)
        (tw, th), _ = cv2.getTextSize(ts_str, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        tx = self.width - tw - 10
        cv2.rectangle(canvas, (tx - 6, 4), (self.width - 4, th + 14), (16, 20, 28), thickness=-1)
        cv2.putText(canvas, ts_str, (tx, th + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        # 5. Top-left compact telemetry & lock timer
        if own_state is not None:
            hud_line = (
                f"ALT {own_state.alt_agl:.1f}m | SPD {own_state.airspeed:.1f}m/s | "
                f"HDG {own_state.heading_deg:.0f} | {own_state.mode}"
            )
            cv2.rectangle(canvas, (4, 4), (415, 26), (16, 20, 28), thickness=-1)
            cv2.putText(canvas, hud_line, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 245, 255), 1, cv2.LINE_AA)

        if bt_branch:
            cv2.putText(canvas, bt_branch, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 255, 170), 1, cv2.LINE_AA)

        if lock_status is not None and (lock_status.active or lock_status.completed_event):
            lock_txt = f"LOCK {lock_status.elapsed_s:.2f} / {lock_status.required_s:.2f}s"
            cv2.rectangle(canvas, (4, 48), (185, 70), (0, 0, 140), thickness=-1)
            cv2.putText(canvas, lock_txt, (8, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        return canvas

    def write_frame(
        self,
        frame_bgr: np.ndarray,
        server_time_dict: Optional[Dict[str, int]],
        own_state: Optional[PlaneState] = None,
        bt_branch: str = "",
        tracks: Sequence[TrackedTarget] = (),
        lock_status: Optional[LockOnStatus] = None,
        qr_det: Optional[QrDetection] = None,
    ) -> np.ndarray:
        annotated = self.annotate_frame(
            frame_bgr=frame_bgr,
            server_time_dict=server_time_dict,
            own_state=own_state,
            bt_branch=bt_branch,
            tracks=tracks,
            lock_status=lock_status,
            qr_det=qr_det,
        )
        self._writer.write(annotated)
        self.frames_written += 1
        return annotated

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None  # type: ignore[assignment]
