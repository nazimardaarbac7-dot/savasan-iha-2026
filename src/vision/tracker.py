"""BoT-SORT multi-object tracker with Sparse Optical Flow Camera Motion Compensation (CMC)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.vision.detector import Detection


@dataclass(frozen=True)
class TrackedTarget:
    """Active tracked aerial target in image coordinates."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    hits: int
    age: int
    time_since_update: int
    vx: float
    vy: float
    label: str

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def w(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)

    def as_xyxy(self) -> Tuple[int, int, int, int]:
        return (int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2)))


class SparseOpticalFlowCMC:
    """Estimates frame-to-frame camera affine motion using sparse LK optical flow + RANSAC."""

    def __init__(self, max_corners: int = 120, quality_level: float = 0.02, min_distance: float = 15.0) -> None:
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self._prev_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return 2x3 float32 affine warp mapping previous frame coords into current frame coords."""
        identity = np.eye(2, 3, dtype=np.float32)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return identity

        pts_prev = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
        )
        if pts_prev is None or len(pts_prev) < 6:
            self._prev_gray = gray
            return identity

        pts_cur, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts_prev, None)
        self._prev_gray = gray
        if pts_cur is None or status is None:
            return identity

        good = status.flatten() == 1
        src = pts_prev[good].reshape(-1, 2)
        dst = pts_cur[good].reshape(-1, 2)
        if len(src) < 6:
            return identity

        M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.5)
        if M is None or inliers is None or int(np.sum(inliers)) < 5:
            return identity

        scale = float(np.hypot(M[0, 0], M[1, 0]))
        if not (0.85 <= scale <= 1.15):
            return identity
        return M.astype(np.float32)

    @staticmethod
    def warp_bbox(bbox: Tuple[float, float, float, float], M: np.ndarray) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox
        corners = np.array(
            [
                [x1, y1, 1.0],
                [x2, y1, 1.0],
                [x2, y2, 1.0],
                [x1, y2, 1.0],
            ],
            dtype=np.float32,
        )
        warped = corners @ M.T
        nx1 = float(np.min(warped[:, 0]))
        ny1 = float(np.min(warped[:, 1]))
        nx2 = float(np.max(warped[:, 0]))
        ny2 = float(np.max(warped[:, 1]))
        return (nx1, ny1, max(nx1 + 1.0, nx2), max(ny1 + 1.0, ny2))


class KalmanBBoxTrack:
    """8-state constant-velocity Kalman filter [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, track_id: int, det: Detection) -> None:
        self.track_id = track_id
        self.confidence = det.confidence
        self.label = det.label
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

        self.x = np.array([det.cx, det.cy, det.w, det.h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8, dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 25.0, 25.0, 200.0, 200.0, 100.0, 100.0])
        self.Q = np.diag([4.0, 4.0, 3.0, 3.0, 9.0, 9.0, 4.0, 4.0])
        self.R = np.diag([9.0, 9.0, 16.0, 16.0])

    @property
    def xyxy(self) -> Tuple[float, float, float, float]:
        cx, cy, w, h = self.x[0], self.x[1], max(2.0, self.x[2]), max(2.0, self.x[3])
        return (float(cx - 0.5 * w), float(cy - 0.5 * h), float(cx + 0.5 * w), float(cy + 0.5 * h))

    def apply_cmc(self, M: np.ndarray) -> None:
        """Compensate prior state center & velocity using affine camera transform M."""
        p = np.array([self.x[0], self.x[1], 1.0], dtype=np.float64)
        np_xy = M.astype(np.float64) @ p
        self.x[0] = np_xy[0]
        self.x[1] = np_xy[1]
        self.x[4:6] = M[:, :2].astype(np.float64) @ self.x[4:6]

    def predict(self) -> Tuple[float, float, float, float]:
        self.x = self.F @ self.x
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return self.xyxy

    def update(self, det: Detection) -> None:
        z = np.array([det.cx, det.cy, det.w, det.h], dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        self.confidence = det.confidence
        self.label = det.label
        self.hits += 1
        self.time_since_update = 0

    def to_tracked(self) -> TrackedTarget:
        x1, y1, x2, y2 = self.xyxy
        return TrackedTarget(
            track_id=self.track_id,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=self.confidence,
            hits=self.hits,
            age=self.age,
            time_since_update=self.time_since_update,
            vx=float(self.x[4]),
            vy=float(self.x[5]),
            label=self.label,
        )


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


class BoTSORTTracker:
    """Two-stage ByteTrack/BoT-SORT association with Sparse Optical Flow CMC."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        iou_thresh: float = 0.20,
        max_center_dist_px: float = 55.0,
        max_age: int = 12,
        min_hits: int = 2,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_center_dist_px = max_center_dist_px
        self.max_age = max_age
        self.min_hits = min_hits
        self.cmc = SparseOpticalFlowCMC()
        self._tracks: List[KalmanBBoxTrack] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self.cmc.reset()

    def _associate(
        self,
        track_indices: Sequence[int],
        dets: Sequence[Detection],
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not track_indices or not dets:
            return [], list(track_indices), list(range(len(dets)))

        pairs: List[Tuple[float, int, int]] = []
        for ti in track_indices:
            tb = self._tracks[ti].xyxy
            tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
            for di, det in enumerate(dets):
                db = (det.x1, det.y1, det.x2, det.y2)
                iou = _bbox_iou(tb, db)
                dist = float(np.hypot(det.cx - tcx, det.cy - tcy))
                if iou >= self.iou_thresh or dist <= self.max_center_dist_px:
                    score = 2.0 * iou + max(0.0, 1.0 - dist / (self.max_center_dist_px + 1e-6))
                    pairs.append((score, ti, di))

        pairs.sort(key=lambda item: item[0], reverse=True)
        matched_t = set()
        matched_d = set()
        matches: List[Tuple[int, int]] = []
        for _, ti, di in pairs:
            if ti in matched_t or di in matched_d:
                continue
            matched_t.add(ti)
            matched_d.add(di)
            matches.append((ti, di))

        unmatched_t = [ti for ti in track_indices if ti not in matched_t]
        unmatched_d = [di for di in range(len(dets)) if di not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(self, frame_bgr: np.ndarray, detections: Sequence[Detection]) -> List[TrackedTarget]:
        M = self.cmc.estimate(frame_bgr)
        for trk in self._tracks:
            trk.apply_cmc(M)
            trk.predict()

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        all_track_idxs = list(range(len(self._tracks)))
        m_high, rem_tracks, unm_high_dets = self._associate(all_track_idxs, high_dets)
        for ti, di in m_high:
            self._tracks[ti].update(high_dets[di])

        if low_dets and rem_tracks:
            m_low, rem_tracks, _ = self._associate(rem_tracks, low_dets)
            for ti, di in m_low:
                self._tracks[ti].update(low_dets[di])

        for di in unm_high_dets:
            self._tracks.append(KalmanBBoxTrack(self._next_id, high_dets[di]))
            self._next_id += 1

        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_age]
        return [
            t.to_tracked()
            for t in self._tracks
            if t.time_since_update == 0 and t.hits >= self.min_hits
        ]
