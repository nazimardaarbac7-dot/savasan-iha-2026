"""TEKNOFEST 2026 Section 6.1 compliant Lock-On validator and state machine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from src.vision.tracker import TrackedTarget


def av_rect(width: int, height: int) -> Tuple[int, int, int, int]:
    """Return TEKNOFEST Target Hit Area A_V: horizontal [25%, 75%], vertical [10%, 90%]."""
    return (
        int(round(0.25 * width)),
        int(round(0.10 * height)),
        int(round(0.75 * width)),
        int(round(0.90 * height)),
    )


def is_valid_lock_frame(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    min_size_ratio: float = 0.05,
) -> bool:
    """Return True if bbox lies strictly inside A_V and spans >=5% frame width OR height."""
    av_x1, av_y1, av_x2, av_y2 = av_rect(width, height)
    if x1 < av_x1 or y1 < av_y1 or x2 > av_x2 or y2 > av_y2:
        return False
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    return (bw / max(1, width) >= min_size_ratio) or (bh / max(1, height) >= min_size_ratio)


@dataclass(frozen=True)
class LockOnEvent:
    """Validated lock-on completion event ready for POST /api/kilitlenme_bilgisi."""

    start_time: Dict[str, int]
    end_time: Dict[str, int]
    duration_s: float
    target_team_id: Optional[int]
    bbox_xyxy: Tuple[int, int, int, int]


@dataclass(frozen=True)
class LockOnStatus:
    """Per-frame TEKNOFEST lock-on telemetry & HUD state."""

    active: bool
    elapsed_s: float
    required_s: float
    missing_gap_s: float
    valid_this_frame: bool
    target_track_id: Optional[int]
    target_team_id: Optional[int]
    bbox_xyxy: Optional[Tuple[int, int, int, int]]
    completed_event: Optional[LockOnEvent] = None


class LockOnEngine:
    """Enforces 4.0s+ continuous A_V containment, >=5% size, <=200ms gaps, and non-repeat rule."""

    def __init__(
        self,
        required_duration_s: float = 4.15,
        max_gap_s: float = 0.200,
        min_size_ratio: float = 0.05,
    ) -> None:
        self.required_duration_s = required_duration_s
        self.max_gap_s = max_gap_s
        self.min_size_ratio = min_size_ratio
        self.last_locked_team_id: Optional[int] = None

        self._active_track_id: Optional[int] = None
        self._active_team_id: Optional[int] = None
        self._start_mono: Optional[float] = None
        self._last_valid_mono: Optional[float] = None
        self._miss_started_mono: Optional[float] = None
        self._start_server_time: Optional[Dict[str, int]] = None
        self._cumulative_missing_s: float = 0.0
        self._last_bbox: Optional[Tuple[int, int, int, int]] = None

    def _clear_active(self) -> None:
        self._active_track_id = None
        self._active_team_id = None
        self._start_mono = None
        self._last_valid_mono = None
        self._miss_started_mono = None
        self._start_server_time = None
        self._cumulative_missing_s = 0.0
        self._last_bbox = None

    def reset_all(self) -> None:
        self._clear_active()
        self.last_locked_team_id = None

    def rollback_last_lock(self, previous_team_id: Optional[int]) -> None:
        """Restore last_locked_team_id if the server rejected or failed to acknowledge a lock claim."""
        self.last_locked_team_id = previous_team_id

    def update(
        self,
        target: Optional[TrackedTarget],
        frame_shape: Tuple[int, int],
        now_mono: float,
        server_time_fn: Callable[[], Dict[str, int]],
        target_team_id: Optional[int] = None,
    ) -> LockOnStatus:
        """Advance lock-on state machine for the current frame."""
        height, width = frame_shape[:2]
        valid = False
        bbox: Optional[Tuple[int, int, int, int]] = None

        if target is not None:
            bbox = target.as_xyxy()
            not_repeat = (target_team_id is None) or (target_team_id != self.last_locked_team_id)
            valid = not_repeat and is_valid_lock_frame(
                target.x1, target.y1, target.x2, target.y2, width, height, self.min_size_ratio
            )

        if valid and target is not None and bbox is not None:
            # Start new lock if idle or target team changed
            if self._start_mono is None or (
                target_team_id is not None
                and self._active_team_id is not None
                and target_team_id != self._active_team_id
            ):
                self._active_track_id = target.track_id
                self._active_team_id = target_team_id
                self._start_mono = now_mono
                self._last_valid_mono = now_mono
                self._miss_started_mono = None
                self._start_server_time = server_time_fn()
                self._cumulative_missing_s = 0.0
                self._last_bbox = bbox
            else:
                if self._miss_started_mono is not None and self._last_valid_mono is not None:
                    gap = max(0.0, now_mono - self._last_valid_mono)
                    self._cumulative_missing_s += gap
                    self._miss_started_mono = None
                    if gap > self.max_gap_s or self._cumulative_missing_s > self.max_gap_s:
                        self._active_track_id = target.track_id
                        self._active_team_id = target_team_id
                        self._start_mono = now_mono
                        self._last_valid_mono = now_mono
                        self._start_server_time = server_time_fn()
                        self._cumulative_missing_s = 0.0
                        self._last_bbox = bbox
                        return LockOnStatus(
                            active=True,
                            elapsed_s=0.0,
                            required_s=self.required_duration_s,
                            missing_gap_s=0.0,
                            valid_this_frame=True,
                            target_track_id=self._active_track_id,
                            target_team_id=self._active_team_id,
                            bbox_xyxy=bbox,
                        )
                self._active_track_id = target.track_id
                if target_team_id is not None:
                    self._active_team_id = target_team_id
                self._last_valid_mono = now_mono
                self._last_bbox = bbox

            elapsed = now_mono - float(self._start_mono)
            if elapsed >= self.required_duration_s and self._start_server_time is not None:
                evt = LockOnEvent(
                    start_time=dict(self._start_server_time),
                    end_time=server_time_fn(),
                    duration_s=elapsed,
                    target_team_id=self._active_team_id,
                    bbox_xyxy=bbox,
                )
                if self._active_team_id is not None:
                    self.last_locked_team_id = self._active_team_id
                self._clear_active()
                return LockOnStatus(
                    active=False,
                    elapsed_s=elapsed,
                    required_s=self.required_duration_s,
                    missing_gap_s=0.0,
                    valid_this_frame=True,
                    target_track_id=target.track_id,
                    target_team_id=evt.target_team_id,
                    bbox_xyxy=bbox,
                    completed_event=evt,
                )

            return LockOnStatus(
                active=True,
                elapsed_s=elapsed,
                required_s=self.required_duration_s,
                missing_gap_s=self._cumulative_missing_s,
                valid_this_frame=True,
                target_track_id=self._active_track_id,
                target_team_id=self._active_team_id,
                bbox_xyxy=bbox,
            )

        # Invalid or dropped frame handling within <=200ms tolerance
        if self._start_mono is not None and self._last_valid_mono is not None:
            if self._miss_started_mono is None:
                self._miss_started_mono = now_mono
            cur_gap = max(0.0, now_mono - self._last_valid_mono)
            if cur_gap > self.max_gap_s or (self._cumulative_missing_s + cur_gap) > self.max_gap_s:
                self._clear_active()
            else:
                return LockOnStatus(
                    active=True,
                    elapsed_s=now_mono - self._start_mono,
                    required_s=self.required_duration_s,
                    missing_gap_s=cur_gap,
                    valid_this_frame=False,
                    target_track_id=self._active_track_id,
                    target_team_id=self._active_team_id,
                    bbox_xyxy=bbox or self._last_bbox,
                )

        return LockOnStatus(
            active=False,
            elapsed_s=0.0,
            required_s=self.required_duration_s,
            missing_gap_s=0.0,
            valid_this_frame=False,
            target_track_id=target.track_id if target else None,
            target_team_id=target_team_id,
            bbox_xyxy=bbox,
        )

    @staticmethod
    def draw_lockon_box(frame_bgr: np.ndarray, bbox_xyxy: Tuple[int, int, int, int]) -> None:
        """Draw TEKNOFEST A_H lock-on box: strict #FF0000 red, <=3px hollow rectangle."""
        x1, y1, x2, y2 = bbox_xyxy
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 0, 255), thickness=2)
