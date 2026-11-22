"""Computer vision perception, BoT-SORT CMC tracking, IBVS lock-on, Kamikaze QR, and video recorder."""

from src.vision.detector import (
    BaseDetector,
    Detection,
    GazeboAirTargetDetector,
    HybridDetector,
    OpenVINOYOLODetector,
    TensorRTDetector,
)
from src.vision.ibvs import IBVSController
from src.vision.kamikaze import KamikazeMissionController, KamikazeResult, QrDetection, QrKamikazeReader
from src.vision.lockon_engine import LockOnEngine, LockOnEvent, LockOnStatus, av_rect, is_valid_lock_frame
from src.vision.tracker import BoTSORTTracker, KalmanBBoxTrack, SparseOpticalFlowCMC, TrackedTarget
from src.vision.video_recorder import EvaluationVideoRecorder

__all__ = [
    "BaseDetector",
    "BoTSORTTracker",
    "Detection",
    "EvaluationVideoRecorder",
    "GazeboAirTargetDetector",
    "HybridDetector",
    "IBVSController",
    "KalmanBBoxTrack",
    "KamikazeMissionController",
    "KamikazeResult",
    "LockOnEngine",
    "LockOnEvent",
    "LockOnStatus",
    "OpenVINOYOLODetector",
    "QrDetection",
    "QrKamikazeReader",
    "SparseOpticalFlowCMC",
    "TensorRTDetector",
    "TrackedTarget",
    "av_rect",
    "is_valid_lock_frame",
]
