"""Universal NVIDIA (CUDA/TensorRT), OpenVINO, ONNX Runtime, and Gazebo pure-pixel air target detectors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single 2D image-plane detection bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    label: str = "uav"

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.w * self.h

    def as_xyxy(self) -> Tuple[int, int, int, int]:
        return (int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2)))


def detect_hardware_accelerators() -> Dict[str, Any]:
    """Probe available GPU/NPU/CPU AI runtimes across NVIDIA CUDA/TRT, Intel OpenVINO, and ONNX Runtime."""
    has_nvidia_smi = shutil.which("nvidia-smi") is not None
    ort_providers: List[str] = []
    has_openvino = False
    has_cuda_torch = False
    has_tensorrt = False

    try:
        import onnxruntime as ort  # type: ignore

        ort_providers = list(ort.get_available_providers())
    except Exception:
        ort_providers = []

    try:
        import openvino as ov  # type: ignore  # noqa: F401

        has_openvino = True
    except Exception:
        has_openvino = False

    try:
        import torch  # type: ignore

        has_cuda_torch = bool(torch.cuda.is_available())
    except Exception:
        has_cuda_torch = False

    try:
        import tensorrt  # type: ignore  # noqa: F401

        has_tensorrt = True
    except Exception:
        has_tensorrt = "TensorrtExecutionProvider" in ort_providers

    nvidia_gpu = has_nvidia_smi or has_cuda_torch or ("CUDAExecutionProvider" in ort_providers)
    if nvidia_gpu and has_tensorrt:
        preferred = "nvidia_tensorrt"
    elif nvidia_gpu:
        preferred = "nvidia_cuda"
    elif has_openvino:
        preferred = "openvino_cpu"
    else:
        preferred = "cpu_pixel"

    return {
        "nvidia_gpu": nvidia_gpu,
        "nvidia_smi": has_nvidia_smi,
        "cuda_torch": has_cuda_torch,
        "tensorrt": has_tensorrt,
        "openvino": has_openvino,
        "onnx_providers": ort_providers,
        "preferred_backend": preferred,
    }


def nms_detections(detections: Sequence[Detection], iou_thresh: float = 0.45) -> List[Detection]:
    """Apply Non-Maximum Suppression across detections."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []
    for cand in ordered:
        suppressed = False
        for k in kept:
            ix1 = max(cand.x1, k.x1)
            iy1 = max(cand.y1, k.y1)
            ix2 = min(cand.x2, k.x2)
            iy2 = min(cand.y2, k.y2)
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            inter = iw * ih
            union = cand.area + k.area - inter + 1e-6
            if inter / union >= iou_thresh:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


def _letterbox_yolo(img: np.ndarray, input_size: int) -> Tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    scale = min(input_size / w, input_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    pad_x = (input_size - nw) // 2
    pad_y = (input_size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]
    return blob, scale, float(pad_x), float(pad_y)


def _decode_yolo_output(
    raw: np.ndarray,
    frame_shape: Tuple[int, int],
    scale: float,
    pad_x: float,
    pad_y: float,
    conf_thresh: float,
    iou_thresh: float,
) -> List[Detection]:
    arr = np.squeeze(raw, axis=0) if raw.ndim >= 3 else np.asarray(raw)
    if arr.ndim == 2 and arr.shape[0] < arr.shape[1] and arr.shape[0] <= 84:
        arr = arr.T  # convert (4+C, N) -> (N, 4+C)

    boxes: List[List[float]] = []
    scores: List[float] = []
    class_ids: List[int] = []
    h, w = frame_shape[:2]

    for row in arr:
        if row.shape[0] == 6:
            x1, y1, x2, y2, score, cid = row[:6]
            if score < conf_thresh:
                continue
            bx1 = (x1 - pad_x) / scale
            by1 = (y1 - pad_y) / scale
            bx2 = (x2 - pad_x) / scale
            by2 = (y2 - pad_y) / scale
            cls_id = int(cid)
        else:
            cls_scores = row[4:]
            cls_id = int(np.argmax(cls_scores))
            score = float(cls_scores[cls_id])
            if score < conf_thresh:
                continue
            cx, cy, bw, bh = row[:4]
            bx1 = (cx - 0.5 * bw - pad_x) / scale
            by1 = (cy - 0.5 * bh - pad_y) / scale
            bx2 = (cx + 0.5 * bw - pad_x) / scale
            by2 = (cy + 0.5 * bh - pad_y) / scale

        bx1 = max(0.0, min(float(w - 1), float(bx1)))
        by1 = max(0.0, min(float(h - 1), float(by1)))
        bx2 = max(0.0, min(float(w - 1), float(bx2)))
        by2 = max(0.0, min(float(h - 1), float(by2)))
        if bx2 - bx1 >= 4.0 and by2 - by1 >= 4.0:
            boxes.append([bx1, by1, bx2 - bx1, by2 - by1])
            scores.append(float(score))
            class_ids.append(cls_id)

    if not boxes:
        return []
    idxs = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, iou_thresh)
    out: List[Detection] = []
    for idx in np.array(idxs).flatten():
        x, y, bw, bh = boxes[int(idx)]
        out.append(
            Detection(
                x1=x,
                y1=y,
                x2=x + bw,
                y2=y + bh,
                confidence=scores[int(idx)],
                class_id=class_ids[int(idx)],
                label="uav",
            )
        )
    return sorted(out, key=lambda d: d.confidence, reverse=True)


class BaseDetector:
    """Common interface for onboard aerial target detectors."""

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        raise NotImplementedError


class OpenVINOYOLODetector(BaseDetector):
    """OpenVINO runtime detector for exported YOLOv8/YOLOv11 small-object (.xml/.onnx) models."""

    def __init__(
        self,
        model_path: str | Path,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
        device: str = "AUTO",
        input_size: int = 640,
    ) -> None:
        try:
            import openvino as ov  # type: ignore
        except ImportError as exc:
            raise RuntimeError("openvino package is required for OpenVINOYOLODetector") from exc

        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"OpenVINO model not found: {model_file}")

        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.input_size = input_size
        core = ov.Core()
        model = core.read_model(str(model_file))
        self._compiled = core.compile_model(model, device)
        self._output_layer = self._compiled.output(0)

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        blob, scale, pad_x, pad_y = _letterbox_yolo(frame_bgr, self.input_size)
        raw = self._compiled([blob])[self._output_layer]
        return _decode_yolo_output(raw, frame_bgr.shape[:2], scale, pad_x, pad_y, self.conf_thresh, self.iou_thresh)


class ONNXYOLODetector(BaseDetector):
    """Cross-platform ONNX Runtime detector auto-selecting TensorRT -> CUDA -> OpenVINO -> CPU."""

    def __init__(
        self,
        model_path: str | Path,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
        input_size: int = 640,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise RuntimeError("onnxruntime package is required for ONNXYOLODetector") from exc

        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_file}")

        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.input_size = input_size
        avail = set(ort.get_available_providers())
        wanted = list(
            providers
            or ["TensorrtExecutionProvider", "CUDAExecutionProvider", "OpenVINOExecutionProvider", "CPUExecutionProvider"]
        )
        active = [p for p in wanted if p in avail] or ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(model_file), providers=active)
        self.active_providers = self._session.get_providers()
        self._input_name = self._session.get_inputs()[0].name

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        blob, scale, pad_x, pad_y = _letterbox_yolo(frame_bgr, self.input_size)
        raw = self._session.run(None, {self._input_name: blob})[0]
        return _decode_yolo_output(raw, frame_bgr.shape[:2], scale, pad_x, pad_y, self.conf_thresh, self.iou_thresh)


class TensorRTDetector(BaseDetector):
    """NVIDIA CUDA / TensorRT detector supporting Ultralytics .engine/.pt and ONNX TensorrtExecutionProvider."""

    def __init__(
        self,
        engine_path: str | Path,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
        input_size: int = 640,
    ) -> None:
        self.engine_path = Path(engine_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.input_size = input_size
        self._backend_kind = ""
        self._model = None
        self._ort_fallback: Optional[ONNXYOLODetector] = None

        if not self.engine_path.exists():
            raise FileNotFoundError(f"TensorRT model not found: {self.engine_path}")

        if self.engine_path.suffix.lower() == ".onnx":
            self._ort_fallback = ONNXYOLODetector(
                self.engine_path,
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
                input_size=input_size,
                providers=["TensorrtExecutionProvider", "CUDAExecutionProvider"],
            )
            if not any(p in self._ort_fallback.active_providers for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider")):
                raise RuntimeError(f"No NVIDIA TensorRT/CUDA ONNX provider available for {self.engine_path}")
            self._backend_kind = "onnxruntime_cuda"
            return

        try:
            from ultralytics import YOLO  # type: ignore
            import torch  # type: ignore

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is not available")
            self._model = YOLO(str(self.engine_path))
            self._backend_kind = "ultralytics_trt"
        except Exception as exc:
            raise RuntimeError(
                f"TensorRTDetector requires NVIDIA CUDA/TensorRT runtime on NVIDIA/Jetson hardware ({self.engine_path}): {exc}"
            ) from exc

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        if self._ort_fallback is not None:
            return self._ort_fallback.detect(frame_bgr)
        assert self._model is not None
        preds = self._model.predict(
            source=frame_bgr,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            imgsz=self.input_size,
            verbose=False,
        )
        out: List[Detection] = []
        if preds and preds[0].boxes is not None:
            boxes = preds[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy()
            for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss, strict=True):
                out.append(
                    Detection(
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        confidence=float(sc),
                        class_id=int(cid),
                        label="uav",
                    )
                )
        return sorted(out, key=lambda d: d.confidence, reverse=True)


class GazeboAirTargetDetector(BaseDetector):
    """Pure pixel-space multi-scale HSV + optional sky-silhouette detector for fixed-wing UAVs."""

    def __init__(
        self,
        min_w: float = 6.0,
        min_h: float = 2.0,
        min_area: float = 10.0,
        enable_sky_silhouette: bool = False,
    ) -> None:
        self.min_w = min_w
        self.min_h = min_h
        self.min_area = min_area
        self.enable_sky_silhouette = enable_sky_silhouette
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def _contours_to_detections(
        self,
        mask: np.ndarray,
        sat: np.ndarray,
        frame_w: int,
        frame_h: int,
        label: str,
        base_conf: float,
    ) -> List[Detection]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = 0.45 * frame_w * frame_h
        dets: List[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < self.min_w or h < self.min_h:
                continue
            aspect = w / max(1.0, float(h))
            if aspect < 0.35 or aspect > 12.0:
                continue
            roi_sat = float(np.mean(sat[y : y + h, x : x + w])) / 255.0
            fill_ratio = float(area) / float(w * h)
            conf = max(0.25, min(0.99, base_conf + 0.35 * roi_sat + 0.15 * fill_ratio))
            dets.append(
                Detection(
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                    confidence=conf,
                    class_id=0,
                    label=label,
                )
            )
        return dets

    def _sky_silhouette_detections(self, frame_bgr: np.ndarray, hsv: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        sky_band_h = int(0.55 * h)
        gray = cv2.cvtColor(frame_bgr[:sky_band_h], cv2.COLOR_BGR2GRAY)
        val = hsv[:sky_band_h, :, 2]
        blur = cv2.GaussianBlur(gray, (15, 15), 0)
        contrast = cv2.subtract(blur, gray)
        sky_mask = ((contrast >= 26) & (val <= 155)).astype(np.uint8) * 255
        sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_CLOSE, self._close_kernel)
        sat_dummy = np.full_like(gray, 140)
        raw = self._contours_to_detections(sky_mask, sat_dummy, w, h, label="uav_sil", base_conf=0.35)
        return [
            d
            for d in raw
            if d.x1 > 3.0 and d.x2 < (w - 3.0) and d.y2 < (sky_band_h - 4.0) and d.w <= 0.30 * w and d.h <= 0.25 * h
        ]

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]

        # Crimson Zephyr mask (rival_zephyr_1, Hue ~ 0 / 180)
        red_lo = cv2.inRange(hsv, np.array([0, 85, 50], dtype=np.uint8), np.array([6, 255, 255], dtype=np.uint8))
        red_hi = cv2.inRange(hsv, np.array([168, 85, 50], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
        red_mask = cv2.bitwise_or(red_lo, red_hi)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, self._close_kernel)

        # Vivid orange Zephyr mask (rival_zephyr_4, Hue ~ 9-10)
        orange_mask = cv2.inRange(hsv, np.array([7, 100, 65], dtype=np.uint8), np.array([14, 255, 255], dtype=np.uint8))
        orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, self._close_kernel)

        # Vivid amber / gold / yellow Zephyr mask (rival_zephyr_2 & rival_zephyr_7, Hue ~ 20..28)
        amber_mask = cv2.inRange(hsv, np.array([15, 115, 80], dtype=np.uint8), np.array([32, 255, 255], dtype=np.uint8))
        amber_mask = cv2.morphologyEx(amber_mask, cv2.MORPH_CLOSE, self._close_kernel)

        # Vivid violet Zephyr mask (rival_zephyr_5, Hue ~ 138)
        violet_mask = cv2.inRange(hsv, np.array([128, 85, 60], dtype=np.uint8), np.array([139, 255, 255], dtype=np.uint8))
        violet_mask = cv2.morphologyEx(violet_mask, cv2.MORPH_CLOSE, self._close_kernel)

        # Vivid magenta / rose Zephyr mask (rival_zephyr_3 & rival_zephyr_6, Hue ~ 157..165)
        magenta_mask = cv2.inRange(hsv, np.array([140, 90, 60], dtype=np.uint8), np.array([167, 255, 255], dtype=np.uint8))
        magenta_mask = cv2.morphologyEx(magenta_mask, cv2.MORPH_CLOSE, self._close_kernel)

        dets = self._contours_to_detections(red_mask, sat, w, h, label="uav_crimson", base_conf=0.52)
        dets.extend(self._contours_to_detections(orange_mask, sat, w, h, label="uav_orange", base_conf=0.49))
        dets.extend(self._contours_to_detections(amber_mask, sat, w, h, label="uav_amber", base_conf=0.46))
        dets.extend(self._contours_to_detections(violet_mask, sat, w, h, label="uav_violet", base_conf=0.48))
        dets.extend(self._contours_to_detections(magenta_mask, sat, w, h, label="uav_magenta", base_conf=0.48))

        if not dets and self.enable_sky_silhouette:
            dets.extend(self._sky_silhouette_detections(frame_bgr, hsv))

        return nms_detections(dets, iou_thresh=0.45)


class HybridDetector(BaseDetector):
    """Auto-selects TensorRT (.engine), ONNX/CUDA/OpenVINO (.onnx), OpenVINO (.xml), or pixel detector."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        openvino_model_path: Optional[str | Path] = None,
        conf_thresh: float = 0.35,
    ) -> None:
        resolved = model_path if model_path is not None else openvino_model_path
        self._primary: BaseDetector
        self.hardware = detect_hardware_accelerators()

        if resolved is not None and Path(resolved).exists():
            p = Path(resolved)
            suffix = p.suffix.lower()
            if suffix == ".engine":
                self._primary = TensorRTDetector(p, conf_thresh=conf_thresh)
                self.backend_name = f"tensorrt:{self._primary._backend_kind}"
            elif suffix == ".onnx":
                self._primary = ONNXYOLODetector(p, conf_thresh=conf_thresh)
                prov = self._primary.active_providers[0] if self._primary.active_providers else "CPUExecutionProvider"
                self.backend_name = f"onnx:{prov}"
            else:
                self._primary = OpenVINOYOLODetector(p, conf_thresh=conf_thresh)
                self.backend_name = "openvino"
        else:
            self._primary = GazeboAirTargetDetector()
            self.backend_name = "gazebo_pixel"

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        return self._primary.detect(frame_bgr)
