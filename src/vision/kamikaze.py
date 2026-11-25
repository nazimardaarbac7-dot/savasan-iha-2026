"""Kamikaze QR reader (OpenCV WeChatQRCode CNN + perspective rectification) and >=100m dive controller."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.common.geo import Origin, enu_to_wgs84, wrap_heading_deg
from src.flight_core.dubins_avoidance import HssCircle
from src.flight_core.mavlink_client import PlaneState
from src.guidance.apn_guidance import GuidanceCommand, HssAndFenceSafetyFilter
from src.vision.lockon_engine import av_rect


@dataclass(frozen=True)
class QrDetection:
    """Decoded Kamikaze QR detection with quadrilateral corners and A_V membership."""

    text: str
    points_xy: np.ndarray
    bbox_xyxy: Tuple[int, int, int, int]
    in_av: bool


@dataclass(frozen=True)
class KamikazeResult:
    """Completed >=100m Kamikaze QR run ready for POST /api/kamikaze_bilgisi."""

    start_time: Dict[str, int]
    end_time: Dict[str, int]
    qr_text: str
    in_av_confirmed: bool
    dive_start_alt_agl_m: float
    min_alt_agl_m: float


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    arr = pts.reshape(4, 2).astype(np.float32)
    s = arr.sum(axis=1)
    diff = np.diff(arr, axis=1).reshape(-1)
    tl = arr[int(np.argmin(s))]
    br = arr[int(np.argmax(s))]
    tr = arr[int(np.argmin(diff))]
    bl = arr[int(np.argmax(diff))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _quad_to_detection(text: str, pts: np.ndarray, width: int, height: int) -> QrDetection:
    arr = pts.reshape(-1, 2).astype(np.float32)
    x1 = int(round(float(np.min(arr[:, 0]))))
    y1 = int(round(float(np.min(arr[:, 1]))))
    x2 = int(round(float(np.max(arr[:, 0]))))
    y2 = int(round(float(np.max(arr[:, 1]))))
    av_x1, av_y1, av_x2, av_y2 = av_rect(width, height)
    in_av = x1 >= av_x1 and y1 >= av_y1 and x2 <= av_x2 and y2 <= av_y2
    return QrDetection(
        text=text.strip(),
        points_xy=arr,
        bbox_xyxy=(x1, y1, x2, y2),
        in_av=in_av,
    )


class QrKamikazeReader:
    """Decodes flat/angled Kamikaze QR codes using WeChatQRCode CNN + perspective ROI rectification."""

    def __init__(self) -> None:
        self._wechat = None
        if hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
            try:
                self._wechat = cv2.wechat_qrcode_WeChatQRCode()
            except Exception:
                self._wechat = None
        self._qr_std = cv2.QRCodeDetector()
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def _decode_direct(self, img: np.ndarray) -> Tuple[Optional[str], Optional[np.ndarray]]:
        if self._wechat is not None:
            try:
                texts, points = self._wechat.detectAndDecode(img)
                for i, txt in enumerate(texts):
                    if txt and str(txt).strip():
                        pts = np.array(points[i], dtype=np.float32) if points and i < len(points) else None
                        return str(txt).strip(), pts
            except Exception:
                pass
        try:
            txt, pts, _ = self._qr_std.detectAndDecode(img)
            if txt and str(txt).strip():
                arr = np.array(pts[0], dtype=np.float32) if pts is not None and len(pts) > 0 else None
                return str(txt).strip(), arr
        except Exception:
            pass
        return None, None

    def _decode_variant_patches(self, patch_bgr: np.ndarray) -> Optional[str]:
        txt, _ = self._decode_direct(patch_bgr)
        if txt:
            return txt
        gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY) if patch_bgr.ndim == 3 else patch_bgr
        enh = self._clahe.apply(gray)
        txt, _ = self._decode_direct(cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR))
        if txt:
            return txt
        _, otsu = cv2.threshold(enh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        txt, _ = self._decode_direct(cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR))
        return txt

    def detect_and_decode(self, frame_bgr: np.ndarray) -> Optional[QrDetection]:
        """Try direct WeChatQRCode decode, then perspective-rectified bright-pad ROI pipeline."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]

        # 1. Direct full-frame WeChatQRCode / QRCodeDetector
        txt, pts = self._decode_direct(frame_bgr)
        if txt:
            if pts is None or pts.size < 8:
                pts = np.array([[w * 0.4, h * 0.4], [w * 0.6, h * 0.4], [w * 0.6, h * 0.6], [w * 0.4, h * 0.6]], dtype=np.float32)
            return _quad_to_detection(txt, pts, w, h)

        # 2. Bright white-pad candidate extraction + perspective warp + padded quiet zone
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 170], dtype=np.uint8), np.array([180, 65, 255], dtype=np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]

        dst_size = 240
        border = 24
        dst_pts = np.array(
            [
                [0.0, 0.0],
                [dst_size - 1.0, 0.0],
                [dst_size - 1.0, dst_size - 1.0],
                [0.0, dst_size - 1.0],
            ],
            dtype=np.float32,
        )

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 220.0 or area > 0.60 * w * h:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if len(approx) == 4:
                quad = _order_quad_points(approx)
            else:
                rect = cv2.minAreaRect(cnt)
                quad = _order_quad_points(cv2.boxPoints(rect))

            M = cv2.getPerspectiveTransform(quad, dst_pts)
            warped = cv2.warpPerspective(frame_bgr, M, (dst_size, dst_size), flags=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(
                warped, border, border, border, border, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            txt = self._decode_variant_patches(padded)
            if txt:
                return _quad_to_detection(txt, quad, w, h)

        # 3. Tight white-pad ROI upscale + unsharp mask fallback (excludes light-gray surround walls)
        strict_white = cv2.inRange(hsv, np.array([0, 0, 180], dtype=np.uint8), np.array([180, 42, 255], dtype=np.uint8))
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        strict_closed = cv2.morphologyEx(strict_white, cv2.MORPH_CLOSE, close_k)
        s_cnts, _ = cv2.findContours(strict_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        s_cnts = sorted(s_cnts, key=cv2.contourArea, reverse=True)[:2]
        for cnt in s_cnts:
            area = cv2.contourArea(cnt)
            if area < 180.0 or area > 0.35 * w * h:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            pad = max(6, int(0.18 * max(bw, bh)))
            x1, y1 = max(0, bx - pad), max(0, by - pad)
            x2, y2 = min(w, bx + bw + pad), min(h, by + bh + pad)
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            nw = max(200, crop.shape[1] * 3)
            nh = max(200, int(crop.shape[0] * 3.8))
            up = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
            up_pad = cv2.copyMakeBorder(up, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            blur = cv2.GaussianBlur(up_pad, (0, 0), 1.4)
            sharp = cv2.addWeighted(up_pad, 1.75, blur, -0.75, 0)
            txt = self._decode_variant_patches(sharp)
            if txt:
                quad = np.array([[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]], dtype=np.float32)
                return _quad_to_detection(txt, quad, w, h)

        return None


class KamikazeMissionController:
    """Manages >=100m AGL approach -> steep QR dive -> pull-up recovery -> /api/kamikaze_bilgisi."""

    def __init__(
        self,
        qr_enu_xy: Tuple[float, float],
        origin: Origin,
        ip_enu_xy: Tuple[float, float] = (180.0, 240.0),
        pre_ip_enu_xy: Tuple[float, float] = (180.0, 385.0),
        exit_enu_xy: Tuple[float, float] = (-40.0, -240.0),
        min_dive_start_alt_m: float = 106.0,
        approach_alt_m: float = 114.0,
        dive_target_alt_m: float = 0.0,
        pullup_alt_m: float = 18.0,
    ) -> None:
        self.qr_enu_xy = qr_enu_xy
        self.origin = origin
        self.ip_enu_xy = ip_enu_xy
        self.pre_ip_enu_xy = pre_ip_enu_xy
        self.exit_enu_xy = exit_enu_xy
        self.min_dive_start_alt_m = min_dive_start_alt_m
        self.approach_alt_m = approach_alt_m
        self.dive_target_alt_m = dive_target_alt_m
        self.pullup_alt_m = pullup_alt_m

        self.phase: str = "IDLE"
        self.dive_start_time: Optional[Dict[str, int]] = None
        self.dive_start_alt_agl: float = 0.0
        self.dive_end_time: Optional[Dict[str, int]] = None
        self.decoded_text: Optional[str] = None
        self.in_av_confirmed: bool = False
        self.min_alt_during_dive: float = float("inf")
        self._prev_qr_dist: Optional[float] = None
        self._reached_pre_ip: bool = False
        self._result_emitted: bool = False
        self.passes_attempted: int = 0

    def start(self) -> None:
        self.phase = "CLIMB_TO_IP"
        self.dive_start_time = None
        self.dive_end_time = None
        self.decoded_text = None
        self.in_av_confirmed = False
        self.min_alt_during_dive = float("inf")
        self._prev_qr_dist = None
        self._reached_pre_ip = False
        self._result_emitted = False
        self.passes_attempted = 0

    def _raw_guided_cmd(
        self,
        own_enu: Tuple[float, float, float],
        target_xy: Tuple[float, float],
        target_alt_agl: float,
        airspeed_mps: float,
        pitch_rad: float,
        throttle: float,
        reason: str,
    ) -> GuidanceCommand:
        ox, oy, _ = own_enu
        hdg = wrap_heading_deg(math.degrees(math.atan2(target_xy[0] - ox, target_xy[1] - oy)))
        hr = math.radians(hdg)
        cx = ox + 220.0 * math.sin(hr)
        cy = oy + 220.0 * math.cos(hr)
        clat, clon, _ = enu_to_wgs84(cx, cy, target_alt_agl, self.origin)
        return GuidanceCommand(
            mode="GUIDED",
            desired_heading_deg=hdg,
            desired_alt_agl=target_alt_agl,
            desired_airspeed_mps=airspeed_mps,
            carrot_lat=clat,
            carrot_lon=clon,
            carrot_alt_agl=target_alt_agl,
            roll_rad=0.0,
            pitch_rad=pitch_rad,
            throttle=throttle,
            lateral_accel_mps2=0.0,
            safety_filtered=False,
            reason=reason,
        )

    def _direct_corridor_safe(
        self,
        own_enu: Tuple[float, float, float],
        hss_circles: Sequence[HssCircle],
        safety_filter: HssAndFenceSafetyFilter,
    ) -> bool:
        """Check whether flying directly from own_enu through qr_enu_xy + 190m pull-up exit clears HSS & fence."""
        ox, oy, _ = own_enu
        qx, qy = self.qr_enu_xy
        dx, dy = qx - ox, qy - oy
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return False
        ux, uy = dx / dist, dy / dist
        # Check exit point 190m beyond QR along approach ray
        ex = qx + 190.0 * ux
        ey = qy + 190.0 * uy
        if not safety_filter.is_horizontally_inside_safe_fence(ex, ey, margin_m=85.0):
            return False
        # Verify neither inbound segment (own -> QR) nor pull-up exit (QR -> exit) hits any HSS buffer
        from src.common.geo import segment_intersects_circle_2d

        for h in hss_circles:
            r_buf = h.radius_m + max(25.0, safety_filter.hss_margin_m * 0.75)
            if segment_intersects_circle_2d(ox, oy, ex, ey, h.cx, h.cy, r_buf):
                return False
        return True

    def step(
        self,
        own_state: PlaneState,
        own_enu: Tuple[float, float, float],
        hss_circles: Sequence[HssCircle],
        safety_filter: HssAndFenceSafetyFilter,
        qr_det: Optional[QrDetection],
        server_time_fn: Callable[[], Dict[str, int]],
    ) -> Tuple[str, GuidanceCommand, Optional[KamikazeResult]]:
        """Execute one step of the Kamikaze state machine."""
        ox, oy, oz = own_enu
        if self.phase == "IDLE":
            self.start()

        if self.phase == "CLIMB_TO_IP":
            dist_pre = math.hypot(self.pre_ip_enu_xy[0] - ox, self.pre_ip_enu_xy[1] - oy)
            dist_qr = math.hypot(self.qr_enu_xy[0] - ox, self.qr_enu_xy[1] - oy)
            hdg_qr = wrap_heading_deg(math.degrees(math.atan2(self.qr_enu_xy[0] - ox, self.qr_enu_xy[1] - oy)))
            hdg_err_qr = abs((own_state.heading_deg - hdg_qr + 180.0) % 360.0 - 180.0)
            # Steep >=48 deg dive gate so aircraft LOS (~52 deg at 20m AGL) clears the 3m 45-deg blocker walls (>44.2 deg)
            dive_gate_dist = (oz - 12.0) * 1.12 + 14.0

            # Enter inbound alignment ONLY once near pre-IP with sufficient climb altitude,
            # and reset back to pre-IP if the aircraft overshoots/passes IP without diving (prevents endless circling!).
            if not self._reached_pre_ip:
                if dist_pre <= 80.0 and oz >= (self.min_dive_start_alt_m - 6.0):
                    self._reached_pre_ip = True
            else:
                overshot_south = (oy < self.qr_enu_xy[1] + 85.0) or (dist_qr < 92.0)
                too_low_near_qr = (dist_qr < 185.0) and (oz < self.min_dive_start_alt_m - 10.0)
                if overshot_south or too_low_near_qr:
                    self._reached_pre_ip = False

            corridor_ok = (
                (not self._reached_pre_ip)
                and oz >= (self.min_dive_start_alt_m - 2.0)
                and self._direct_corridor_safe(own_enu, hss_circles, safety_filter)
            )
            # Stay aimed straight at QR continuously from far range all the way into the dive gate (no dead-zone yank to pre_ip!)
            direct_safe = corridor_ok and dist_pre > 95.0 and (
                dist_qr >= (dive_gate_dist + 40.0)
                or (dist_qr >= 82.0 and hdg_err_qr <= 42.0)
            )
            aligned_direct = (
                corridor_ok
                and 78.0 <= dist_qr <= dive_gate_dist
                and oz >= self.min_dive_start_alt_m
                and hdg_err_qr <= 22.0
            )

            if (
                78.0 <= dist_qr <= dive_gate_dist
                and oz >= self.min_dive_start_alt_m
                and hdg_err_qr <= 22.0
                and (self._reached_pre_ip or aligned_direct)
            ):
                self.phase = "DIVE"
                self.dive_start_time = server_time_fn()
                self.dive_start_alt_agl = oz
                self.dive_end_time = None
                self.decoded_text = None
                self.in_av_confirmed = False
                self.min_alt_during_dive = oz
                self._prev_qr_dist = dist_qr
                self.passes_attempted += 1
            else:
                # Aim straight at qr_enu_xy when on inbound leg (either after pre-IP or on a clear direct corridor
                # at dive altitude) instead of wasting a 100s north detour past the symmetric 4-wall QR pit.
                aim_qr = self._reached_pre_ip or direct_safe
                nav_xy = self.qr_enu_xy if aim_qr else self.pre_ip_enu_xy
                nav_dist = dist_qr if aim_qr else dist_pre
                hdg_nav = wrap_heading_deg(math.degrees(math.atan2(nav_xy[0] - ox, nav_xy[1] - oy)))
                stage = "inbound_qr" if self._reached_pre_ip else ("direct_qr" if direct_safe else "pre_ip")
                cmd = safety_filter.apply(
                    own_enu=own_enu,
                    own_heading_deg=own_state.heading_deg,
                    desired_heading_deg=hdg_nav,
                    desired_alt_agl=self.approach_alt_m,
                    desired_airspeed_mps=21.5 if not self._reached_pre_ip else 19.5,
                    hss_circles=hss_circles,
                    reason=f"kamikaze_climb_{stage}(d={nav_dist:.0f}m,alt={oz:.0f}m)",
                )
                return self.phase, cmd, None

        if self.phase == "DIVE":
            self.min_alt_during_dive = min(self.min_alt_during_dive, oz)
            dist_qr = math.hypot(self.qr_enu_xy[0] - ox, self.qr_enu_xy[1] - oy)

            if qr_det is not None and qr_det.text:
                if self.decoded_text is None or (qr_det.in_av and not self.in_av_confirmed):
                    self.decoded_text = qr_det.text
                    self.in_av_confirmed = self.in_av_confirmed or qr_det.in_av
                    self.dive_end_time = server_time_fn()
                if self.in_av_confirmed or dist_qr <= 40.0 or oz <= self.pullup_alt_m + 6.0:
                    self.phase = "PULL_UP"

            past_qr = (
                self._prev_qr_dist is not None
                and self._prev_qr_dist < 30.0
                and dist_qr > self._prev_qr_dist + 4.0
            )
            self._prev_qr_dist = dist_qr

            if self.phase == "PULL_UP" or oz <= self.pullup_alt_m or past_qr:
                self.phase = "PULL_UP"
            else:
                # Note: DIVE intentionally descends below normal fence min_alt+18 floor down to dive_target_alt_m
                # while keeping QR waypoint well inside polygon and outside HSS zones.
                cmd = self._raw_guided_cmd(
                    own_enu=own_enu,
                    target_xy=self.qr_enu_xy,
                    target_alt_agl=self.dive_target_alt_m,
                    airspeed_mps=17.5,
                    pitch_rad=math.radians(-46.0),
                    throttle=0.30,
                    reason=f"kamikaze_dive(d={dist_qr:.0f}m,alt={oz:.0f}m)",
                )
                return self.phase, cmd, None

        if self.phase == "PULL_UP":
            self.min_alt_during_dive = min(self.min_alt_during_dive, oz)
            if self.decoded_text is None and qr_det is not None and qr_det.text:
                self.decoded_text = qr_det.text
                self.in_av_confirmed = self.in_av_confirmed or qr_det.in_av
                self.dive_end_time = server_time_fn()

            emitted_res: Optional[KamikazeResult] = None
            if self.decoded_text and self.dive_start_time is not None and not self._result_emitted:
                self._result_emitted = True
                emitted_res = KamikazeResult(
                    start_time=dict(self.dive_start_time),
                    end_time=dict(self.dive_end_time or server_time_fn()),
                    qr_text=self.decoded_text,
                    in_av_confirmed=self.in_av_confirmed,
                    dive_start_alt_agl_m=self.dive_start_alt_agl,
                    min_alt_agl_m=self.min_alt_during_dive,
                )

            hdg_exit = wrap_heading_deg(math.degrees(math.atan2(self.exit_enu_xy[0] - ox, self.exit_enu_xy[1] - oy)))
            if oz >= 55.0:
                if self.decoded_text and self.dive_start_time is not None:
                    self.phase = "COMPLETED"
                    cmd = safety_filter.apply(
                        own_enu=own_enu,
                        own_heading_deg=own_state.heading_deg,
                        desired_heading_deg=hdg_exit,
                        desired_alt_agl=95.0,
                        desired_airspeed_mps=20.0,
                        hss_circles=hss_circles,
                        reason="kamikaze_completed",
                    )
                    return self.phase, cmd, emitted_res
                # Missed decode on pass; climb back to pre-IP for aligned dive
                self._reached_pre_ip = False
                self.phase = "CLIMB_TO_IP"

            pull_hdg = own_state.heading_deg if oz < 30.0 else hdg_exit
            cmd = safety_filter.apply(
                own_enu=own_enu,
                own_heading_deg=own_state.heading_deg,
                desired_heading_deg=pull_hdg,
                desired_alt_agl=98.0,
                desired_airspeed_mps=23.5,
                hss_circles=hss_circles,
                pitch_rad=math.radians(22.0),
                throttle=1.0,
                reason=f"kamikaze_pullup(alt={oz:.0f}m)",
            )
            return self.phase, cmd, emitted_res

        # COMPLETED state safe loiter hold
        hdg_exit = wrap_heading_deg(math.degrees(math.atan2(self.exit_enu_xy[0] - ox, self.exit_enu_xy[1] - oy)))
        cmd = safety_filter.apply(
            own_enu=own_enu,
            own_heading_deg=own_state.heading_deg,
            desired_heading_deg=hdg_exit,
            desired_alt_agl=95.0,
            desired_airspeed_mps=19.0,
            hss_circles=hss_circles,
            reason="kamikaze_completed",
        )
        return self.phase, cmd, None
