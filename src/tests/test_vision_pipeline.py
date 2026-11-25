"""Unit tests for Phase 4 vision pipeline: detector, BoT-SORT CMC, IBVS, Lock-On, Kamikaze QR, and MP4 recorder."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.common.geo import Origin
from src.flight_core.mavlink_client import PlaneState
from src.guidance.apn_guidance import HssAndFenceSafetyFilter
from src.vision.detector import GazeboAirTargetDetector, HybridDetector
from src.vision.ibvs import IBVSController
from src.vision.kamikaze import KamikazeMissionController, QrKamikazeReader
from src.vision.lockon_engine import LockOnEngine, av_rect, is_valid_lock_frame
from src.vision.tracker import BoTSORTTracker, TrackedTarget
from src.vision.video_recorder import EvaluationVideoRecorder


ARENA_ORIGIN = Origin(lat=37.9776, lon=41.8417, alt=610.0)
ARENA_POLYGON = [(-600.0, -600.0), (600.0, -600.0), (600.0, 600.0), (-600.0, 600.0)]


def _make_sky_ground_frame(width: int = 640, height: int = 480) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[: height // 2, :] = (215, 165, 110)  # blue-ish sky BGR
    img[height // 2 :, :] = (40, 100, 65)  # olive-green ground BGR
    return img


def test_gazebo_detector_and_hybrid_interface() -> None:
    frame = _make_sky_ground_frame()
    # Paint crimson red target wing (BGR: R=230, G=25, B=25) at (280, 180, 326, 198)
    cv2.rectangle(frame, (280, 180), (326, 198), (25, 25, 230), thickness=-1)
    # Paint amber rival wing (BGR: B=15, G=165, R=245) at (420, 120, 444, 132)
    cv2.rectangle(frame, (420, 120), (444, 132), (15, 165, 245), thickness=-1)

    det = HybridDetector()
    assert det.backend_name == "gazebo_pixel"
    dets = det.detect(frame)
    assert len(dets) >= 2
    labels = {d.label for d in dets}
    assert "uav_crimson" in labels
    assert "uav_amber" in labels
    # Verify crimson box centers right around synthetic target
    crimson = next(d for d in dets if d.label == "uav_crimson")
    assert 295.0 <= crimson.cx <= 312.0
    assert 184.0 <= crimson.cy <= 194.0

    # Also test standalone GazeboAirTargetDetector NMS & blank frame guard
    assert GazeboAirTargetDetector().detect(np.empty((0, 0, 3), dtype=np.uint8)) == []


def test_botsort_cmc_tracker_preserves_id_under_camera_roll_and_shift() -> None:
    rng = np.random.default_rng(42)
    base = _make_sky_ground_frame(760, 600)
    # Rich textured features so LK sparse optical flow estimates camera motion accurately
    for _ in range(180):
        px = int(rng.integers(20, 740))
        py = int(rng.integers(20, 580))
        cv2.circle(base, (px, py), 4, (245, 245, 245) if py < 300 else (30, 75, 45), -1)

    tracker = BoTSORTTracker(min_hits=2)
    det_engine = GazeboAirTargetDetector()
    seen_ids = []

    for step in range(8):
        dx = step * 10
        dy = step * 4
        # World target slowly drifts +3px right in base canvas while camera pans across
        tx = 320 + step * 3
        ty = 220 + step * 1
        canvas = base.copy()
        cv2.rectangle(canvas, (tx, ty), (tx + 44, ty + 18), (22, 22, 232), thickness=-1)
        view = canvas[dy : dy + 480, dx : dx + 640]
        dets = det_engine.detect(view)
        assert len(dets) >= 1
        tracks = tracker.update(view, dets)
        if step >= 1:
            assert len(tracks) >= 1
            seen_ids.append(tracks[0].track_id)

    assert len(seen_ids) >= 6
    assert len(set(seen_ids)) == 1, f"BoT-SORT split track ID under camera motion: {seen_ids}"


def test_lockon_engine_rules_4s_200ms_gap_av_and_5pct_size() -> None:
    engine = LockOnEngine(required_duration_s=4.0, max_gap_s=0.200, min_size_ratio=0.05)
    t_counter = [0]

    def srv_time():
        t_counter[0] += 100
        return {"gun": 22, "saat": 12, "dakika": 0, "saniye": t_counter[0] // 1000, "milisaniye": t_counter[0] % 1000}

    def trk(x1: float, y1: float, x2: float, y2: float) -> TrackedTarget:
        return TrackedTarget(1, x1, y1, x2, y2, 0.9, 5, 5, 0, 0.0, 0.0, "uav")

    # Outside A_V (x1=80 < 160) -> invalid
    assert not is_valid_lock_frame(80, 200, 140, 230, 640, 480)
    st0 = engine.update(trk(80, 200, 140, 230), (480, 640), 1.0, srv_time, target_team_id=2)
    assert st0.active is False

    # Inside A_V but too small (<5% of 640 = 32px AND <5% of 480 = 24px) -> invalid
    assert not is_valid_lock_frame(300, 220, 326, 236, 640, 480)
    st1 = engine.update(trk(300, 220, 326, 236), (480, 640), 1.1, srv_time, target_team_id=2)
    assert st1.active is False

    # Valid lock at 10 FPS (0.10s steps) + one 0.12s miss inside <=200ms limit -> must succeed
    valid_trk = trk(290, 210, 336, 236)  # w=46 (>32px=5%), well inside A_V [160..480, 48..432]
    evt = None
    now = 10.0
    for i in range(44):
        if i == 15:
            # Brief 0.12s gap (missed detection at t=11.50, recovered at 11.62)
            st_miss = engine.update(None, (480, 640), now, srv_time, target_team_id=2)
            assert st_miss.active is True
            now += 0.10
            continue
        st = engine.update(valid_trk, (480, 640), now, srv_time, target_team_id=2)
        if st.completed_event is not None:
            evt = st.completed_event
            break
        now += 0.10

    assert evt is not None
    assert evt.duration_s >= 4.0
    assert evt.target_team_id == 2
    assert engine.last_locked_team_id == 2

    # Same target team cannot be locked consecutively
    st_rep = engine.update(valid_trk, (480, 640), 20.0, srv_time, target_team_id=2)
    assert st_rep.valid_this_frame is False

    # Different target team starts lock, then gap > 200ms resets timer
    engine.update(valid_trk, (480, 640), 21.0, srv_time, target_team_id=3)
    st_rst = engine.update(None, (480, 640), 21.30, srv_time, target_team_id=3)
    assert st_rst.active is False

    # Rollback restores previous blacklist if server rejected/dropped lock claim
    engine.rollback_last_lock(None)
    assert engine.last_locked_team_id is None

    # Check draw_lockon_box writes strict #FF0000 (BGR 0,0,255)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    LockOnEngine.draw_lockon_box(img, (290, 210, 336, 236))
    assert np.array_equal(img[210, 310], np.array([0, 0, 255], dtype=np.uint8))


def test_ibvs_servoing_directions_and_size_control() -> None:
    ibvs = IBVSController()
    safety = HssAndFenceSafetyFilter(origin=ARENA_ORIGIN, polygon_xy=ARENA_POLYGON)
    own_state = PlaneState(heading_deg=90.0, airspeed=16.0, groundspeed=16.0, alt_agl=90.0)
    own_enu = (0.0, 0.0, 90.0)

    # Target right of center (cx=450), below center (cy=320), small (<6.2%) -> turn right, descend, speed up
    small_right = TrackedTarget(1, 435, 312, 465, 328, 0.9, 4, 4, 0, 0.0, 0.0, "uav")
    cmd1 = ibvs.compute_command(small_right, (480, 640), own_state, own_enu, [], safety, rival_speed_mps=12.0, dt_s=0.1)
    assert 90.0 < cmd1.desired_heading_deg < 130.0
    assert cmd1.desired_alt_agl < 90.0
    assert cmd1.desired_airspeed_mps >= 16.0

    # Target huge (>12% width = 92px) -> slow down below rival speed to avoid overshoot
    huge_center = TrackedTarget(1, 274, 215, 366, 265, 0.95, 10, 10, 0, 0.0, 0.0, "uav")
    cmd2 = ibvs.compute_command(huge_center, (480, 640), own_state, own_enu, [], safety, rival_speed_mps=13.5, dt_s=0.1)
    assert cmd2.desired_airspeed_mps < 13.5

    # Switching to a new track_id must reset derivative memory (no kick from previous track's ex)
    ibvs.reset()
    left_t1 = TrackedTarget(10, 40, 220, 80, 250, 0.9, 5, 5, 0, 0.0, 0.0, "uav")
    ibvs.compute_command(left_t1, (480, 640), own_state, own_enu, [], safety, dt_s=0.05)
    center_t2 = TrackedTarget(11, 300, 220, 340, 250, 0.9, 5, 5, 0, 0.0, 0.0, "uav")
    cmd_switch = ibvs.compute_command(center_t2, (480, 640), own_state, own_enu, [], safety, dt_s=0.05)
    assert abs((cmd_switch.desired_heading_deg - 90.0 + 180.0) % 360.0 - 180.0) < 2.0


def test_kamikaze_qr_reader_angled_perspective_and_state_machine() -> None:
    qr_tex = Path(__file__).resolve().parents[2] / "sim" / "models" / "qr_kamikaze_target" / "materials" / "textures" / "qr_code.png"
    assert qr_tex.exists(), f"Missing QR texture at {qr_tex}"
    qr_img = cv2.imread(str(qr_tex))
    assert qr_img is not None

    # Paste onto 640x480 green terrain under ~42 deg oblique perspective slant + downscale inside A_V
    bg = np.full((480, 640, 3), (45, 95, 55), dtype=np.uint8)
    src = np.array([[0, 0], [qr_img.shape[1] - 1, 0], [qr_img.shape[1] - 1, qr_img.shape[0] - 1], [0, qr_img.shape[0] - 1]], dtype=np.float32)
    dst = np.array([[275, 220], [365, 220], [385, 285], [255, 285]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(qr_img, H, (640, 480))
    mask = cv2.warpPerspective(np.full(qr_img.shape[:2], 255, dtype=np.uint8), H, (640, 480)) > 0
    bg[mask] = warped[mask]

    reader = QrKamikazeReader()
    qr_det = reader.detect_and_decode(bg)
    assert qr_det is not None
    assert qr_det.text == "TEKNOFEST2026_SIHA_KAMIKAZE_01"
    assert qr_det.in_av is True

    # Verify Kamikaze state machine: CLIMB_TO_IP -> DIVE >=100m -> PULL_UP -> COMPLETED
    safety = HssAndFenceSafetyFilter(origin=ARENA_ORIGIN, polygon_xy=ARENA_POLYGON)
    ctrl = KamikazeMissionController(qr_enu_xy=(180.0, 120.0), origin=ARENA_ORIGIN)
    t = [0]

    def srv_fn():
        t[0] += 250
        return {"gun": 22, "saat": 12, "dakika": 1, "saniye": t[0] // 1000, "milisaniye": t[0] % 1000}

    # Step 1: approaching IP below 106m -> CLIMB_TO_IP
    st_climb = PlaneState(heading_deg=0.0, airspeed=20.0, alt_agl=85.0)
    ph, _, res = ctrl.step(st_climb, (180.0, 290.0, 85.0), [], safety, None, srv_fn)
    assert ph == "CLIMB_TO_IP" and res is None

    # Step 2: at steep dive gate (~124m range, 112m AGL >= 106m) aligned South -> transitions into DIVE immediately
    st_ip = PlaneState(heading_deg=180.0, airspeed=20.0, alt_agl=112.0)
    ph, cmd_dive, res = ctrl.step(st_ip, (180.0, 244.0, 112.0), [], safety, None, srv_fn)
    assert ph == "DIVE" and cmd_dive.desired_alt_agl <= 20.0 and res is None

    # Step 3: during dive at 42m AGL, decode QR inside A_V -> immediate result & PULL_UP
    st_dive = PlaneState(heading_deg=180.0, airspeed=22.0, alt_agl=42.0)
    ph, cmd_pull, res_pull = ctrl.step(st_dive, (180.0, 165.0, 42.0), [], safety, qr_det, srv_fn)
    assert ph == "PULL_UP" and cmd_pull.desired_alt_agl >= 85.0
    assert res_pull is not None
    assert res_pull.qr_text == "TEKNOFEST2026_SIHA_KAMIKAZE_01"
    assert res_pull.dive_start_alt_agl_m >= 100.0
    assert res_pull.in_av_confirmed is True

    # Step 4: pull-up climbs back above 55m -> COMPLETED (no duplicate result)
    st_up = PlaneState(heading_deg=135.0, airspeed=20.0, alt_agl=62.0)
    ph, _, res_done = ctrl.step(st_up, (210.0, 95.0, 62.0), [], safety, None, srv_fn)
    assert ph == "COMPLETED"
    assert res_done is None

    # Step 5: Anti-circling recovery — arriving at pre-IP too low (<100m) must NOT lock _reached_pre_ip,
    # and overshooting south of IP without diving must reset _reached_pre_ip back to pre_ip!
    ctrl2 = KamikazeMissionController(qr_enu_xy=(180.0, 120.0), origin=ARENA_ORIGIN)
    ctrl2.step(PlaneState(heading_deg=180.0, alt_agl=86.0), (180.0, 400.0, 86.0), [], safety, None, srv_fn)
    assert ctrl2._reached_pre_ip is False
    ctrl2.step(PlaneState(heading_deg=180.0, alt_agl=108.0), (180.0, 400.0, 108.0), [], safety, None, srv_fn)
    assert ctrl2._reached_pre_ip is True
    # Overshoot south to y=195 without diving (wrong heading 90 deg) -> resets to pre_ip instead of orbiting IP
    ph_ov, _, _ = ctrl2.step(PlaneState(heading_deg=90.0, alt_agl=108.0), (180.0, 195.0, 108.0), [], safety, None, srv_fn)
    assert ph_ov == "CLIMB_TO_IP" and ctrl2._reached_pre_ip is False

    # Step 6: Steep >=48 deg dive gate must NOT start too early at shallow 168m range (which clips 45 deg walls),
    # direct-entry must stay continuously aimed at QR through 155m (no dead-zone yank to pre_ip),
    # and refuse direct dive when an HSS blocks the exit ray.
    ctrl3 = KamikazeMissionController(qr_enu_xy=(180.0, 120.0), origin=ARENA_ORIGIN)
    ph_shallow, _, _ = ctrl3.step(PlaneState(heading_deg=180.0, alt_agl=113.0), (180.0, 288.0, 113.0), [], safety, None, srv_fn)
    assert ph_shallow == "CLIMB_TO_IP"
    # Approaching from SW (aligned within ~10 deg) at 155m -> must stay aimed straight at QR (direct_qr), NOT pre_ip!
    ph_mid, cmd_mid, _ = ctrl3.step(PlaneState(heading_deg=45.0, alt_agl=113.0), (70.0, 10.0, 113.0), [], safety, None, srv_fn)
    assert ph_mid == "CLIMB_TO_IP" and "direct_qr" in cmd_mid.reason
    from src.flight_core.dubins_avoidance import HssCircle
    blocking_exit_hss = [HssCircle(zone_id=99, cx=180.0, cy=20.0, radius_m=55.0)]
    ph_blk, _, _ = ctrl3.step(PlaneState(heading_deg=180.0, alt_agl=113.0), (180.0, 240.0, 113.0), blocking_exit_hss, safety, None, srv_fn)
    assert ph_blk == "CLIMB_TO_IP"


def test_video_recorder_mp4_compliance(tmp_path: Path) -> None:
    mp4_path = tmp_path / "phase4_test_eval.mp4"
    rec = EvaluationVideoRecorder(mp4_path, width=640, height=480, fps=20.0)
    frame = _make_sky_ground_frame()
    st = PlaneState(alt_agl=88.5, airspeed=18.2, heading_deg=120.0, mode="GUIDED")

    from src.vision.lockon_engine import LockOnStatus

    lock_st = LockOnStatus(
        active=True,
        elapsed_s=2.5,
        required_s=4.15,
        missing_gap_s=0.0,
        valid_this_frame=True,
        target_track_id=1,
        target_team_id=2,
        bbox_xyxy=(290, 210, 340, 240),
    )

    for i in range(30):
        rec.write_frame(
            frame_bgr=frame,
            server_time_dict={"gun": 22, "saat": 12, "dakika": 5, "saniye": 10 + i // 20, "milisaniye": (i % 20) * 50},
            own_state=st,
            bt_branch="VisualLockOnIBVS",
            lock_status=lock_st,
        )
    rec.close()

    assert mp4_path.exists() and mp4_path.stat().st_size > 5000
    cap = cv2.VideoCapture(str(mp4_path))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 480
    assert cap.get(cv2.CAP_PROP_FPS) >= 15.0
    ok, f0 = cap.read()
    count = 1 if ok else 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == 30
    assert f0 is not None and f0.shape == (480, 640, 3)
    # Top-right area & A_V/A_H overlays exist cleanly with non-zero variance
    av_x1, av_y1, _, _ = av_rect(640, 480)
    assert f0[av_y1, av_x1].sum() > 0
    assert int(f0[210, 315, 2]) > 180 and int(f0[210, 315, 0]) < 80  # red #FF0000 A_H box


def test_magenta_detection_and_hardware_accelerator_probe(tmp_path: Path) -> None:
    from src.vision.detector import detect_hardware_accelerators

    frame = _make_sky_ground_frame()
    # Vivid magenta livery (rival_zephyr_3 -> BGR around 195, 30, 230)
    cv2.rectangle(frame, (180, 140), (222, 156), (195, 30, 230), thickness=-1)
    # Vivid orange livery (rival_zephyr_4 -> RGB 0.96,0.36,0.08 -> BGR 20, 92, 245) must NOT be misclassified as crimson!
    cv2.rectangle(frame, (360, 140), (402, 156), (20, 92, 245), thickness=-1)
    # Vivid violet livery (rival_zephyr_5 -> RGB 0.62,0.14,0.94 -> BGR 240, 36, 158)
    cv2.rectangle(frame, (480, 140), (522, 156), (240, 36, 158), thickness=-1)
    dets = GazeboAirTargetDetector().detect(frame)
    labels = {d.label for d in dets}
    assert "uav_magenta" in labels
    assert "uav_orange" in labels
    assert "uav_violet" in labels
    assert "uav_crimson" not in labels

    hw = detect_hardware_accelerators()
    assert "nvidia_gpu" in hw and "openvino" in hw and "preferred_backend" in hw
    # Missing model falls back cleanly to gazebo_pixel regardless of OS/GPU
    hd = HybridDetector(model_path=tmp_path / "missing_model.onnx")
    assert hd.backend_name == "gazebo_pixel"


def test_3d_to_2d_projection_gate_verifies_real_and_rejects_false_positives() -> None:
    import math
    from src.guidance.target_selector import RivalTrack
    from src.vision.projection_gate import TelemetryVisualFusionGate, project_rival_to_camera

    gate = TelemetryVisualFusionGate(hfov_rad=0.88, max_acquire_angle_deg=16.0, max_hold_angle_deg=19.0, max_mismatch_s=0.75)
    own_enu = (0.0, 0.0, 90.0)
    own_level = PlaneState(heading_deg=0.0, pitch_rad=0.0, roll_rad=0.0, alt_agl=90.0)

    # Rival #3 straight ahead 120m North, 10m East, 10m higher
    r3 = RivalTrack(3, 37.978, 41.842, 100.0, 10.0, 120.0, 0.0, 14.0, 0.0, 14.0, 0.0, 0.0, 10.0)
    proj = project_rival_to_camera(r3, own_enu, own_level, (480, 640), hfov_rad=0.88)
    assert proj is not None
    assert proj.u_px > 320.0 and proj.v_px < 240.0  # right of center, above horizon

    # 1. Visual box right on projected rival -> VERIFIED as Team #3
    good_vis = TrackedTarget(1, proj.u_px - 18, proj.v_px - 10, proj.u_px + 18, proj.v_px + 10, 0.9, 5, 5, 0, 0.0, 0.0, "uav")
    m_ok = gate.match_and_verify(good_vis, [r3], own_enu, own_level, (480, 640))
    assert m_ok.verified is True and m_ok.team_id == 3 and m_ok.angular_error_deg < 2.0

    # 2. False positive box (e.g. person/cloud/HSS cylinder) on far left bottom with no rival there -> REJECTED!
    fp_vis = TrackedTarget(2, 40.0, 380.0, 90.0, 430.0, 0.85, 5, 5, 0, 0.0, 0.0, "uav_crimson")
    m_fp = gate.match_and_verify(fp_vis, [r3], own_enu, own_level, (480, 640))
    assert m_fp.verified is False and gate.rejected_false_positives >= 1

    # 3. Foreground scale mismatch (giant 220px red HSS cylinder along same azimuth as 200m distant rival) -> REJECTED!
    far_r3 = RivalTrack(3, 37.979, 41.842, 90.0, 0.0, 220.0, 0.0, 14.0, 0.0, 14.0, 0.0, 0.0, 10.0)
    giant_hss = TrackedTarget(3, 210.0, 160.0, 430.0, 320.0, 0.9, 5, 5, 0, 0.0, 0.0, "uav_crimson")
    m_scale = gate.match_and_verify(giant_hss, [far_r3], own_enu, own_level, (480, 640))
    assert m_scale.verified is False and "scale_mismatch" in m_scale.reason

    # 4. Sustained lock audit: rival later moves far off-ray -> holds briefly (<0.75s) then ABORTS lock!
    ok0, _ = gate.audit_active_lock(3, good_vis, [r3], own_enu, own_level, (480, 640), now_mono=10.0)
    assert ok0 is True
    r3_drifted = RivalTrack(3, 37.978, 41.843, 90.0, 95.0, 100.0, 90.0, 14.0, 14.0, 0.0, 0.0, 0.0, 11.0)
    ok1, _ = gate.audit_active_lock(3, good_vis, [r3_drifted], own_enu, own_level, (480, 640), now_mono=10.2)
    assert ok1 is True  # grace period < 0.75s
    ok2, err2 = gate.audit_active_lock(3, good_vis, [r3_drifted], own_enu, own_level, (480, 640), now_mono=11.0)
    assert ok2 is False and err2 > 19.0 and gate.aborted_drift_locks >= 1

    # 5. Roll compensation check: 30 deg right-wing-down roll shifts overhead rival to the LEFT of center
    own_rolled = PlaneState(heading_deg=0.0, pitch_rad=0.0, roll_rad=math.radians(30.0), alt_agl=90.0)
    overhead = RivalTrack(4, 37.978, 41.8417, 115.0, 0.0, 100.0, 0.0, 14.0, 0.0, 14.0, 0.0, 0.0, 10.0)
    proj_roll = project_rival_to_camera(overhead, own_enu, own_rolled, (480, 640), hfov_rad=0.88)
    assert proj_roll is not None and proj_roll.u_px < 310.0 and proj_roll.v_px < 240.0
