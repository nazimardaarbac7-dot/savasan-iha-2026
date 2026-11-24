"""Automated tests for TEKNOFEST Savasan IHA Mock Judge Server."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from mock_server.main import create_app
from mock_server.scorer import datetime_to_server_time


class FakeClock:
    """Deterministic controllable UTC clock for scoring tests."""

    def __init__(self) -> None:
        self.now = datetime(2026, 8, 25, 10, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now += timedelta(seconds=seconds)
        return self.now


def _telemetry_packet(team_id: int, lat: float, lon: float, alt: float, clock: FakeClock, auto: int = 1) -> dict:
    return {
        "takim_numarasi": team_id,
        "iha_enlem": lat,
        "iha_boylam": lon,
        "iha_irtifa": alt,
        "iha_dikilme": 1.0,
        "iha_yonelme": 90.0,
        "iha_yatis": 0.0,
        "iha_hiz": 22.0,
        "iha_batarya": 95,
        "iha_otonom": auto,
        "iha_kilitlenme": 0,
        "hedef_merkez_X": 0,
        "hedef_merkez_Y": 0,
        "hedef_genislik": 0,
        "hedef_yukseklik": 0,
        "gps_saati": datetime_to_server_time(clock()).model_dump(),
    }


def test_login_time_and_multi_team_telemetry() -> None:
    clock = FakeClock()
    app = create_app(clock_fn=clock)
    client = TestClient(app)
    client2 = TestClient(app)

    r1 = client.post("/api/giris", json={"kadi": "takim1", "sifre": "sifre1"})
    assert r1.status_code == 200
    assert r1.json() == 1

    r2 = client2.post("/api/giris", json={"kadi": "takim2", "sifre": "sifre2"})
    assert r2.status_code == 200
    assert r2.json() == 2

    r_bad = client.post("/api/giris", json={"kadi": "takim1", "sifre": "wrong"})
    assert r_bad.status_code == 400

    st = client.get("/api/sunucusaati").json()
    assert st["saat"] == 10 and st["saniye"] == 0

    # Team 1 spoofing Team 2 with Team 1's session cookie must be rejected (403)
    spoof = client.post("/api/telemetri_gonder", json=_telemetry_packet(2, 37.9777, 41.8418, 120.0, clock))
    assert spoof.status_code == 403

    # Team 2 sends telemetry with its own session, then Team 1 sends 0.5s later
    r_t2 = client2.post("/api/telemetri_gonder", json=_telemetry_packet(2, 37.9777, 41.8418, 120.0, clock))
    assert r_t2.status_code == 200
    clock.advance(0.5)
    resp = client.post("/api/telemetri_gonder", json=_telemetry_packet(1, 37.9776, 41.8417, 115.0, clock))
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["konumBilgileri"]) == 1
    assert data["konumBilgileri"][0]["takim_numarasi"] == 2
    assert data["konumBilgileri"][0]["zaman_farki"] == 500


def test_lockon_rules_duration_and_no_consecutive_same_target() -> None:
    clock = FakeClock()
    client = TestClient(create_app(clock_fn=clock))
    client.post("/api/giris", json={"kadi": "takim1", "sifre": "sifre1"})

    t_start = datetime_to_server_time(clock()).model_dump()
    clock.advance(4.2)
    t_end = datetime_to_server_time(clock()).model_dump()

    # Valid autonomous lock-on on target 2 -> +500
    res1 = client.post(
        "/api/kilitlenme_bilgisi",
        json={
            "kilitlenmeBaslangicZamani": t_start,
            "kilitlenmeBitisZamani": t_end,
            "otonom_kilitlenme": 1,
            "kilitlenilen_takim_numarasi": 2,
        },
    ).json()
    assert res1["accepted"] is True
    assert res1["points"] == 500

    # Consecutive lock-on on SAME target 2 -> rejected (-30)
    t_start2 = datetime_to_server_time(clock()).model_dump()
    clock.advance(4.2)
    t_end2 = datetime_to_server_time(clock()).model_dump()
    res2 = client.post(
        "/api/kilitlenme_bilgisi",
        json={
            "kilitlenmeBaslangicZamani": t_start2,
            "kilitlenmeBitisZamani": t_end2,
            "otonom_kilitlenme": 1,
            "kilitlenilen_takim_numarasi": 2,
        },
    ).json()
    assert res2["accepted"] is False
    assert "consecutive_same_target:2" in res2["reasons"]

    # Lock-on on target 3 -> valid (+500)
    t_start3 = datetime_to_server_time(clock()).model_dump()
    clock.advance(4.2)
    t_end3 = datetime_to_server_time(clock()).model_dump()
    res3 = client.post(
        "/api/kilitlenme_bilgisi",
        json={
            "kilitlenmeBaslangicZamani": t_start3,
            "kilitlenmeBitisZamani": t_end3,
            "otonom_kilitlenme": 1,
            "kilitlenilen_takim_numarasi": 3,
        },
    ).json()
    assert res3["accepted"] is True

    # Too short (<4s) -> rejected (-30)
    t_start4 = datetime_to_server_time(clock()).model_dump()
    clock.advance(2.5)
    t_end4 = datetime_to_server_time(clock()).model_dump()
    res4 = client.post(
        "/api/kilitlenme_bilgisi",
        json={
            "kilitlenmeBaslangicZamani": t_start4,
            "kilitlenmeBitisZamani": t_end4,
            "otonom_kilitlenme": 1,
            "kilitlenilen_takim_numarasi": 2,
        },
    ).json()
    assert res4["accepted"] is False


def test_kamikaze_qr_and_100m_dive_rule() -> None:
    clock = FakeClock()
    client = TestClient(create_app(clock_fn=clock))
    client.post("/api/giris", json={"kadi": "takim1", "sifre": "sifre1"})

    qr = client.get("/api/qr_koordinati").json()
    assert abs(qr["qrEnlem"] - 37.97868) < 1e-5

    # Attempt kamikaze at 80m (<100m) -> rejected
    client.post("/api/telemetri_gonder", json=_telemetry_packet(1, 37.9776, 41.8417, 80.0, clock))
    t_s = datetime_to_server_time(clock()).model_dump()
    clock.advance(3.0)
    t_e = datetime_to_server_time(clock()).model_dump()
    bad = client.post(
        "/api/kamikaze_bilgisi",
        json={
            "kamikazeBaslangicZamani": t_s,
            "kamikazeBitisZamani": t_e,
            "qrMetni": "TEKNOFEST2026_SIHA_KAMIKAZE_01",
        },
    ).json()
    assert bad["accepted"] is False
    assert any("dive_start_alt_below_100m" in r for r in bad["reasons"])

    # Climb to 110m, dive & submit exact QR secret -> +300
    clock.advance(1.0)
    client.post("/api/telemetri_gonder", json=_telemetry_packet(1, 37.9780, 41.8425, 110.0, clock))
    t_s2 = datetime_to_server_time(clock()).model_dump()
    clock.advance(3.0)
    client.post("/api/telemetri_gonder", json=_telemetry_packet(1, 37.9786, 41.8437, 45.0, clock))
    t_e2 = datetime_to_server_time(clock()).model_dump()
    good = client.post(
        "/api/kamikaze_bilgisi",
        json={
            "kamikazeBaslangicZamani": t_s2,
            "kamikazeBitisZamani": t_e2,
            "qrMetni": "TEKNOFEST2026_SIHA_KAMIKAZE_01",
        },
    ).json()
    assert good["accepted"] is True
    assert good["points"] == 300


def test_hss_and_geofence_penalties() -> None:
    clock = FakeClock()
    client = TestClient(create_app(clock_fn=clock))
    hss = client.get("/api/hss_koordinatlari").json()["hss_koordinat_bilgileri"]
    assert len(hss) == 2

    # Fly inside HSS zone 1 for 3 seconds -> -15 pts
    z1 = hss[0]
    client.post("/api/telemetri_gonder", json=_telemetry_packet(1, z1["hssEnlem"], z1["hssBoylam"], 100.0, clock))
    for _ in range(3):
        clock.advance(1.0)
        client.post("/api/telemetri_gonder", json=_telemetry_packet(1, z1["hssEnlem"], z1["hssBoylam"], 100.0, clock))

    # Fly outside horizontal geofence for >10s -> -200 (match capped at -150)
    client.post("/api/telemetri_gonder", json=_telemetry_packet(1, 38.05, 41.95, 100.0, clock))
    for _ in range(6):
        clock.advance(2.0)
        client.post("/api/telemetri_gonder", json=_telemetry_packet(1, 38.05, 41.95, 100.0, clock))

    board = client.get("/api/scoreboard").json()
    team1 = [t for t in board["teams"] if t["takim_numarasi"] == 1][0]
    assert team1["hss_penalty_pts"] if "hss_penalty_pts" in team1 else team1["hss_seconds"] >= 3.0
    assert team1["geofence_penalized"] is True
    assert team1["land_ordered"] is True
    assert team1["raw_penalty_points"] == 215.0
    assert team1["capped_match_penalty"] == 150.0


def test_kamikaze_and_landing_min_alt_exemptions() -> None:
    clock = FakeClock()
    client = TestClient(create_app(clock_fn=clock))
    qr = client.get("/api/qr_koordinati").json()

    # Climb above 100m, then dive at QR target down to 14m for 14s -> NO geofence penalty
    client.post("/api/telemetri_gonder", json=_telemetry_packet(1, qr["qrEnlem"], qr["qrBoylam"], 112.0, clock))
    for _ in range(7):
        clock.advance(2.0)
        client.post("/api/telemetri_gonder", json=_telemetry_packet(1, qr["qrEnlem"], qr["qrBoylam"], 14.0, clock))

    sb = client.get("/api/scoreboard").json()
    t1 = next(t for t in sb["teams"] if t["takim_numarasi"] == 1)
    assert t1["geofence_penalized"] is False

    # Flying low (<30m) far from QR & origin at high speed (>16 m/s) STILL triggers geofence penalty after >10s
    for _ in range(7):
        clock.advance(2.0)
        client.post("/api/telemetri_gonder", json=_telemetry_packet(1, 37.9735, 41.8470, 15.0, clock))
    sb2 = client.get("/api/scoreboard").json()
    t1_after = next(t for t in sb2["teams"] if t["takim_numarasi"] == 1)
    assert t1_after["geofence_penalized"] is True


def test_month_rollover_lockon_and_takeoff_landing_scoring() -> None:
    from src.common.server_client import CompetitionServerClient

    # 1. Month rollover: Jan 31 23:59:58 -> Feb 1 00:00:02.2 (4.2s lock-on across month boundary!)
    clock = FakeClock()
    clock.now = datetime(2026, 1, 31, 23, 59, 58, tzinfo=timezone.utc)
    client = TestClient(create_app(clock_fn=clock))
    client.post("/api/giris", json={"kadi": "takim1", "sifre": "sifre1"})

    t_start = datetime_to_server_time(clock()).model_dump()
    clock.advance(4.2)  # now Feb 1 00:00:02.200
    t_end = datetime_to_server_time(clock()).model_dump()
    res = client.post(
        "/api/kilitlenme_bilgisi",
        json={
            "kilitlenmeBaslangicZamani": t_start,
            "kilitlenmeBitisZamani": t_end,
            "otonom_kilitlenme": 1,
            "kilitlenilen_takim_numarasi": 2,
        },
    ).json()
    assert res["accepted"] is True and res["duration_ms"] >= 4000

    # 2. Server client clock offset stays sane across day rollover
    sc = CompetitionServerClient(base_url="http://127.0.0.1:8000")
    try:
        now_utc = datetime.now(timezone.utc)
        near = now_utc + timedelta(seconds=2)
        sc._update_clock_offset(datetime_to_server_time(near).model_dump())
        assert abs(sc._clock_offset.total_seconds()) < 5.0
    finally:
        sc.close()

    # 3. Autonomous runway takeoff (+50) and autonomous landing (+100) scoring
    clock2 = FakeClock()
    c2 = TestClient(create_app(clock_fn=clock2))
    c2.post("/api/giris", json={"kadi": "takim1", "sifre": "sifre1"})
    # On ground -> climb autonomously >= 30m -> +50
    c2.post("/api/telemetri_gonder", json=_telemetry_packet(1, 37.9776, 41.8417, 0.5, clock2, auto=1))
    clock2.advance(5.0)
    c2.post("/api/telemetri_gonder", json=_telemetry_packet(1, 37.9778, 41.8417, 45.0, clock2, auto=1))
    # Return to runway and hold low speed on ground >= 1.5s -> +100
    for _ in range(3):
        clock2.advance(1.0)
        pkt = _telemetry_packet(1, 37.9776, 41.8417, 0.8, clock2, auto=1)
        pkt["iha_hiz"] = 2.0
        c2.post("/api/telemetri_gonder", json=pkt)
    sb = c2.get("/api/scoreboard").json()
    t1 = next(t for t in sb["teams"] if t["takim_numarasi"] == 1)
    assert t1["takeoff_scored"] is True
    assert t1["landing_scored"] is True
    assert t1["positive_points"] == 150.0
