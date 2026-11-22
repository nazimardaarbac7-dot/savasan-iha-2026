"""Pydantic schemas matching the TEKNOFEST Savasan IHA communication protocol."""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class ServerTime(BaseModel):
    """Millisecond-precision competition server timestamp."""

    gun: int
    saat: int
    dakika: int
    saniye: int
    milisaniye: int


class LoginRequest(BaseModel):
    """Team authentication request body for POST /api/giris."""

    kadi: str
    sifre: str


class TelemetryIn(BaseModel):
    """1-2 Hz UAV telemetry packet sent by teams to POST /api/telemetri_gonder."""

    takim_numarasi: int
    iha_enlem: float
    iha_boylam: float
    iha_irtifa: float = Field(..., description="Altitude AGL in meters")
    iha_dikilme: float = Field(0.0, description="Pitch in degrees")
    iha_yonelme: float = Field(0.0, description="Heading/Yaw in degrees")
    iha_yatis: float = Field(0.0, description="Roll in degrees")
    iha_hiz: float = Field(0.0, description="Groundspeed/airspeed in m/s")
    iha_batarya: int = Field(100, ge=0, le=100)
    iha_otonom: int = Field(0, ge=0, le=1, description="1=autonomous, 0=manual")
    iha_kilitlenme: int = Field(0, ge=0, le=1)
    hedef_merkez_X: int = 0
    hedef_merkez_Y: int = 0
    hedef_genislik: int = 0
    hedef_yukseklik: int = 0
    gps_saati: ServerTime


class CompetitorTelemetry(BaseModel):
    """Competitor state broadcast returned inside POST /api/telemetri_gonder."""

    takim_numarasi: int
    iha_enlem: float
    iha_boylam: float
    iha_irtifa: float
    iha_dikilme: float
    iha_yonelme: float
    iha_yatis: float
    iha_hizi: float
    zaman_farki: int


class TelemetryResponse(BaseModel):
    """Response from POST /api/telemetri_gonder."""

    sunucusaati: ServerTime
    konumBilgileri: List[CompetitorTelemetry]


class LockOnPayload(BaseModel):
    """Lock-on claim sent to POST /api/kilitlenme_bilgisi."""

    kilitlenmeBaslangicZamani: ServerTime
    kilitlenmeBitisZamani: ServerTime
    otonom_kilitlenme: int = Field(1, ge=0, le=1)
    kilitlenilen_takim_numarasi: Optional[int] = None


class KamikazePayload(BaseModel):
    """Kamikaze QR claim sent to POST /api/kamikaze_bilgisi."""

    kamikazeBaslangicZamani: ServerTime
    kamikazeBitisZamani: ServerTime
    qrMetni: str


class HssZone(BaseModel):
    """Air-defense / jamming cylinder zone."""

    id: int
    hssEnlem: float
    hssBoylam: float
    hssYaricap: float
    active: bool = True


class HssResponse(BaseModel):
    """Response from GET /api/hss_koordinatlari."""

    sunucusaati: ServerTime
    hss_koordinat_bilgileri: List[HssZone]


class QrCoordinateResponse(BaseModel):
    """Response from GET /api/qr_koordinati."""

    qrEnlem: float
    qrBoylam: float


class HssAdminUpdate(BaseModel):
    """Admin payload to toggle or replace HSS zones during simulation tests."""

    hss_zones: List[HssZone]
