# TEKNOFEST 2026 Savaşan İHA — Otonom Yazılım & 3B Gazebo Doğrulama Paketi

TEKNOFEST Savaşan İHA yarışma şartnamesi (v1.4) ile tam uyumlu; sabit kanatlı İHA'lar için **otonom kalkış/iniş**, **HSS kaçınmalı Dubins/Bariyer güvenliği**, **3B APN hava-hava önleme**, **kuyruk tehdidi kaçışı**, **saf piksel hedef tespit + BoT-SORT CMC takip + IBVS görsel servo kilitlenme**, **≥100 m Kamikaze QR dalış/toparlanma**, **hakem video kaydı** ve **modern Web Yer Kontrol İstasyonu (YKİ/GCS)** bileşenlerini tek bir açık kaynaklı mimaride birleştiren otonom uçuş paketi.

---

## Şartname Uyumluluk Matrisi

| Gereksinim | Uygulanan Çözüm | Durum |
|---|---|---|
| **Sabit Tek Burun Kamerası** | 640×480 @ 30 FPS (`horizontal_fov = 0.88 rad`), stereo/360°/Lidar/Radar bağımlılığı yok | Doğrulandı |
| **Otonom Kilitlenme (`+500` puan)** | `A_V` (`%25..%75 X`, `%10..%90 Y`), `>= %5` hedef boyutu, kesintisiz `>= 4.0s` (`<= 200 ms` boşluk), `#FF0000` `<= 3px` çerçeve (`A_H`), `< 2s` sunucu bildirimi, ardışık aynı hedef engeli | Canlı Doğrulandı (`4.164 s`–`4.185 s`) |
| **Kamikaze QR Dalışı (`+300` puan)** | `2m×2m` QR + `3m` 45° eğimli duvarlar; `>= 100m` AGL dalış başlangıcı; `WeChatQRCode` CNN + perspektif rektifikasyon; çarpışmasız güvenli toparlanma (`PULL_UP`) | Canlı Doğrulandı (`113.5 m -> TEKNOFEST2026_SIHA_KAMIKAZE_01`) |
| **Otonom Kalkış & Pist İnişi** | Çok ayaklı ArduPlane `AUTO` pist kalkışı (`~70 m`) ve 3 bacaklı pist merkez hattı inişi (`0.00 m`, `armed=False`) | Canlı Doğrulandı |
| **HSS & Geofence Güvenliği** | Dubins tangent rotalama + histerezisli bariyer/geofence filtresi (`0.0 s` HSS ihlali, `geofence_penalized=false`) | Canlı Doğrulandı (`min_hss_clearance = 27.6m–37.6m`) |
| **Değerlendirme Videosu & Telemetri** | Sabit `640×480 @ 20 FPS` MP4, kenar boşluksuz, sağ üst sunucu milisaniye saati (`DD HH:MM:SS.mmm`), `>= %75` otonom uçuş oranı | Canlı Doğrulandı (`%95.7` otonom, `5790` kare MP4) |
| **Web Yer Kontrol İstasyonu (YKİ)** | FastAPI + WebSocket (`4 Hz`) + Esri uydu Leaflet taktik harita (Geofence, HSS, QR, tüm İHA'lar) + canlı MJPEG HUD + Yapay Ufuk + tek tık komutlar | Canlı & Tarayıcıda Doğrulandı |

---

## Sistem Mimarisi

```mermaid
flowchart TB
    Gazebo["3B Gazebo Harmonic Arena<br/>(3 veya 5× ArduPlane 4.6 SITL + Burun Kamerası)"] -->|/uav_0/camera/image_raw| Vision["Algılama & Takip (src/vision)<br/>Detector + BoT-SORT CMC + IBVS + WeChatQRCode"]
    Gazebo -->|MAVLink TCP 5763..5803| Bridge["SITL-Hakem Köprüsü<br/>(sim/scripts/sitl_to_server_bridge.py)"]
    Bridge <-->|REST 1 Hz Telemetri / Puan| Judge["Hakem Sunucusu (mock_server)<br/>http://127.0.0.1:8000"]

    Vision -->|Kilit & QR Durumu| BT["Öncelikli Davranış Ağacı (src/autonomy)<br/>Emergency > HSS/Fence > Evasion > LockOnIBVS > Kamikaze > Pursuit > Land > Patrol"]
    Judge -->|Rakip & HSS Verisi| Guidance["Güdüm & Kaçınma (src/guidance)<br/>TargetSelector + 3B APN + TailThreat + HssSafetyFilter"]
    Guidance --> BT

    BT -->|GUIDED / AUTO / Param| Flight["Uçuş Çekirdeği (src/flight_core)<br/>ArduPlaneClient + Dubins + Kalkış/İniş"]
    Flight --> Gazebo

    Vision -->|Canlı HUD JPEG + MP4| GCS["Modern Web YKİ (src/gcs)<br/>FastAPI + WS + MJPEG -> http://127.0.0.1:8080"]
    Judge -->|Skorboard & Arena| GCS
    GCS -->|gcs_command.json & HSS Toggle| Runner["Birleşik Görev Koşturucu<br/>(src/mission_runner.py)"]
    Runner --> BT
```

---

## Depo Yapısı

- **Depo Kökünde Tek Tık Başlatıcılar** — Windows ([Baslat_Savasan_IHA.bat](file:///c:/savasan_iha/Baslat_Savasan_IHA.bat)) ve Linux/Jetson ([start.sh](file:///c:/savasan_iha/start.sh)) ile sıfır terminal komutu
- `src/common/` — WGS84 ↔ yerel ENU dönüşümleri ([geo.py](file:///c:/savasan_iha/src/common/geo.py)), saat senkronizasyonlu hakem REST istemcisi ([server_client.py](file:///c:/savasan_iha/src/common/server_client.py))
- `src/flight_core/` — Güvenli MAVLink istemcisi ([mavlink_client.py](file:///c:/savasan_iha/src/flight_core/mavlink_client.py)), HSS kaçınmalı Dubins yol planlayıcı ([dubins_avoidance.py](file:///c:/savasan_iha/src/flight_core/dubins_avoidance.py)), otonom kalkış/3 bacaklı iniş ([takeoff_landing.py](file:///c:/savasan_iha/src/flight_core/takeoff_landing.py))
- `src/guidance/` — Hedef seçici ve ardışık kilit kara listesi ([target_selector.py](file:///c:/savasan_iha/src/guidance/target_selector.py)), 3B APN önleme + HSS/Geofence güvenlik bariyeri ([apn_guidance.py](file:///c:/savasan_iha/src/guidance/apn_guidance.py)), kuyruk tehdidi ve kaçış ([evasion.py](file:///c:/savasan_iha/src/guidance/evasion.py))
- `src/autonomy/` — Deterministik öncelikli Davranış Ağacı ([behavior_tree.py](file:///c:/savasan_iha/src/autonomy/behavior_tree.py))
- `src/vision/` — Donanım algılamalı saf piksel / ONNX (`TensorRT -> CUDA -> OpenVINO -> CPU`) / OpenVINO / TensorRT dedektörler ([detector.py](file:///c:/savasan_iha/src/vision/detector.py)), LK optik akış CMC'li BoT-SORT ([tracker.py](file:///c:/savasan_iha/src/vision/tracker.py)), IBVS görsel servo ([ibvs.py](file:///c:/savasan_iha/src/vision/ibvs.py)), `A_V/A_H` kilit motoru ([lockon_engine.py](file:///c:/savasan_iha/src/vision/lockon_engine.py)), ≥100 m Kamikaze `WeChatQRCode` ([kamikaze.py](file:///c:/savasan_iha/src/vision/kamikaze.py)), MP4 hakem kaydedici ([video_recorder.py](file:///c:/savasan_iha/src/vision/video_recorder.py))
- `src/gcs/` — Tek-tık simülasyon & görev yöneticisi ([process_manager.py](file:///c:/savasan_iha/src/gcs/process_manager.py)), ROS 2 MJPEG kamera köprüsü ([cam_bridge.py](file:///c:/savasan_iha/src/gcs/cam_bridge.py)), FastAPI/WS sunucusu ([server.py](file:///c:/savasan_iha/src/gcs/server.py)) ve Kontrol Merkezi + taktik harita arayüzü (`src/gcs/static/`)
- `src/mission_runner.py` — Operatör kontrollü `competition` (varsayılan) ve tek tuş `demo` modlu uçtan uca otonom görev orkestratörü ([mission_runner.py](file:///c:/savasan_iha/src/mission_runner.py))
- `mock_server/` — Resmi API uyumlu TEKNOFEST hakem simülasyon sunucusu ve puan motoru ([main.py](file:///c:/savasan_iha/mock_server/main.py), [scorer.py](file:///c:/savasan_iha/mock_server/scorer.py))
- `sim/` — 3 İHA (`worlds/savasan_arena.sdf`) ve 5 İHA (`worlds/savasan_arena_5uav.sdf`, `rival_zephyr_1..4`) Gazebo Harmonic Siirt arenaları, Zephyr parametreleri (`params/savasan_zephyr.parm`), rakip filo otopilotu (`scripts/rival_autopilot.py`), doğrulama betikleri (`verify_phase1..4.py`)
- `docker/` — CPU/WSLg temel yığını ([docker-compose.yml](file:///c:/savasan_iha/docker/docker-compose.yml)) ve otomatik NVIDIA GPU CUDA/GL hızlandırma katmanı ([docker-compose.nvidia.yml](file:///c:/savasan_iha/docker/docker-compose.nvidia.yml))
- `scripts/` — PowerShell başlatma/durdurma/yarışma komut dosyaları (`start_sim.ps1`, `stop_sim.ps1`, `start_gcs.ps1`, `run_competition.ps1`)
- `src/tests/` & `mock_server/tests/` — Otomatik birim test paketi

---

## Tek Tıkla Başlatma & Web YKİ Kontrol Merkezi

Terminal komutu yazmadan paketi her bilgisayarda çalıştırmak için:

1. **Windows:** Depo kökündeki [Baslat_Savasan_IHA.bat](file:///c:/savasan_iha/Baslat_Savasan_IHA.bat) dosyasına **çift tıklayın**. İlk çalıştırmada Docker imajlarını kontrol eder/kurar ve tarayıcıda otomatik olarak `http://127.0.0.1:8080` Web YKİ ekranını açar.
2. **Linux / NVIDIA Jetson:**
   ```bash
   ./start.sh
   ```
3. **Web YKİ Üst Kontrol Merkezi (`http://127.0.0.1:8080`) Butonları:**
   - **Rakip Seçici (`2 Rakip / 3 İHA` veya `4 Rakip / 5 İHA`):** Tüm rakipler gerçek ArduPlane SITL uçağı olarak kalkar (`rival_zephyr_1..4`: kırmızı, sarı, magenta, turuncu).
   - **⚡ Hızlı (Headless):** Harici GPU olmayan dizüstü bilgisayarlarda önerilir — kasmadan 3–4× daha yüksek kamera FPS'i verir; 3B kamera görüntüsü yine Web YKİ üzerinde canlı akar.
   - **▶ 3B Gazebo (GUI):** Harici NVIDIA GPU'lu bilgisayarlarda veya canlı 3B pencere izlemek istediğinizde Gazebo 3B penceresini açar (`⏹ Sim Kapat` ile kapatılır).
   - **🎯 Yarışma Başlat (`--mode competition`, varsayılan):** Kendi uçağımız kalkar ve siz aksini söyleyene kadar sürekli rakipleri avlayıp `+500` kilitlenme toplar (aynı uçağı art arda kilitlemeyip sıradakine geçer). **Asla kendi kafasına QR dalışı yapmaz.**
   - **Alt Operatör Butonları:** Yarışma sırasında **`KAMİKAZE DALIŞ`** butonuna bastığınız anda 100+ m irtifaya tırmanıp QR dalışı (`+300`) yapar, güvenle `>=55 m` toparlanır ve **otomatik olarak yeniden kesintisiz `PURSUIT` avlanma moduna döner**. İstediğiniz anda **`OTONOM İNİŞ`** (3 bacaklı pist inişi) veya **`ACİL RTL`** verebilirsiniz.
   - **🎬 Otomatik Demo (`--mode demo`):** Kalkış → Kilitlenme → Hedef Değişimi → QR Dalışı → Otonom İniş sırasını tek tuşla baştan sona oynatır.
   - **🎥 Son MP4 & 📜 Canlı Loglar:** Kaydedilen `640×480 @ 20 FPS` hakem MP4 videolarını doğrudan arayüzde izleyip indirebilir, canlı terminal loglarını takip edebilirsiniz.

---

## Donanım Uyumluluğu (NVIDIA GPU + Intel / AMD CPU)

Paket tek bir işlemci veya ekran kartına bağlı değildir; ortamı başlangıçta otomatik algılar:
- **NVIDIA GPU + NVIDIA Container Toolkit kurulu bilgisayarlarda:** `process_manager.py`, `Baslat_Savasan_IHA.bat`, `start.sh` ve `scripts/start_sim.ps1` otomatik olarak [docker-compose.nvidia.yml](file:///c:/savasan_iha/docker/docker-compose.nvidia.yml) dosyasını ekler (donanım OpenGL rendering + CUDA GPU erişimi).
- **Intel / AMD Entegre GPU'lu bilgisayarlarda:** Otomatik olarak WSLg / Mesa `llvmpipe` yazılım GL moduna düşer; **⚡ Hızlı (Headless)** modu sıfır grafik gecikmesiyle akıcı çalışır.
- **Vision Algılayıcıları (`src/vision/detector.py`):** `detect_hardware_accelerators()` mevcut hızlandırıcıları algılar. Eğitilmiş YOLO modelinizi `.onnx`, `.engine` (TensorRT) veya `.xml` (OpenVINO IR) olarak verdiğinizde `ONNXYOLODetector` sırasıyla `TensorRTExecutionProvider -> CUDAExecutionProvider -> OpenVINOExecutionProvider -> CPUExecutionProvider` zincirini, `HybridDetector` ise model uzantısına göre en hızlı arka ucu otomatik seçer:
  ```bash
  python3 src/mission_runner.py --mode competition --rivals 4 --detector auto --model-path /models/uav_yolo.onnx
  ```

---

## Komut Satırı / PowerShell Alternatifi (Geliştiriciler İçin)

- **Headless 5 İHA Simülasyonu Başlatma:**
  ```powershell
  .\scripts\start_sim.ps1 -Headless -Rivals 4
  ```
- **WSLg 3B GUI Görünümü ile:**
  ```powershell
  .\scripts\start_sim.ps1 -Rivals 4
  ```
- **Durdurma:** `.\scripts\stop_sim.ps1`
- **QGroundControl Bağlantısı:** Windows ana bilgisayardan `TCP 127.0.0.1:5762` (Takım #1), `5772` (#2), `5782` (#3), `5792` (#4), `5802` (#5).
- **Web YKİ Başlatma:** `.\scripts\start_gcs.ps1 -StartCamBridge`
- **Otomatik Demo Sortisi (`--mode demo`):** `.\scripts\run_competition.ps1`

### Birim Testlerini Çalıştırma
```powershell
uv run --python 3.12 --with fastapi --with "uvicorn[standard]" --with websockets --with pydantic --with httpx --with pytest --with pymavlink --with opencv-contrib-python-headless --with numpy `
  python -m pytest -v mock_server/tests/test_mock_server.py src/tests/test_flight_core.py src/tests/test_guidance_autonomy.py src/tests/test_vision_pipeline.py src/tests/test_gcs_server.py src/tests/test_mission_runner.py
```

---

## Doğrulanan Test ve Simülasyon Sonuçları

- **Birim Test Paketi (`pytest`):** **30 / 30 PASS** (`mock_server`, `flight_core`, `guidance_autonomy`, `vision_pipeline`, `gcs_server`, `mission_runner` — DrvFs kilit dayanıklılığı ve 4-rakip rota güvenliği dahil).
- **Canlı 5 İHA Operatör Kontrollü Yarışma Doğrulaması (`--mode competition --rivals 4`, Headless):**
  - 5 gerçek ArduPlane SITL + burun kamerası bağlantısı (`11.3–13.5 FPS`, 0 kare kaybı), kendi uçağımız otonom kalkış (`68.5 m`) sonrası **operatör emrine kadar QR dalışı başlatmadan** sürekli `COMPETITION_PURSUIT` uçuşunda kaldı (`kamikaze_done = false`).
  - Operatör **`KAMİKAZE`** komutu gönderildiğinde `CLIMB_TO_IP -> DIVE (113.1 m -> 19.2 m) -> TEKNOFEST2026_SIHA_KAMIKAZE_01 (+300 puan) -> PULL_UP (min_alt = 9.8 m -> 55.4 m)` güvenle tamamlandı ve uçak **otomatik olarak `COMPETITION_PURSUIT` avlanma moduna döndü** (`0.0 s` HSS ihlali, `geofence_penalized=false`, `%84.8` otonom oranı, tarayıcı Web YKİ `0` konsol/HTTP hatası).
- **Faz 2–4 Canlı Gazebo Doğrulamaları:** `PHASE2_VERIFICATION_PASS`, `PHASE3_VERIFICATION_PASS`, **`PHASE4_VERIFICATION_PASS`** (`+500` kilitlenme `4.185 s`, `+300` ilk geçiş QR, `800.0` puan, `phase4_eval.mp4` `2053` kare).
- **Faz 6 Tam Otonom Demo Sortisi (`mission_runner.py --mode demo`):** **`PHASE6_E2E_COMPETITION_PASS`** — Kalkış (`70.4 m`) → Otonom Kilitlenme (`+500`, `4.164 s`, Takım #2) → Kara Liste Değişimi (`2 -> [3]`) → ≥100 m Kamikaze QR (`+300`, `113.5 m`) → Otonom Pist İnişi (`0.00 m`, `4.11 m/s`, `armed=False`), `800.0` toplam puan, `0.0 s` HSS, `geofence_penalized=false`, `%95.7` otonom uçuş oranı, `min_hss_clearance = 37.61 m`, `640×480 @ 20 FPS` `competition_match_eval.mp4` (`5790` kare).
