# TEKNOFEST 2026 Savaşan İHA — Otonom Yazılım & 3B Gazebo Doğrulama Paketi

TEKNOFEST Savaşan İHA yarışma şartnamesi (v1.4) ile tam uyumlu; sabit kanatlı İHA'lar için **otonom kalkış/iniş**, **HSS kaçınmalı Dubins/Bariyer güvenliği**, **1 Hz → 20 Hz Fiziksel Parçacık Filtresi**, **köşe-hızı planlamalı 3B APN hava-hava önleme**, **kuyruk tehdidi kaçışı**, **Hibrit YOLO/Piksel tespit + 3B→2B Telemetri–Kamera Projeksiyon Kapısı + BoT-SORT CMC takip + IBVS görsel servo kilitlenme**, **≥100 m dik Kamikaze QR dalış/toparlanma**, **hakem video kaydı** ve **modern Web Yer Kontrol İstasyonu (YKİ/GCS)** bileşenlerini tek bir taşınabilir mimaride birleştiren otonom uçuş paketi.

> Takım sunumu ve Jüri Soru-Cevap özeti için: **[TAKIM_OZETI.md](TAKIM_OZETI.md)**

---

## Şartname Uyumluluk Matrisi

| Gereksinim | Uygulanan Çözüm | Durum |
|---|---|---|
| **Sabit Tek Burun Kamerası** | 640×480 @ 30 FPS (`horizontal_fov = 0.88 rad`), stereo/360°/Lidar/Radar bağımlılığı yok | Doğrulandı |
| **Otonom Kilitlenme (`+500` puan)** | `A_V` (`%25..%75 X`, `%10..%90 Y`), `>= %5` hedef boyutu, kesintisiz `>= 4.0s` (`<= 200 ms` boşluk), `#FF0000` `<= 3px` çerçeve (`A_H`), 3B→2B projeksiyon doğrulaması, ardışık aynı hedef kara listesi | Canlı Doğrulandı (**2 farklı rakip**, `4.161 s` & `4.186 s`, `2,570` sahte kare elendi, `0` yanlış kilit cezası) |
| **Kamikaze QR Dalışı (`+300` puan)** | `2m×2m` QR + `3m` 45° eğimli duvarlar; `>= 100m` AGL dik dalış (`>= 48°`), HSS-temiz doğrudan giriş + anti-daire durum makinesi, `WeChatQRCode` CNN + beyaz-ped ROI rektifikasyonu, güvenli `PULL_UP` | Canlı Doğrulandı (**1. dalışta**, `114.0 m -> 19.0 m`, `TEKNOFEST2026_SIHA_KAMIKAZE_01`) |
| **Otonom Kalkış (`+50`) & Pist İnişi (`+100`)** | ArduPlane `AUTO` pist kalkışı (`~69 m`) ve HSS-temiz direkt yaklaşmalı 3 bacaklı pist merkez hattı inişi (`0.00 m`, `3.96 m/s`, `armed=False`) | Canlı Doğrulandı (`+50` & `+100`) |
| **HSS & Geofence Güvenliği** | Dinamik `3 s` HSS güncelleme + Dubins tangent rotalama + histerezisli bariyer/geofence filtresi (`0.0 s` HSS ihlali, `geofence_penalized=false`) | Canlı Doğrulandı (`min_hss_clearance = 67.1 m`) |
| **Değerlendirme Videosu & Telemetri** | Sabit `640×480 @ 20 FPS` zaman damgalı MP4 (`competition_match_eval_YYYYMMDD_HHMMSS.mp4`), kenar boşluksuz, sağ üst sunucu milisaniye saati, `>= %75` otonom uçuş oranı | Canlı Doğrulandı (`%93.4` otonom, `9,836` kare MP4) |
| **Çoklu İHA Arenası & Web YKİ** | Seçilebilir **2 / 4 / 6 / 8 Rakip (3 / 5 / 7 / 9 bağımsız ArduPlane SITL)**, FastAPI + WebSocket (`4 Hz`) + Esri uydu haritası + canlı MJPEG HUD + Yapay Ufuk + tek tık komutlar | Canlı & Tarayıcıda Doğrulandı |

---

## Sistem Mimarisi

```mermaid
flowchart TB
    Gazebo["3B Gazebo Harmonic Arena<br/>(3 / 5 / 7 / 9× ArduPlane 4.6 SITL + Burun Kamerası)"] -->|/uav_0/camera/image_raw| Vision["Algılama, Doğrulama & Takip (src/vision)<br/>HybridDetector + 3D->2D ProjectionGate + BoT-SORT CMC + IBVS + WeChatQRCode"]
    Gazebo -->|MAVLink TCP 5763..5843| Bridge["SITL-Hakem Köprüsü<br/>(sim/scripts/sitl_to_server_bridge.py)"]
    Bridge <-->|REST 1 Hz Telemetri / Puan| Judge["Hakem Sunucusu (mock_server)<br/>http://127.0.0.1:8000"]

    Judge -->|1 Hz Rakip & HSS Verisi| PF["20 Hz Fiziksel Parçacık Filtresi<br/>(src/guidance/particle_filter.py)"]
    PF --> Vision
    PF --> Guidance["Güdüm & Kaçınma (src/guidance)<br/>TargetSelector + Köşe-Hızı 3B APN + TailThreat + HssSafetyFilter"]
    Vision -->|Kilit & QR Durumu| BT["Öncelikli Davranış Ağacı (src/autonomy)<br/>Emergency > HSS/Fence > Evasion > LockOnIBVS > Kamikaze > Pursuit > Land > Patrol"]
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

- **Tek Tık Başlatıcılar:** Windows ([Baslat_Savasan_IHA.bat](Baslat_Savasan_IHA.bat)) ve Linux/Jetson ([start.sh](start.sh)) — terminal komutu gerekmeden başlatır.
- `src/common/` — WGS84 ↔ yerel ENU dönüşümleri ([geo.py](src/common/geo.py)), ay geçişi güvenli saat senkronizasyonlu hakem REST istemcisi ([server_client.py](src/common/server_client.py)).
- `src/flight_core/` — Güvenli MAVLink istemcisi ([mavlink_client.py](src/flight_core/mavlink_client.py)), HSS kaçınmalı Dubins yol planlayıcı ([dubins_avoidance.py](src/flight_core/dubins_avoidance.py)), otonom kalkış ve HSS-temiz 3 bacaklı iniş ([takeoff_landing.py](src/flight_core/takeoff_landing.py)).
- `src/guidance/` — Vektörize `1 Hz → 20 Hz` sabit kanat **Fiziksel Parçacık Filtresi** ([particle_filter.py](src/guidance/particle_filter.py)), kara listeli hedef seçici ([target_selector.py](src/guidance/target_selector.py)), köşe-hızı planlamalı 3B APN + HSS/Geofence güvenlik bariyeri ([apn_guidance.py](src/guidance/apn_guidance.py)), kuyruk tehdidi kaçışı ([evasion.py](src/guidance/evasion.py)).
- `src/autonomy/` — Deterministik öncelikli Davranış Ağacı ([behavior_tree.py](src/autonomy/behavior_tree.py)).
- `src/vision/` — Donanım algılamalı hibrit YOLO (`TensorRT / ONNX / OpenVINO`) & simülasyon adaptörü ([detector.py](src/vision/detector.py)), **3B→2B Telemetri–Kamera Projeksiyon Kapısı** ([projection_gate.py](src/vision/projection_gate.py)), LK optik akış CMC'li BoT-SORT ([tracker.py](src/vision/tracker.py)), IBVS görsel servo ([ibvs.py](src/vision/ibvs.py)), `A_V/A_H` kilit motoru ([lockon_engine.py](src/vision/lockon_engine.py)), ≥100 m dik Kamikaze `WeChatQRCode` ([kamikaze.py](src/vision/kamikaze.py)), zaman damgalı MP4 hakem kaydedici ([video_recorder.py](src/vision/video_recorder.py)).
- `src/gcs/` — Tek-tık simülasyon & görev yöneticisi ([process_manager.py](src/gcs/process_manager.py)), ROS 2 MJPEG kamera köprüsü ([cam_bridge.py](src/gcs/cam_bridge.py)), FastAPI/WS sunucusu ([server.py](src/gcs/server.py)) ve Kontrol Merkezi + taktik harita arayüzü (`src/gcs/static/`).
- `src/mission_runner.py` — Operatör kontrollü `competition` (varsayılan) ve tek tuş `demo` modlu uçtan uca otonom görev orkestratörü ([mission_runner.py](src/mission_runner.py)).
- `mock_server/` — Resmi API uyumlu TEKNOFEST hakem simülasyon sunucusu ve puan motoru ([main.py](mock_server/main.py), [scorer.py](mock_server/scorer.py)).
- `sim/` — `3 / 5 / 7 / 9 İHA` Gazebo Harmonic Siirt arenaları (`savasan_arena.sdf`, `savasan_arena_5uav.sdf`, `savasan_arena_7uav.sdf`, `savasan_arena_9uav.sdf`, `rival_zephyr_1..8`), Zephyr parametreleri (`params/savasan_zephyr.parm`) ve dikey ayrışımlı rakip filo otopilotu (`scripts/rival_autopilot.py`).
- `docker/` — Temel yığın ([docker-compose.yml](docker/docker-compose.yml)), Linux/Jetson NVIDIA GPU ([docker-compose.nvidia.yml](docker/docker-compose.nvidia.yml)) ve Windows WSLg D3D12/CUDA NVIDIA ([docker-compose.wsl-nvidia.yml](docker/docker-compose.wsl-nvidia.yml)).
- `scripts/` — PowerShell başlatma/durdurma/yarışma komut dosyaları (`start_sim.ps1`, `stop_sim.ps1`, `start_gcs.ps1`, `run_competition.ps1`).
- `src/tests/` & `mock_server/tests/` — Otomatik birim ve regresyon test paketi (`38 / 38 PASS`).

---

## Tek Tıkla Başlatma & Web YKİ Kontrol Merkezi

### Ön Gereksinimler (Tek Seferlik)
- **Windows:**
  1. [Docker Desktop](https://www.docker.com/products/docker-desktop/) kurup açın *(3B Gazebo GUI için Settings → Resources → WSL Integration altından Ubuntu'yu etkinleştirin)*.
  2. **`uv`** (Python 3.12 ve Web YKİ paketlerini otomatik yöneten hafif araç) kurmak için PowerShell'de tek satır çalıştırın:
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
- **Linux / NVIDIA Jetson:**
  1. Docker Engine + Docker Compose eklentisi kurulu olsun.
  2. `uv` kurulumu:
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```

### Başlatma
1. **Windows:** Depo kökündeki **[Baslat_Savasan_IHA.bat](Baslat_Savasan_IHA.bat)** dosyasına **çift tıklayın**. İlk çalıştırmada Docker imajlarını otomatik kurar (~10–15 dk, sadece 1 kez) ve tarayıcıda `http://127.0.0.1:8080` Web YKİ ekranını açar.
2. **Linux / NVIDIA Jetson:**
   ```bash
   ./start.sh
   ```
3. **Web YKİ Üst Kontrol Merkezi (`http://127.0.0.1:8080`) Butonları:**
   - **Rakip Seçici (`2 / 4 / 6 / 8 Rakip` = `3 / 5 / 7 / 9 İHA`):** Tüm rakipler ayrı dikey irtifa katmanlarında (`64 m` – `142 m`) gerçek ArduPlane SITL olarak bağımsız uçar.
   - **⚡ Hızlı (Headless):** Harici GPU olmayan bilgisayarlarda önerilir — yüksek FPS ile çalışır, canlı burun kamerası HUD ve taktik harita Web YKİ'de akar.
   - **▶ 3B Gazebo (GUI):** NVIDIA GPU'lu bilgisayarlarda canlı 3B Gazebo penceresini açar (`⏹ Sim Kapat` ile kapatılır).
   - **🎯 Yarışma Başlat (`--mode competition`, varsayılan):** Kendi uçağımız kalkar ve siz komut verene kadar sürekli rakipleri avlayıp `+500` kilitlenme toplar; **asla kendi kafasına QR dalışı yapmaz.**
   - **Operatör Komutları:** Yarışma sırasında **`KAMİKAZE DALIŞ`** butonuna bastığınız anda `>= 100 m` irtifadan dik dalışla QR okuyup (`+300`) güvenle toparlanır ve **otomatik olarak yeniden kesintisiz `PURSUIT` avına döner.** İstediğiniz anda **`DEVRİYE`**, **`OTONOM İNİŞ`** veya **`ACİL RTL`** verebilirsiniz.
   - **🎬 Otomatik Demo (`--mode demo`):** Kalkış → Kilitlenme → Hedef Değişimi → QR Dalışı → Otonom İniş sırasını tek tuşla oynatır.
   - **🎥 Son MP4 & 📜 Canlı Loglar:** Kaydedilen `640×480 @ 20 FPS` hakem MP4 videolarını doğrudan arayüzde izleyip indirebilir, canlı terminal loglarını takip edebilirsiniz.

---

## Donanım Uyumluluğu & Gerçek Uçağa Geçiş

- **Otomatik GPU / CPU Algılama:** Windows NVIDIA bilgisayarlarda `docker-compose.wsl-nvidia.yml` (`/dev/dxg` + D3D12 + CUDA), Linux/Jetson sistemlerde `docker-compose.nvidia.yml` otomatik devreye girer; harici GPU yoksa **Hızlı (Headless)** modda sorunsuz çalışır.
- **Gerçek Yarışma YOLO Desteği (`src/vision/detector.py`):** `HybridDetector`, eğitilmiş YOLOv8/v11 modellerini `.engine` (TensorRT), `.onnx` (`TensorRT -> CUDA -> OpenVINO -> CPU`) veya `.xml` (OpenVINO) formatlarında doğrudan çalıştırır; gerçek sahada renk bağımlılığı olmadan şekil üzerinden tespit + 3B→2B telemetri doğrulaması yapar:
  ```bash
  python3 src/mission_runner.py --mode competition --rivals 4 --detector auto --model-path /models/uav_yolo.onnx
  ```

---

## Geliştiriciler İçin Komutlar & Testler

- **Headless / GUI Başlatma (PowerShell):**
  ```powershell
  .\scripts\start_sim.ps1 -Headless -Rivals 4   # 2, 4, 6 veya 8 rakip
  .\scripts\start_sim.ps1 -Rivals 4             # 3B Gazebo GUI ile
  .\scripts\stop_sim.ps1
  ```
- **Statik Analiz & Birim Test Paketi (`ruff` + `pytest`):**
  ```powershell
  uv run --python 3.12 --with ruff ruff check --select F,E9,B src mock_server sim/scripts
  uv run --python 3.12 --with fastapi --with "uvicorn[standard]" --with websockets --with pydantic --with httpx --with pytest --with pymavlink --with opencv-contrib-python-headless --with numpy `
    python -m pytest -v mock_server/tests/test_mock_server.py src/tests/test_flight_core.py src/tests/test_guidance_autonomy.py src/tests/test_vision_pipeline.py src/tests/test_gcs_server.py src/tests/test_mission_runner.py src/tests/test_particle_filter.py
  ```

---

## Doğrulanan Test ve Canlı Simülasyon Sonuçları

- **Statik Analiz (`ruff --select F,E9,B`):** Proje genelinde **`0` hata**.
- **Birim & Regresyon Testleri (`pytest`):** **`38 / 38 PASS`** (`mock_server`, `flight_core`, `guidance_autonomy`, `particle_filter`, `vision_pipeline`, `gcs_server`, `mission_runner`).
- **5 İHA Canlı Tam Yarışma Sortisi (`--mode competition --rivals 4`, Headless, Sıfır Ezber):**
  - **Otonom Kalkış (`+50`):** `69.0 m` irtifa.
  - **2 Farklı Rakibe Otonom Kilitlenme (`+1000`):** Takım #5 (`4.186 s`, `+500`) → otomatik kara liste değişimi → Takım #3 (`4.161 s`, `+500`).
  - **3B→2B Projeksiyon Kapısı:** **`2,570` sahte tespit karesi** elendi, **`0` yanlış kilit cezası**.
  - **Kamikaze QR Dalışı (`+300`, 1. Dalışta):** `114.0 m` başlangıç (`max 117.1 m`), `TEKNOFEST2026_SIHA_KAMIKAZE_01` QR kodu **`19.0 m`** irtifada `A_V` içinde okundu, güvenli toparlanma sonrası otomatik `COMPETITION_PURSUIT` moduna döndü.
  - **Otonom Pist İnişi (`+100`):** `0.00 m` irtifa, `3.96 m/s` yer hızı, pist merkez hattında (`HDG 0.06°`), `armed = False`, kalan batarya `%23`.
  - **Toplam Skor & Ceza:** **`1450.0` puan**, **`0.0` ceza**, **`0.0 s` HSS ihlali** (`min_hss_clearance = 67.1 m`), **`geofence_penalized = False`**, **`%93.4` otonom uçuş oranı**, `9,836` karelik `640×480 @ 20 FPS` MP4 kayıt.
- **9 İHA Canlı Çoklu-SITL Duman Testi (`RIVAL_COUNT=8`, Headless):** 9 bağımsız ArduPlane SITL eşzamanlı çevrimiçi (`active_teams=[1..9]`), canlı kamera (`HTTP 200`) ve 8 rakip 20 Hz Parçacık Filtresi ile aktif takipte (`pf_rivals=8`).
