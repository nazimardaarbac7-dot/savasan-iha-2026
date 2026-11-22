# TEKNOFEST 2026 Savaşan İHA — Otonom Yazılım & 3B Simülasyon Paketi Özeti

TEKNOFEST Savaşan İHA (v1.4) şartnamesine uygun olarak **uçtan uca otonom uçuş, görüntü işleme, güdüm, hakem simülasyonu ve Web Yer Kontrol İstasyonu (YKİ)** sistemimizi tek bir taşınabilir paket hâlinde kurup canlı testlerle doğruladık.

---

## 1. Ezber Yok — Gerçek Zamanlı ve Bağımsız Otonomi
- Simülasyondaki her uçak (**1 kendi uçağımız + seçilebilir 2 veya 4 rakip = toplam 3 veya 5 uçak**) ayrı bir gerçek **ArduPlane 4.6 SITL** otopilotu ile bağımsız uçar.
- Kendi İHA'mız rakiplerin rotasını önceden bilmez; yalnızca hakem sunucusunun `1 Hz` anlık konum yayınını ve **tek sabit burun kamerasını** (`640×480`) kullanarak tüm kararları gerçek zamanlı üretir.

---

## 2. Geliştirilen Temel Modüller
- **3B Fizik & Çoklu İHA Arenası (Gazebo Harmonic):** Siirt Havalimanı referanslı uçuş sahası, `3 İHA` (`savasan_arena.sdf`) ve `5 İHA` (`savasan_arena_5uav.sdf`) dünya modelleri, 45° eğimli duvarlı `2m × 2m` QR Kamikaze hedefi ve gerçekçi rüzgâr/uçuş dinamiği.
- **TEKNOFEST Hakem Simülasyon Sunucusu (`mock_server`):** Resmi yarışma API'si ile uyumlu `1 Hz` telemetri alışverişi, sunucu saat senkronizasyonu, `+500` kilitlenme, `+300` Kamikaze QR, HSS ve Geofence ceza puanlama motoru.
- **Otonom Kalkış, 3 Bacaklı İniş & Hava Sahası Güvenliği:** Pistten tam otonom kalkış, pist merkez hattına 3 bacaklı otonom iniş, aktif HSS (Hava Savunma Sistemi) silindirlerinden **Dubins + güvenlik bariyeri** ile otomatik kaçınma ve uçuş sınırı (Geofence) koruması.
- **Hava-Hava Güdüm, Hedef Seçimi & Kuyruk Kaçışı:** En avantajlı rakibi seçen ve kilitlendiği uçağı kara listeye alıp sıradakine geçen hedef seçici, 3B **APN (Augmented Proportional Navigation)** önleme güdümü ve arkamıza geçen rakipten otomatik kaçış (`TailEvasion`).
- **Öncelikli Davranış Ağacı (Behavior Tree):** `Acil RTL > HSS/Geofence Güvenliği > Kuyruk Kaçışı > Görsel Kilit (IBVS) > Kamikaze QR > Hava-Hava Takip > Otonom İniş > Devriye` sırasıyla deterministik karar mimarisi.
- **Görüntü İşleme, Takip & Kilitlenme (`+500` puan):** Kamera hareketini telafi eden **BoT-SORT (CMC)** takipçi, **IBVS** görsel servo yaklaşma ve şartname kurallarına tam uyumlu `A_V / A_H` (`>= 4.0 sn` kesintisiz, `<= 200 ms` boşluk toleransı, `>= %5` hedef boyutu, `#FF0000` kilit çerçevesi) kilitlenme motoru.
- **Operatör Kontrollü Kamikaze QR Dalışı (`+300` puan):**
  - Yarışma modunda (`--mode competition`) uçak kalktıktan sonra sürekli kilitlenme avlar; **asla kendi kafasına QR dalışına geçmez.**
  - YKİ'den **`KAMİKAZE DALIŞ`** butonuna basıldığı anda `>= 100 m` irtifaya tırmanır, dik dalışla `WeChatQRCode` üzerinden QR'ı okur, kanat-düz tam gaz toparlanma (`PULL_UP`) sonrası **otomatik olarak yeniden kesintisiz kilit avına döner.**
- **Hakem Değerlendirme Videosu:** Kenar boşluksuz `640×480 @ 20 FPS` MP4 kaydı, sağ üstte milisaniyeli sunucu saati, `A_V` alanı ve kilitlenme anında `#FF0000` `A_H` çerçevesi.
- **Modern Web YKİ & Tek Tık Kontrol Merkezi (`http://127.0.0.1:8080`):**
  - Uydu haritası üzerinde canlı tüm İHA'lar, HSS bölgeleri, uçuş sınırı ve QR hedefi.
  - Canlı burun kamerası HUD akışı, yapay ufuk, anlık puan tablosu ve hakem olay kaydı.
  - Komut satırına gerek kalmadan arayüzden: **2/4 Rakip seçimi**, **Hızlı (Headless)** veya **3B Gazebo (GUI)** başlatma, **Yarışma Başlat**, **Otomatik Demo**, **Kamikaze Dalış**, **Otonom İniş**, **Acil RTL**, **Son MP4 izleme/indirme** ve **Canlı Loglar**.

---

## 3. Evrensel Donanım Uyumluluğu & Gerçek Uçağa Geçiş
- **NVIDIA GPU + Intel / AMD Desteği:** Sistem açılışta donanımı otomatik algılar. NVIDIA GPU bulunan bilgisayarlarda donanım OpenGL ve CUDA/TensorRT hızlandırması (`docker/docker-compose.nvidia.yml`) otomatik devreye girer; harici GPU olmayan bilgisayarlarda **Hızlı (Headless)** modda kasmadan yüksek FPS ile çalışır.
- **Gerçek Uçağa (Jetson Orin / Saha Bilgisayarı) Hazır Mimari:** Algılayıcı katmanı `ONNX (TensorRT -> CUDA -> OpenVINO -> CPU)`, `TensorRT (.engine)` ve `OpenVINO (.xml)` modellerini doğrudan destekler; saha uçuşunda sadece eğitilmiş YOLO model dosyasını (`--model-path`) ve uçuş kontrolcüsü seri/MAVLink bağlantısını (`--mavlink-url`) vermek yeterlidir.

---

## 4. Doğrulanan Test ve Simülasyon Sonuçları
- **Otomatik Birim Testleri (`pytest`):** **30 / 30 PASS** (hakem sunucusu, uçuş çekirdeği, güdüm/otonomi, görüntü işleme, YKİ sunucusu ve görev orkestratörü).
- **Tam Otonom Demo Sortisi (`--mode demo`):** Kalkış (`70.4 m`) → Otonom Kilitlenme (`+500`, `4.164 sn`) → Kara Liste Hedef Değişimi → `113.5 m` Kamikaze QR (`+300`) → Otonom Pist İnişi (`0.00 m`, motor kapalı) — **`800.0` puan**, **`0.0 sn` HSS ihlali**, **`0` geofence cezası**, **`%95.7` otonom uçuş oranı**, `5790` karelik `640×480 @ 20 FPS` MP4 kayıt.
- **5 İHA Canlı Operatör Kontrollü Yarışma Testi (`--mode competition --rivals 4`, Headless):** 5 gerçek ArduPlane SITL aynı anda havada (`11.3–13.5 FPS` kamera akışı) iken operatör **`KAMİKAZE`** komutuyla `113.1 m` irtifadan dalış yapılıp `TEKNOFEST2026_SIHA_KAMIKAZE_01` QR (`+300`) okundu, `min_alt = 9.8 m -> 55.4 m` ile güvenle toparlanıp otomatik olarak kilit avına (`COMPETITION_PURSUIT`) dönüldü (`0.0 sn` HSS ihlali, `0` geofence cezası, tarayıcıda `0` konsol/HTTP hatası).

---

## 5. Takım Arkadaşlarının Bilgisayarında Kurulum & Çalıştırma
1. **Ön Gereksinimler:**
   - **Windows:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) (WSL2 / Ubuntu-24.04 arka ucu ile) ve `uv` (`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`).
   - **Linux / Jetson:** Docker Engine + Docker Compose eklentisi + Python `uv`.
2. **Projeyi İndir:**
   ```bash
   git clone <REPO_URL>
   cd savasan_iha
   ```
3. **Tek Tıkla Başlat:**
   - **Windows:** `Baslat_Savasan_IHA.bat` dosyasına çift tıklayın.
   - **Linux / Jetson:** `./start.sh` çalıştırın.
   - İlk seferde Docker simülasyon imajlarını otomatik derler (bir defaya mahsus) ve tarayıcıda **`http://127.0.0.1:8080`** Web YKİ ekranını açar.
4. **Uçuşu Başlat:**
   - Üst bardan **`2 Rakip` veya `4 Rakip`** seçin → Harici GPU yoksa **`⚡ Hızlı (Headless)`** (NVIDIA GPU varsa **`▶ 3B Gazebo (GUI)`** de seçilebilir) → **`🎯 Yarışma Başlat`** butonuna basın.
