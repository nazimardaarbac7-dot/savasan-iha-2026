# TEKNOFEST 2026 Savaşan İHA — Otonom Yazılım & 3B Simülasyon Paketi Özeti

TEKNOFEST Savaşan İHA (v1.4) şartnamesine uygun olarak **uçtan uca otonom uçuş, görüntü işleme, güdüm, 20 Hz Fiziksel Parçacık Filtresi, hakem simülasyonu ve Web Yer Kontrol İstasyonu (YKİ)** sistemimizi tek bir taşınabilir paket hâlinde kurup canlı testlerle doğruladık.

---

## 1. Ezber Yok — Gerçek Zamanlı ve Bağımsız Otonomi
- Simülasyondaki her uçak (**1 kendi uçağımız + seçilebilir 2 / 4 / 6 / 8 rakip = toplam 3 / 5 / 7 / 9 uçak**) ayrı bir gerçek **ArduPlane 4.6 SITL** otopilotu ile bağımsız uçar.
- Kendi İHA'mız rakiplerin rotasını önceden bilmez; yalnızca hakem sunucusunun `1 Hz` anlık konum yayınını ve **tek sabit burun kamerasını** (`640×480`) kullanarak tüm kararları gerçek zamanlı üretir.
- Çoklu rakip modlarında (`2 / 4 / 6 / 8 Rakip`) tüm rakipler birbirinden ayrı dikey irtifa katmanlarında (`64 m` – `142 m`, en az `10 m` dikey ayrım) ve HSS-dışı sektörlerde uçar.

---

## 2. Geliştirilen Temel Modüller
- **3B Fizik & Çoklu İHA Arenası (Gazebo Harmonic):** Siirt Havalimanı referanslı uçuş sahası, `3 İHA` (`savasan_arena.sdf`), `5 İHA` (`savasan_arena_5uav.sdf`), `7 İHA` (`savasan_arena_7uav.sdf`) ve `9 İHA` (`savasan_arena_9uav.sdf`) dünya modelleri, 45° eğimli duvarlı `2m × 2m` QR Kamikaze hedefi ve gerçekçi rüzgâr/uçuş dinamiği.
- **TEKNOFEST Hakem Simülasyon Sunucusu (`mock_server`):** Resmi yarışma API'si ile uyumlu `1 Hz` telemetri alışverişi, ay geçişi güvenli sunucu saat senkronizasyonu, `+500` kilitlenme, `+300` Kamikaze QR, `+50` otonom kalkış, `+100` otonom iniş, HSS ve Geofence ceza puanlama motoru.
- **1 Hz → 20 Hz Fiziksel Parçacık Filtresi (`src/guidance/particle_filter.py`):** Hakem sunucusundan `1 Hz` gelen rakip konumlarını, sabit kanat koordineli dönüş kinematiği ($\dot{\psi} = \frac{g \tan\phi}{\max(V, V_{\min})}$, $|\phi| \le 45^\circ$), Ornstein-Uhlenbeck yatış dinamiği, düşük varyanslı sistematik yeniden örnekleme ve dairesel yönelim ortalamasıyla `20 Hz`’e çıkaran vektörize saf-NumPy takipçi. Keskin `30°` dönüşte doğrusal ötelemeye göre **%61.5 daha düşük konum hatası** (`0.52 m` vs `1.35 m`), **%67.3 daha düşük yönelim hatası** (`3.54°` vs `10.84°`) ve 10 İHA × 400 parçacıkta **`1.53 ms/adım`** hız sağlar.
- **Otonom Kalkış, HSS-Güvenli 3 Bacaklı İniş & Hava Sahası Güvenliği:** Pistten tam otonom kalkış, aktif HSS bölgelerinin etrafından **Dubins** dolanmalı 3 bacaklı otonom pist inişi, uçuş sırasında `3 s`’de bir güncellenen dinamik HSS silindirlerinden güvenlik bariyeri ile otomatik kaçınma ve uçuş sınırı (Geofence) koruması.
- **Hava-Hava Güdüm, Hedef Seçimi & Kuyruk Kaçışı:** En avantajlı rakibi seçen ve kilitlendiği uçağı sunucu onayıyla kara listeye alıp sıradakine geçen hedef seçici, 20 Hz hedef ivme kestirimli 3B **APN (Augmented Proportional Navigation)** önleme güdümü ve arkamıza geçen rakipten (devriye modunda dahi aktif kalan) otomatik kaçış (`TailEvasion`).
- **Öncelikli Davranış Ağacı (Behavior Tree):** `Acil RTL > HSS/Geofence Güvenliği > Kuyruk Kaçışı > Görsel Kilit (IBVS) > Kamikaze QR > Hava-Hava Takip > Otonom İniş > Devriye` sırasıyla deterministik karar mimarisi.
- **Görüntü İşleme, Takip & Kilitlenme (`+500` puan):** Kamera hareketini telafi eden **BoT-SORT (CMC)** takipçi, hedef değişiminde türev sıçramasını engelleyen **IBVS** görsel servo yaklaşma, burun görüş konisi bazlı 3B geometrik rakip eşleştirme (`associate_visual_target_to_rival`) ve şartname kurallarına tam uyumlu `A_V / A_H` (`>= 4.0 sn` kesintisiz, `<= 200 ms` boşluk toleransı, `>= %5` hedef boyutu, `#FF0000` kilit çerçevesi) kilitlenme motoru.
- **Operatör Kontrollü Kamikaze QR Dalışı (`+300` puan):**
  - Yarışma modunda (`--mode competition`) uçak kalktıktan sonra sürekli kilitlenme avlar; **asla kendi kafasına QR dalışına geçmez.**
  - YKİ'den **`KAMİKAZE DALIŞ`** butonuna basıldığı anda `>= 100 m` irtifaya tırmanır, dik dalışla `WeChatQRCode` üzerinden QR'ı okur, kanat-düz tam gaz toparlanma (`PULL_UP`, güvenli çıkış tabanı `17.5 m`) sonrası **otomatik olarak yeniden kesintisiz kilit avına döner.**
- **Hakem Değerlendirme Videosu:** Kenar boşluksuz `640×480 @ 20 FPS`, her uçuşta zaman damgalı (`competition_match_eval_YYYYMMDD_HHMMSS.mp4`) MP4 kaydı, sağ üstte milisaniyeli sunucu saati, `A_V` alanı ve kilitlenme anında `#FF0000` `A_H` çerçevesi.
- **Modern Web YKİ & Tek Tık Kontrol Merkezi (`http://127.0.0.1:8080`):**
  - Uydu haritası üzerinde canlı tüm İHA'lar (`T1` + `R2..R9`), çift yönlü açılıp kapatılabilen HSS bölgeleri, uçuş sınırı ve QR hedefi.
  - Sürüklenerek yanlardan/alttan boyutlandırılabilen ve tam ekran (`⛶ Büyüt`) açılabilen canlı burun kamerası HUD akışı, yapay ufuk, anlık puan tablosu ve hakem olay kaydı.
  - Komut satırına gerek kalmadan arayüzden: **2 / 4 / 6 / 8 Rakip seçimi**, **Hızlı (Headless)** veya **3B Gazebo (GUI)** başlatma, **Yarışma Başlat**, **Otomatik Demo**, **Kamikaze Dalış**, **Devriye**, **Otonom İniş**, **Acil RTL**, **Son MP4 izleme/indirme** ve **Canlı Loglar**.

---

## 3. Evrensel Donanım Uyumluluğu & Gerçek Uçağa Geçiş
- **NVIDIA GPU (Windows WSLg D3D12 + Linux) ve CPU Desteği:** Sistem açılışta donanımı otomatik algılar. Windows NVIDIA bilgisayarlarda `docker/docker-compose.wsl-nvidia.yml` (`/dev/dxg` + D3D12 + CUDA), Linux/Jetson sistemlerde `docker/docker-compose.nvidia.yml` otomatik devreye girer; harici GPU olmayan bilgisayarlarda **Hızlı (Headless)** modda kasmadan yüksek FPS ile çalışır.
- **Gerçek Uçağa (Jetson Orin / Saha Bilgisayarı) Hazır Mimari:** Algılayıcı katmanı `ONNX (TensorRT -> CUDA -> OpenVINO -> CPU)`, `TensorRT (.engine)` ve `OpenVINO (.xml)` modellerini doğrudan destekler; saha uçuşunda sadece eğitilmiş YOLO model dosyasını (`--model-path`) ve uçuş kontrolcüsü seri/MAVLink bağlantısını (`--mavlink-url`) vermek yeterlidir.

---

## 4. Jüri & Teknik Kontrol Soru-Cevap (Gerçek Yarışma Uyumluluğu)

- **Soru: “Gerçek yarışmada rakip İHA’lar belirli/sabit renklerde olmayacak; sisteminiz renk üzerinden mi tespit yapıyor?”**
  - **Cevap:** Yazılımımız tek tip renk dedektörüne bağımlı değildir; `src/vision/detector.py` içindeki **`HybridDetector`** mimarisi gerçek uçuşta NVIDIA Jetson/GPU üzerinde **TensorRT (`.engine`)**, **ONNX Runtime (`.onnx`)** veya **OpenVINO (`.xml`)** ile çalışan **YOLOv8/v11** modelini koşacak şekilde hazırlandı — yani gerçek yarışmada algılama **renkten tamamen bağımsız** olarak şekil/görüntü üzerinden yapılır. Simülasyonda gördüğünüz renk tabanlı `gazebo_pixel` katmanı yalnızca 3B Gazebo simülasyonunda model ağırlığı gerektirmeden hızlı SITL ve otonom güdüm testi yapabilmek için kullandığımız simülasyon adaptörüdür. Hangi rakibin hangi takım numarası olduğu ise renkten değil, **20 Hz Fiziksel Parçacık Filtresi + 3B kamera bakış açısı eşleştirmesiyle** (`associate_visual_target_to_rival`) geometrik olarak belirlenir.

---

## 5. Doğrulanan Test ve Simülasyon Sonuçları
- **Statik Analiz (`ruff --select F,E9,B`):** Proje genelinde **`0` hata** (`All checks passed!`).
- **Otomatik Birim & Regresyon Testleri (`pytest`):** **37 / 37 PASS** (`2.66 s` — hakem sunucusu, uçuş çekirdeği, güdüm/otonomi, 20 Hz Parçacık Filtresi, görüntü işleme, YKİ sunucusu ve görev orkestratörü).
- **Tam Otonom Demo Sortisi (`--mode demo`):** Kalkış (`70.4 m`) → Otonom Kilitlenme (`+500`, `4.164 sn`) → Kara Liste Hedef Değişimi → `113.5 m` Kamikaze QR (`+300`) → Otonom Pist İnişi (`0.00 m`, motor kapalı) — **`800.0` puan**, **`0.0 sn` HSS ihlali**, **`0` geofence cezası**, **`%95.7` otonom uçuş oranı**, `5790` karelik `640×480 @ 20 FPS` MP4 kayıt.
- **5 İHA Canlı Operatör Kontrollü Yarışma Testi (`--mode competition --rivals 4`, Headless):** 5 gerçek ArduPlane SITL aynı anda havada iken operatör **`KAMİKAZE`** komutuyla `113.1 m` irtifadan dalış yapılıp `TEKNOFEST2026_SIHA_KAMIKAZE_01` QR (`+300`) okundu, `min_alt = 9.8 m -> 55.4 m` ile güvenle toparlanıp otomatik olarak kilit avına (`COMPETITION_PURSUIT`) dönüldü (`0.0 sn` HSS ihlali, `0` geofence cezası, tarayıcıda `0` konsol/HTTP hatası).
- **9 İHA Canlı Çoklu-SITL Duman Testi (`RIVAL_COUNT=8`, Headless):** 9 gerçek ArduPlane SITL aynı anda çevrimiçi (`active_teams=[1..9]`), canlı burun kamerası akışı (`640×480`, `HTTP 200`) ve 8 rakibin tamamı 20 Hz Fiziksel Parçacık Filtresi ile takip ediliyor (`pf_rivals=8`).

---

## 6. Takım Arkadaşlarının Bilgisayarında Kurulum & Çalıştırma
1. **Ön Gereksinimler:**
   - **Windows:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) (3B Gazebo penceresi için **Settings → Resources → WSL Integration** altından Ubuntu etkinleştirilmiş olarak) ve `uv` (`USB_PAKETI\kurulum_dosyalari\uv.exe` ile çevrimdışı gelir).
   - **Linux / Jetson:** Docker Engine + Docker Compose eklentisi + Python `uv`.
2. **Projeyi İndir / USB’den Güncelle:**
   - İlk kurulumda `USB_PAKETI` içindeki `1_KURULUM_BASLAT.bat` çalıştırılır (hazır `1.21 GB` Docker imajını çevrimdışı yükler).
   - Sonraki kod güncellemelerinde yalnızca **`1.31 MB`** boyutundaki `savasan_iha` klasörünü kopyalayıp üzerine yazmak yeterlidir.
3. **Tek Tıkla Başlat:**
   - **Windows:** `2_UYGULAMAYI_BASLAT.bat` (veya `savasan_iha\Baslat_Savasan_IHA.bat`) dosyasına çift tıklayın.
   - **Linux / Jetson:** `./start.sh` çalıştırın.
   - Tarayıcıda otomatik olarak **`http://127.0.0.1:8080`** Web YKİ ekranı açılır.
4. **Uçuşu Başlat:**
   - Üst bardan **`2 / 4 / 6 / 8 Rakip`** seçin → Harici GPU yoksa **`⚡ Hızlı (Headless)`** (NVIDIA GPU varsa **`▶ 3B Gazebo (GUI)`** de seçilebilir) → **`🎯 Yarışma Başlat`** butonuna basın.
