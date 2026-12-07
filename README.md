# hand_tracking

Webcam ile gerçek zamanlı el takibi ve görsel efektler (OpenCV + MediaPipe Tasks API).

## Kurulum

```bash
pip install -r requirements.txt
```

İlk çalıştırmada `hand_landmarker.task` modeli (~7 MB) otomatik olarak script klasörüne indirilir.

## Çalıştırma

```bash
python main.py
```

Tüm efektler tek uygulamada; modlar arasında `1`–`5` tuşlarıyla geçilir.

| Mod | Ad | Açıklama |
|---|---|---|
| `1` | Işın | İki el arasında parlayan ışınlar, el iskeleti ve parmak ışınları |
| `2` | İskelet | Renk geçişli parlayan el iskeleti |
| `3` | Parlama | İskelet + parmak uçları arası ağ + çimdik köprüsü (varsayılan) |
| `4` | Parçacık | Parmak uçlarından saçılan parçacıklar |
| `5` | İz | Parmak uçları ekranda sönümlenen iz bırakır |

| Dosya | Açıklama |
|---|---|
| `main.py` | Birleşik uygulama (efektler, çizim, HUD, komut satırı) |
| `hand_common.py` | Ortak yardımcılar (model indirme, kamera, jest tespiti, FPS) |

## Jestler

Jestler her modda çalışır, `G` tuşuyla kapatılabilir.

- **Tek işaret parmağı** → havada yazı/çizim (hıza duyarlı fırça, varsayılan 15 sn sonra solar)
- **İşaret + orta parmak (V işareti)** → kalem kalkık: imleç hareket eder ama çizmez. Harfler/kelimeler arasında boşluk bırakmak için kullanılır.
- **Yumruk** → silgi
- **Diğer** → seçili efekt modu

## Klavye

| Tuş | İşlev |
|---|---|
| `1`–`5` | Efekt modu |
| `R` | Renk paletini değiştir |
| `T` | Parmak izini aç/kapa |
| `G` | Jestle çizim/silgiyi aç/kapa |
| `H` | Bilgi panelini (HUD) gizle/göster |
| `C` | Çizimi temizle |
| `S` | Ekran görüntüsü kaydet (`cizim_*.png`, HUD olmadan) |
| `V` | Video kaydını başlat/durdur (`kayit_*.mp4`, HUD olmadan) |
| `Q` / `ESC` | Çıkış |

## Komut satırı ayarları

```bash
python main.py --help
python main.py --mode 1 --camera 1 --width 960 --height 540
python main.py --camera video.mp4 --no-mirror
python main.py --record          # açılışta video kaydına başla
```

| Argüman | Varsayılan | Açıklama |
|---|---|---|
| `--camera` | `0` | Kamera numarası ya da video dosyası yolu |
| `--width` / `--height` | `1280` / `720` | Görüntü çözünürlüğü (düşük donanımda `960 540` deneyin) |
| `--fps` | `60` | İstenen kamera FPS'i |
| `--no-mirror` | kapalı | Görüntüyü aynalama |
| `--hands` | `2` | Aynı anda takip edilecek el sayısı (1–4) |
| `--det-conf` / `--track-conf` | `0.65` / `0.55` | Algılama / takip güven eşiği (0–1) |
| `--mode` | `3` | Başlangıç modu (1–5) |
| `--palette` | `Neon` | Başlangıç paleti: `Neon`, `Ates`, `Matrix`, `Plazma` |
| `--draw-life` | `15` | Çizimlerin ekranda kalma süresi (sn) |
| `--no-draw` / `--no-trail` / `--no-hud` | kapalı | Çizimi / parmak izini / HUD'u kapalı başlat |
| `--save-dir` | script klasörü | Ekran görüntüsü (`S`) ve video (`V`) kayıt klasörü |
| `--record` | kapalı | Video kaydı açık başlasın |
| `--no-thread` | kapalı | Kamera/takibi ana iş parçacığında çalıştır (hata ayıklama için) |

## Yapılan iyileştirmeler

### Akıcılık, kalem kaldırma ve video kaydı (v3)
- **Arka planda görüntü hattı:** Kamera okuma ve el takibi ayrı bir iş parçacığında çalışıyor; ana iş parçacığı bir kareyi çizerken sonraki kare işleniyor. Her kare kendi el verisiyle geldiği için efektler kaymıyor. Testte (15 ms takip süresiyle) işlenen kare hızı ~22 FPS'ten ~48 FPS'e çıktı. Hatalar ana iş parçacığına iletiliyor; `--no-thread` ile eski davranışa dönülebiliyor.
- **Kalem kaldırma jesti:** V işareti (işaret + orta parmak) imleci çizmeden hareket ettiriyor; tekrar tek parmağa geçince yeni çizgi kopuk başlıyor. Artık harfler ve kelimeler birbirine bağlanmadan yazılabiliyor.
- **Video kaydı:** `V` tuşu ya da `--record` ile HUD'suz MP4 kaydı. İşlenen FPS dalgalansa da kareler zamana göre tekrarlanıp atlandığı için video gerçek hızda oynuyor. Kayıt sırasında ekranda yanıp sönen `REC` sayacı görünüyor; uygulama kapanırken kayıt otomatik kapatılıyor.

### Birleşik uygulama ve komut satırı (v2)
- Üç ayrı script (`hand_tracking_like_starwars.py`, `hand_tracking_effects_cont.py`, `hand_tracking_effects_maybetter.py`) tek bir `main.py` altında birleştirildi. Her birinin efektleri artık 1–5 arasındaki modlardan biri; eski dosyalar git geçmişinde duruyor.
- Havada yazı/silgi artık her modda çalışıyor (önceden yalnızca iki scriptte vardı) ve `G` ile kapatılabiliyor. Fırça, `maybetter`'daki yumuşatmalı ve hıza duyarlı kalınlığı kullanıyor.
- Işın modunda (1) yazı yazan el ışınlara katılmıyor; iki el de efekt jestindeyse ışınlar çiziliyor.
- Jest adları (Fist, Peace, Rock…) HUD'da her modda gösteriliyor.
- Komut satırı ayarları eklendi: kamera/video dosyası, çözünürlük, FPS, ayna, el sayısı, güven eşikleri, başlangıç modu/paleti, çizim süresi, kayıt klasörü. Hatalı değerler açık bir mesajla reddediliyor.
- `H` ile HUD gizleme eklendi; parmak izleri kararmak yerine parlayarak sönüyor; aynı saniyede yapılan kayıtlar birbirinin üstüne yazılmıyor.


### İlk sürüm iyileştirmeleri

#### Tüm scriptler (ortak `hand_common.py` modülü)
- **Model indirme:** Model artık çalışma klasörüne değil, script klasörüne iniyor. İndirme yarıda kalırsa bozuk dosya bırakmıyor (`.part` dosyası), hata açıkça yazılıyor.
- **Kamera kontrolü:** Kamera açılamazsa program sessizce kapanmak yerine anlaşılır bir hata veriyor. Windows'ta daha hızlı açılan DirectShow ve MJPG kullanılıyor.
- **Zaman damgası:** MediaPipe'a giden zaman damgası her karede kesin olarak artıyor. Eskiden `time.time()` (programı çökertebiliyordu) ya da sahte `+=30` kullanılıyordu.
- **El kimliği:** Eller sıra numarasıyla değil sağ/sol etiketiyle takip ediliyor. İki el yer değiştirince çizgiler artık öbür ele atlamıyor.
- **Parmak tespiti:** Y koordinatı yerine bileğe olan mesafelere bakılıyor, el eğikken de çalışıyor. Baş parmağın hep "açık" görünmesi düzeltildi.
- **Jest titremesi:** Son 5 karenin çoğunluk oyu kullanılıyor.
- **Yazı:** OpenCV fontları Türkçe karakter çizemediği için ekranda `??` çıkıyordu; metinler otomatik ASCII'ye çevriliyor.
- **Kapanış:** Pencere X ile kapatılınca program da kapanıyor; kamera ve model her durumda (`try/finally`) düzgün bırakılıyor.
- Kod tekrarı kaldırıldı, kullanılmayan import ve değişkenler temizlendi.

#### `hand_tracking_effects_maybetter.py`
- Dosya adındaki yazım hatası düzeltildi (`hand_tracikg_...` → `hand_tracking_...`).
- **Renk hatası:** Çizim renkleri ters çıkıyordu (BGR/RGB karışması), düzeltildi.
- **Mod 3:** İz katmanı el ekrandayken hiç sönmüyor ve ekranı dolduruyordu, artık her karede sönüyor.
- **Mod 2:** Mod 1 ile birebir aynıydı; parmak uçları arası ağ ve parçacıklar eklendi.
- **Parçacıklar:** Kararmak yerine küçülerek kayboluyor (kameranın üstünde siyah nokta bırakmıyor), sayıya üst sınır kondu, hafif yerçekimi eklendi.
- **Performans:** Maske ve sönümleme işlemleri OpenCV'ye taşındı; çizim süresi ~12 FPS'ten ~40 FPS'e çıktı.
- `S` ile kaydetme, bildirimler ve tuş yardımı eklendi; takip kopunca ekran boyu çizgi çekilmesi engellendi.

#### `hand_tracking_effects_cont.py`
- **Performans:** Her çizgi parçası ve her parlama için tam ekran yeni görüntü oluşturuluyordu; çizim uzadıkça FPS hızla düşüyordu. Artık tüm parlamalar tek katmanda çizilip karede bir kez (yarı çözünürlükte) bulanıklaştırılıyor.
- **Hayalet çizgiler:** Kaybolan el yeniden görününce eski yerinden çizgi/iz çekiyordu, düzeltildi.
- İzlerin iki kez çizilip birikmesi (gölgelenme) kaldırıldı.
- Silgi animasyonu her karede yeniden eklenmiyor (sınırlandı).
- `T` ile iz aç/kapa eklendi; `S` ile kaydedilen görüntüde artık bilgi paneli yok.

#### `hand_tracking_like_starwars.py`
- **Performans:** El başına ~50 ayrı bulanıklaştırma yerine karede tek bir (yarı çözünürlükte) bulanıklaştırma.
- Ellerin sırası sabit; ışın renkleri kareden kareye zıplamıyor.
- Jest algılama ortak, daha sağlam fonksiyonu kullanıyor; "Rock" jesti eklendi.

#### Proje
- `README.md` ve `requirements.txt` eklendi.
- `.gitignore` indirilen model dosyasını ve kaydedilen `cizim_*.png` görüntülerini dışarıda bırakıyor.
