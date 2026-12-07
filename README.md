# hand_tracking

[![tests](https://github.com/EmirhanSaral1903/hand_tracking/actions/workflows/tests.yml/badge.svg)](https://github.com/EmirhanSaral1903/hand_tracking/actions/workflows/tests.yml)

Webcam ile gerçek zamanlı el takibi: görsel efektler, havada yazı, enerji topu, balon oyunu ve elle fare kontrolü (OpenCV + MediaPipe Tasks API).

<!-- Demo GIF'leri: V ile kayıt alıp `py tools/make_gif.py kayit_XXX.mp4 docs/enerji.gif --start 1 --duration 4`
     ile docs/ klasörüne GIF üretin, sonra buraya ekleyin:  ![Enerji topu](docs/enerji.gif) -->

## Hızlı başlangıç

**Windows:** `baslat.bat` dosyasına çift tıklayın. Doğru klasörde, uygun Python ile açılır; eksik paketleri ilk seferde kendisi kurar.

Elle:

```bash
pip install -r requirements.txt
py main.py
```

İlk çalıştırmada `hand_landmarker.task` modeli (~7 MB) otomatik olarak indirilir.

## Modlar

Modlar arasında `1`–`8` tuşlarıyla ya da ekranın sağındaki dokunmatik menüyle geçilir.

| Mod | Ad | Açıklama |
|---|---|---|
| `1` | Işın | İki el arasında parlayan ışınlar, el iskeleti ve parmak ışınları |
| `2` | İskelet | Renk geçişli parlayan el iskeleti |
| `3` | Parlama | İskelet + parmak uçları arası ağ + çimdik köprüsü |
| `4` | Parçacık | Parmak uçlarından saçılan parçacıklar |
| `5` | İz | Parmak uçları ekranda sönümlenen iz bırakır |
| `6` | Enerji topu | İki avucu yaklaştır → kıvılcımlı küre şarj olur; elleri hızla ayır → küre fırlar, kenarda şok dalgasıyla patlar. Tek elde avuçta küçük bir küre |
| `7` | Balon oyunu | 45 saniyede yükselen balonları işaret parmağıyla patlat. Altın +5, bomba −3, hızlı seri ×2. En yüksek skor kaydedilir |
| `8` | Fare | Bilgisayarın faresini elle kontrol et (aşağıya bakın) |

## Jestler

**Mod 1–6** (`G` ile kapatılabilir):

- **Tek işaret parmağı** → havada yazı/çizim (hıza duyarlı fırça)
- **İşaret + orta parmak (V işareti)** → kalem kalkık: imleç hareket eder ama çizmez; harfler arasında boşluk bırakmak için
- **Yumruk** → silgi
- **Diğer** → seçili efekt

Çizimler varsayılan olarak 15 sn sonra solar; `P` ile kalıcı yapılabilir, `Z` son çizgiyi geri alır.

**Mod 8 — Fare:**

- **İşaret parmağı** → imleci hareket ettir (kamera görüntüsündeki çerçeve tüm ekrana eşlenir)
- **Baş + işaret parmağı çimdik** → tık; çimdik basılı tutulursa sürükle
- **V işareti** → yukarı/aşağı kaydır
- **Yumruk** → imleci durdur; **1.2 sn tutarsan** fare modundan çık

Güvenlik: fareyi ekranın bir köşesine götürmek kontrolü anında bırakır (pyautogui failsafe). Mod değişince basılı tuş her zaman bırakılır. Uygulama açılışta fare modunda **başlamaz**.

**Dokunmatik menü:** İşaret parmağını sağdaki butonlardan birinin üstünde ~0.6 sn tutun. Menünün üstünde çizim yapılmaz. `M` ile gizlenir.

## Klavye

| Tuş | İşlev |
|---|---|
| `1`–`8` | Mod |
| `R` | Renk paletini değiştir |
| `Z` | Son çizgiyi geri al |
| `P` | Kalıcı çizim aç/kapa (çizimler solmaz) |
| `T` | Parmak izini aç/kapa |
| `G` | Jestle çizim/silgiyi aç/kapa |
| `A` | Sese tepki: efektler mikrofon sesiyle güçlenir |
| `M` | Dokunmatik menüyü gizle/göster |
| `H` | Bilgi panelini (HUD) gizle/göster |
| `C` | Çizimi temizle |
| `S` | Ekran görüntüsü kaydet (`cizim_*.png`, HUD olmadan) |
| `V` | Video kaydını başlat/durdur (`kayit_*.mp4`, HUD olmadan) |
| `SPACE` | Balon oyununu yeniden başlat |
| `Q` / `ESC` | Çıkış |

## Ayarların hatırlanması

Mod, palet, kamera numarası, açık/kapalı özellikler ve oyun rekoru çıkışta `config.json` dosyasına kaydedilir ve sonraki açılışta geri yüklenir. Komut satırında verilen değerler her zaman önceliklidir. Bozuk ya da hatalı bir `config.json` yok sayılır. Varsayılanlara dönmek için: `py main.py --reset-config`.

## Komut satırı ayarları

```bash
py main.py --help
py main.py --mode 6 --camera 1 --width 960 --height 540
py main.py --camera video.mp4 --no-mirror
py main.py --record --audio --permanent
```

| Argüman | Varsayılan | Açıklama |
|---|---|---|
| `--camera` | son kullanılan / `0` | Kamera numarası ya da video dosyası yolu |
| `--width` / `--height` | `1280` / `720` | Görüntü çözünürlüğü (düşük donanımda `960 540` deneyin) |
| `--fps` | `60` | İstenen kamera FPS'i |
| `--no-mirror` | kapalı | Görüntüyü aynalama |
| `--hands` | `2` | Aynı anda takip edilecek el sayısı (1–4) |
| `--det-conf` / `--track-conf` | `0.65` / `0.55` | Algılama / takip güven eşiği (0–1) |
| `--mode` | son kullanılan / `3` | Başlangıç modu (1–8) |
| `--palette` | son kullanılan / `Neon` | Başlangıç paleti: `Neon`, `Ates`, `Matrix`, `Plazma` |
| `--draw-life` | `15` | Çizimlerin ekranda kalma süresi (sn) |
| `--permanent` | kapalı | Çizimler solmasın |
| `--audio` | kapalı | Efektler mikrofona tepki versin |
| `--no-draw` / `--no-trail` / `--no-hud` / `--no-menu` | kapalı | Çizimi / parmak izini / HUD'u / menüyü kapalı başlat |
| `--save-dir` | uygulama klasörü | Ekran görüntüsü ve video kayıt klasörü |
| `--record` | kapalı | Video kaydı açık başlasın |
| `--config` | `config.json` | Ayar dosyası |
| `--reset-config` | kapalı | Kayıtlı ayarları yok say |
| `--no-thread` | kapalı | Kamera/takibi ana iş parçacığında çalıştır (hata ayıklama için) |

## Araçlar

**README için GIF:** `V` ile aldığınız kaydı küçük bir GIF'e çevirir.

```bash
pip install -r requirements-dev.txt
py tools/make_gif.py kayit_20261207_210000.mp4 docs/enerji.gif --start 2 --duration 4 --width 480
```

**Tek tıkla çalışan .exe:** `build_exe.bat` dosyasını çalıştırın. Çıktı `dist\HandFX\HandFX.exe` olur. Python kurulu olmayan bir bilgisayarda çalıştırmak için `dist\HandFX` klasörünün **tamamını** kopyalayın. Model exe'nin içine gömülür; kayıtlar ve `config.json` exe'nin yanına yazılır.

**Testler:** Kamera gerekmez; sahte kamera ve yapay el verisiyle tüm modlar, jestler, menü, ayarlar ve görüntü hattı test edilir. Her push'ta GitHub Actions Windows ve Linux'ta çalıştırır.

```bash
pip install -r requirements-dev.txt
py -m pytest
```

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `main.py` | Uygulama: modlar, efektler, çizim, HUD, klavye/menü aksiyonları, görüntü hattı, kayıt |
| `hand_common.py` | Model indirme, kamera, el algılama, parmak durumu, FPS, ortak yardımcılar |
| `energy_ball.py` | Enerji topu modu |
| `balloon_game.py` | Balon patlatma oyunu |
| `mouse_control.py` | Elle fare kontrolü |
| `touch_menu.py` | Dokunmatik ekran menüsü |
| `audio_level.py` | Mikrofon ses seviyesi |
| `settings.py` | `config.json` okuma/yazma |
| `baslat.bat` / `build_exe.bat` | Windows başlatıcı / exe derleme |
| `tools/make_gif.py` | MP4 → GIF |
| `tests/` | pytest testleri |

## Yapılan iyileştirmeler

### Yeni modlar, menü, ayarlar, araçlar ve testler (v4)
- **Enerji topu modu (6):** İki avuç arasında şarj olan, parmak uçlarına şimşek çakan bir küre; eller hızla ayrılınca hareket yönünde fırlıyor ve ekran kenarında kıvılcım + şok dalgasıyla patlıyor. Zayıf şarj fırlatılmıyor, sönüyor.
- **Balon oyunu modu (7):** Geri sayım, 45 sn süre, giderek hızlanan balonlar, altın/bomba balonlar, kombo puanı, rekor kaydı; yeniden başlatma avucu açık tutarak ya da `SPACE` ile.
- **Fare modu (8):** İmleç, tık/sürükleme (çimdik), kaydırma (V), yumrukla durdurma/çıkış. Failsafe ve basılı tuşu bırakma güvenlikleri; uygulama fare modunda başlamıyor.
- **Dokunmatik menü:** Parmağı butonda bekleterek mod/palet/geri al/kalıcı/temizle; ilerleme çubuğu, parmak çıkana kadar tekrar tetiklenmeme, menü üstünde çizim yapılmaması.
- **Geri alma (`Z`) ve kalıcı çizim (`P`):** Çizgiler kalem kaldırmaya göre gruplanıyor, geri alma bir seferde bir çizgiyi siliyor. Kalıcı moddan çıkınca çizimler hemen kaybolmuyor, süreleri baştan başlıyor.
- **Sese tepki (`A`):** Mikrofon seviyesi otomatik kazanç ve gürültü kapısıyla 0–1'e çevriliyor; parlama gücü, ışın kalınlığı, parçacık sayısı ve enerji topu boyutu sesle artıyor. Mikrofon yoksa uygulama çalışmaya devam ediyor.
- **Ayarların hatırlanması:** `config.json` (atomik yazma, bozuk dosyaya dayanıklı); komut satırı her zaman öncelikli; `--reset-config`.
- **`baslat.bat`:** Klasör ve Python karışıklığını önleyen çift tıklamalı başlatıcı; eksik paketleri kuruyor.
- **`build_exe.bat`:** PyInstaller ile modeli gömülü `HandFX.exe`; exe çalışırken kayıtlar ve ayarlar exe'nin yanına yazılıyor.
- **`tools/make_gif.py`:** Kayıtlardan README için boyutu ayarlanabilir GIF.
- **Testler + GitHub Actions:** 38 pytest testi (jestler, çizim katmanı, geri alma, kalıcı mod, ayarlar, komut satırı, ses, menü, görüntü hattı, enerji topu, oyun, fare, tüm modların uçtan uca çalışması); Windows ve Linux'ta her push'ta çalışıyor.
- Klavye ve menü aynı aksiyon sistemini kullanıyor (`do_action`), yeni özellik eklemek kolaylaştı.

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
